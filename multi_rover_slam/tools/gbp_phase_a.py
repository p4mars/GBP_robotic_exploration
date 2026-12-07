#!/usr/bin/env python3
"""Evaluate GBP Phase A (one frame per rover from rover-to-rover sightings) on a recorded run.

"Dirty" gt_drift evaluation: the odometry is recomputed with ``drifted_odometry`` from the drift
settings of an existing cslam ``gt_drift`` session of the same run (same seeds, so identical
odometry), and the trajectories are scored at that session's keyframes, so GBP and Swarm-SLAM
can be compared row by row.

Usage (from multi_rover_slam/):
    python3 tools/gbp_phase_a.py <run> --cslam-session <run>/slam/<gt session>
    python3 tools/gbp_phase_a.py <run> --cslam-session ... --no-drift --label nodrift   # sanity check

Outputs: <run>/gbp/<yy-mm-dd_HH-MM>_gt_gbpA[_<label>]/
    session.yaml, frames.csv, ate.csv, summary.yaml, trajectories_indiv.png,
    estimate.npz (read by overseer_viz's GbpLayer)
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # multi_rover_slam/

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from cslam_bridge import evaluate as ev_mod  # noqa: E402
from cslam_bridge import session as sessions  # noqa: E402
from cslam_bridge.evaluate import (  # noqa: E402
    Evaluation,
    PoseGraph,
    RobotTrack,
    anchor_to_first,
    evaluate,
    plot_trajectories_indiv,
    transform_points,
    umeyama,
    write_ate_csv,
)
from gbp.data import load  # noqa: E402
from gbp.factors import ObservationFactor, PriorFactor, build_factors  # noqa: E402
from gbp.gbp import Comm, GBPGraph, build_graph, run_gbp  # noqa: E402
from gbp.init import initialize  # noqa: E402
from gbp.lie import inv, log  # noqa: E402
from gbp.reference import solve_reference  # noqa: E402

GBP_DIR = "gbp"
NAME_FORMAT = "%y-%m-%d_%H-%M"
PRIOR_SIGMA = 1e-4          # gauge prior on rover 0: F_0 = I
WEAK_PRIOR_SIGMA = 10.0     # weak prior on every other rover at its initial frame (10 rad / 10 m), as in
                            # gbp/tests: keeps each belief invertible before its first message arrives
OBS_KEYS = ("sigma_px", "range_rel", "range_abs", "every_s", "seed")
GBP_KEYS = ("outer", "inner", "tol", "damping", "step_tol", "drop_prob")


#####################################
## Shared pipeline                 ##
#####################################


def drift_of(cslam_session: Path) -> dict:
    """Drift settings of a cslam gt_drift session, as keyword arguments for :func:`gbp.data.load`."""
    manifest = sessions.read_manifest(cslam_session)
    if manifest.get("odom") != "gt_drift":
        raise SystemExit(f"{cslam_session} is not a gt_drift session (odom: {manifest.get('odom')})")
    d = manifest.get("drift") or {}
    if int(d.get("seed", 0)) != 0:
        # gbp.data.load seeds rover k with k; run_to_bags with seed + k. Only seed 0 matches.
        raise SystemExit(f"{cslam_session} uses drift seed {d.get('seed')}; gbp.data.load only reproduces seed 0")
    return {"trans_sigma": float(d.get("trans", 0.0)),
            "yaw_bias_deg_per_m": float(d.get("yaw_deg_per_m", 0.0)),
            "yaw_sigma_deg_per_m": float(d.get("yaw_sigma_deg_per_m", 0.0))}


def run_once(run_dir: Path, drift: dict, obs_kwargs: dict, gbp_kwargs: dict) -> dict:
    """Load → factors → init → GBP → centralized reference."""
    data = load(run_dir, **drift, **obs_kwargs)
    n = len(data.streams)
    factors = build_factors(data)
    F_init = initialize(factors, n)
    unreached = [k for k, F in enumerate(F_init) if F is None]
    if unreached:
        raise RuntimeError(f"rovers {unreached} are never connected to rover 0 by observations; "
                           "Phase A cannot place them (lower --every-s or use a longer run)")

    priors = [PriorFactor(0, np.eye(4), np.full(6, PRIOR_SIGMA))]
    priors += [PriorFactor(k, F_init[k].copy(), np.full(6, WEAK_PRIOR_SIGMA)) for k in range(1, n)]
    graph = build_graph(factors, priors, F_init)
    comm = Comm(drop_prob=gbp_kwargs.get("drop_prob", 0.0), seed=obs_kwargs.get("seed", 0))
    history: list = []
    run_kwargs = {k: gbp_kwargs[k] for k in ("outer", "inner", "tol", "damping", "step_tol") if k in gbp_kwargs}
    F_gbp = run_gbp(graph, comm=comm, history=history, **run_kwargs)
    F_ref = solve_reference(factors, priors, F_init)

    F_true = [inv(data.gt_frames[0]) @ data.gt_frames[j] for j in range(n)]
    return dict(data=data, factors=factors, priors=priors, graph=graph, comm=comm, history=history,
                F_init=F_init, F_gbp=F_gbp, F_ref=F_ref, F_true=F_true)


#####################################
## Metrics                         ##
#####################################


def frame_error(F_true: np.ndarray, F_est: np.ndarray) -> tuple[float, float, np.ndarray]:
    """(rotation error [deg], translation error [m], 6-D tangent error) of one frame."""
    e = log(inv(F_true) @ F_est)
    return float(np.degrees(np.linalg.norm(e[:3]))), float(np.linalg.norm(e[3:])), e


def joint_covariance(factors: list[ObservationFactor], priors: list[PriorFactor], F: list[np.ndarray]) -> np.ndarray:
    """Centralized (exact) marginal covariances at ``F``: (n, 6, 6) blocks of the inverse joint information."""
    n = len(F)
    Lam = np.zeros((6 * n, 6 * n))
    for f in factors:
        _, L = f.linearize(F[f.i], F[f.j])
        idx = np.r_[6 * f.i:6 * f.i + 6, 6 * f.j:6 * f.j + 6]
        Lam[np.ix_(idx, idx)] += L
    for p in priors:
        _, L = p.linearize(F[p.var])
        Lam[6 * p.var:6 * p.var + 6, 6 * p.var:6 * p.var + 6] += L
    cov = np.linalg.inv(Lam)
    return np.array([cov[6 * k:6 * k + 6, 6 * k:6 * k + 6] for k in range(n)])


def nees(e: np.ndarray, cov: np.ndarray) -> float:
    """Normalized estimation error squared; E[NEES] = 6 for a consistent 6-D estimate."""
    return float(e @ np.linalg.solve(cov, e))


def frame_metrics(result: dict) -> list[dict]:
    """One row per rover: init / GBP / reference frame errors, GBP-vs-reference gap, NEES."""
    graph: GBPGraph = result["graph"]
    cov_ref = joint_covariance(result["factors"], result["priors"], result["F_ref"])
    rows = []
    for j, F_true in enumerate(result["F_true"]):
        r_init, t_init, _ = frame_error(F_true, result["F_init"][j])
        r_gbp, t_gbp, e_gbp = frame_error(F_true, result["F_gbp"][j])
        r_ref, t_ref, e_ref = frame_error(F_true, result["F_ref"][j])
        r_gap, t_gap, _ = frame_error(result["F_ref"][j], result["F_gbp"][j])
        cov_gbp = graph.variables[j].belief.cov()
        rows.append(dict(
            rover=j,
            rot_init_deg=r_init, trans_init_m=t_init,
            rot_gbp_deg=r_gbp, trans_gbp_m=t_gbp,
            rot_ref_deg=r_ref, trans_ref_m=t_ref,
            rot_gap_deg=r_gap, trans_gap_m=t_gap,
            # rover 0 is the gauge (prior F_0 = I): its error is fixed by definition, no NEES
            nees_gbp=nees(e_gbp, cov_gbp) if j else float("nan"),
            nees_ref=nees(e_ref, cov_ref[j]) if j else float("nan"),
            # > 1: GBP claims more certainty than the exact marginal (expected on loopy graphs)
            overconfidence=float(np.trace(cov_ref[j]) / np.trace(cov_gbp)) if j else float("nan"),
        ))
    return rows


def trajectory_eval_poses(data, est_poses: list[np.ndarray], cslam: Evaluation) -> Evaluation:
    """Per-frame pose estimates as an :class:`Evaluation`, scored like cslam.

    ``est_poses``: per rover ``(N, 4, 4)``, the estimated camera pose at every frame in the shared frame.
    Scored at cslam's keyframes (every frame for rovers cslam never merged), with the same odometry
    anchoring (oracle frames: first-keyframe GT pose) and the same joint Umeyama alignment as
    :func:`cslam_bridge.evaluate.evaluate`. Used by Phase A (frame @ odometry) and C1 (keyframe poses).
    """
    track_of = {t.robot_id: t for t in cslam.tracks}
    raw = []
    for j, stream in enumerate(data.streams):
        track = track_of.get(stream.robot_id)
        if track is not None and track.merged and track.keys:
            keys = list(track.keys)
            idx = np.array([stream.nearest(cslam.stamps[k]) for k in keys])
        else:
            idx = np.arange(len(stream))
            keys = list(idx)
        gt_poses = stream.poses[idx]
        odom_poses = data.odom[j][idx]
        est = est_poses[j][idx]
        raw.append((stream.robot_id, keys, gt_poses, odom_poses, est))

    all_est = np.concatenate([r[4][:, :3, 3] for r in raw])
    all_gt = np.concatenate([r[2][:, :3, 3] for r in raw])
    T = umeyama(all_est, all_gt)
    tracks = [RobotTrack(rid, keys, gt[:, :3, 3], anchor_to_first(odom, gt[0]),
                         transform_points(T, est[:, :3, 3]), True, gt, odom, est)
              for rid, keys, gt, odom, est in raw]
    return Evaluation(None, tracks, [], cslam.stamps, PoseGraph(), T)


def trajectory_eval(result: dict, cslam: Evaluation) -> Evaluation:
    """Phase A: GBP trajectories ``F_gbp[j] @ odom[j]``, scored by :func:`trajectory_eval_poses`."""
    data = result["data"]
    est = [np.einsum("ij,njk->nik", F, odom) for F, odom in zip(result["F_gbp"], data.odom)]
    return trajectory_eval_poses(data, est, cslam)


def mean_ate(result: Evaluation) -> dict:
    merged = [t for t in result.tracks if t.merged and len(t.optimized)]
    return {"odometry_oracle_frames_m": float(np.mean([t.ate_odometry for t in result.tracks if len(t.odometry)])),
            "optimized_joint_aligned_m": float(np.mean([t.ate_optimized for t in merged])) if merged else None,
            "optimized_anchored_m": float(np.mean([t.ate_optimized_anchored for t in merged])) if merged else None}


#####################################
## Output helpers                  ##
#####################################


def new_result_dir(run_dir: Path, label: str | None, suffix: str = "gt_gbpA", root: Path | None = None) -> Path:
    """``<root>/<yy-mm-dd_HH-MM>_<suffix>[_<label>][_<n>]/`` and ``<root>/latest`` pointing at it.

    ``root`` defaults to ``<run>/gbp``; ``suffix`` is ``gt_gbpA`` for Phase A, ``gt_gbpC1`` for C1.
    """
    if label is not None and not re.fullmatch(r"[A-Za-z0-9.-]+", label):
        raise SystemExit(f"--label may only contain letters, digits, '-' and '.', got {label!r}")
    root = Path(root) if root is not None else run_dir / GBP_DIR
    root.mkdir(parents=True, exist_ok=True)
    base = f"{datetime.now():{NAME_FORMAT}}_{suffix}" + (f"_{label}" if label else "")
    name, n = base, 1
    while (root / name).exists():
        n += 1
        name = f"{base}_{n}"
    out = root / name
    out.mkdir()
    link = root / "latest"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(name)
    return out


def write_rows(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def write_estimate_npz(result: dict, rows: list[dict], path: Path) -> None:
    """Data contract of overseer_viz's GbpLayer (see its docstring)."""
    data = result["data"]
    arrays = {"world_from_shared": data.gt_frames[0],
              "labels": np.array([s.label for s in data.streams]),
              "cov_gbp": np.array([v.belief.cov() for v in result["graph"].variables]),
              "frame_err": np.array([[r["rot_gbp_deg"], r["trans_gbp_m"]] for r in rows]),
              "F_gbp": np.array(result["F_gbp"]), "F_init": np.array(result["F_init"]),
              "F_true": np.array(result["F_true"]),
              "gn_steps": len(result["history"]),
              "factor_frames": np.array([o.frame for o in data.observations], dtype=int),
              "factor_pairs": np.array([(o.observer, o.target) for o in data.observations], dtype=int).reshape(-1, 2)}
    for j, stream in enumerate(data.streams):
        arrays[f"frames_r{j}"] = np.array([int(p.stem) for p in stream.rgb], dtype=int)
        arrays[f"odom_r{j}"] = data.odom[j]
        arrays[f"est_r{j}"] = np.einsum("ij,njk->nik", result["F_gbp"][j], data.odom[j])
        arrays[f"init_r{j}"] = np.einsum("ij,njk->nik", result["F_init"][j], data.odom[j])
    np.savez_compressed(path, **arrays)


#####################################
## Evaluation                      ##
#####################################


def evaluate_phase_a(args) -> None:
    run_dir, cslam_session = args.run.resolve(), sessions.resolve_session(args.cslam_session)
    drift, obs_kwargs, gbp_kwargs = drift_of(cslam_session), obs_kwargs_of(args), gbp_kwargs_of(args)
    if args.no_drift:  # sanity check: Phase A cannot model drift, so only drift-free odometry gives exact frames
        drift = {k: 0.0 for k in drift}
    print(f"run {run_dir.name}, drift {drift}, obs {obs_kwargs}, gbp {gbp_kwargs}", flush=True)

    result = run_once(run_dir, drift, obs_kwargs, gbp_kwargs)
    out = new_result_dir(run_dir, args.label)
    rows = frame_metrics(result)
    write_rows(rows, out / "frames.csv")
    write_estimate_npz(result, rows, out / "estimate.npz")

    cslam = evaluate(result["data"].streams, sessions.logs_dir(cslam_session), sessions.bags_dir(cslam_session))
    gbp_eval = trajectory_eval(result, cslam)
    write_ate_csv(gbp_eval, out / "ate.csv")
    scene = yaml.safe_load((run_dir / "scene.yaml").read_text())
    style = ev_mod._INDIV_STYLE["optimized"]
    old_label, style["label"] = style["label"], "GBP Phase A (frames)"
    try:
        plot_trajectories_indiv(gbp_eval, out / "trajectories_indiv.png", scene, run_dir)
    finally:
        style["label"] = old_label

    comm = result["comm"]
    others = rows[1:]
    summary = {
        "frames": {k: float(np.mean([r[k] for r in others])) for k in
                   ("rot_init_deg", "trans_init_m", "rot_gbp_deg", "trans_gbp_m", "rot_ref_deg", "trans_ref_m",
                    "rot_gap_deg", "trans_gap_m", "nees_gbp", "nees_ref", "overconfidence")},
        "ate_mean": {"gbp_phase_a": mean_ate(gbp_eval), "cslam": mean_ate(cslam)},
        "observations": len(result["data"].observations),
        "gn_steps": len(result["history"]),
        "messages_sent": int(sum(comm.sent.values())),
        "messages_dropped": int(comm.dropped),
    }
    (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    sessions.write_manifest(out, run=run_dir.name, created=datetime.now().isoformat(timespec="seconds"),
                            backend="gbp_frames", odom="gt_drift", cslam_session=cslam_session.name,
                            drift=drift, observations=obs_kwargs, gbp={**gbp_kwargs, "prior_sigma": PRIOR_SIGMA,
                                                       "weak_prior_sigma": WEAK_PRIOR_SIGMA})

    from gbp.export import export_session  # noqa: E402   common CSV results (gbp.results)
    export_session(out)
    print(yaml.safe_dump(summary, sort_keys=False))
    print(f"wrote {out}")


#####################################
## CLI                             ##
#####################################


def obs_kwargs_of(args) -> dict:
    return {k: getattr(args, k) for k in OBS_KEYS}


def gbp_kwargs_of(args) -> dict:
    return {k: getattr(args, k) for k in GBP_KEYS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("run", type=Path, help="multi_rover_setup run folder")
    parser.add_argument("--cslam-session", type=Path, required=True,
                        help="gt_drift cslam session of the same run (drift settings + keyframes to compare at)")
    parser.add_argument("--sigma-px", type=float, default=2.0, help="pixel noise σ [px]")
    parser.add_argument("--range-rel", type=float, default=0.02, help="range noise σ, relative part")
    parser.add_argument("--range-abs", type=float, default=0.05, help="range noise σ, absolute part [m]")
    parser.add_argument("--every-s", type=float, default=1.0, help="use one observation frame every N seconds")
    parser.add_argument("--seed", type=int, default=0, help="observation-noise seed (and Comm seed)")
    parser.add_argument("--no-drift", action="store_true",
                        help="drift-free odometry (sanity check; cslam's ATE is then not comparable)")
    parser.add_argument("--outer", type=int, default=20, help="max Gauss-Newton steps")
    parser.add_argument("--inner", type=int, default=2000, help="max GBP iterations per step")
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--step-tol", type=float, default=1e-8)
    parser.add_argument("--damping", type=float, default=0.0)
    parser.add_argument("--drop-prob", type=float, default=0.0, help="message drop probability")
    parser.add_argument("--label", help="suffix of the result folder (letters, digits, '-', '.')")

    evaluate_phase_a(parser.parse_args())


if __name__ == "__main__":
    main()
