#!/usr/bin/env python3
"""Evaluate GBP Phase C1 (one pose per keyframe: odometry + rover-to-rover sightings) on a recorded run.

Same "dirty" gt_drift evaluation as tools/gbp_phase_a.py: the odometry is recomputed with
drifted_odometry from the drift settings of a cslam gt_drift session of the same run, and the
trajectories are scored at that session's keyframes, so C1, Phase A and Swarm-SLAM compare row by row.
Phase A runs first on all sightings and provides the initial frames.

Usage (from multi_rover_slam/):
    python3 tools/gbp_phase_c.py <run> --cslam-session <run>/slam/<gt session>
    python3 tools/gbp_phase_c.py <run> --cslam-session ... --no-bias --label nobias   # consistency check
    python3 tools/gbp_phase_c.py <run> --cslam-session ... --max-s 10 --label smoke   # quick run
    python3 tools/gbp_phase_c.py <run> --cslam-session ... --reference-only --no-bias # noise-model check (s)

Outputs: <run>/gbp/<yy-mm-dd_HH-MM>_gt_gbpC1[_<label>]/
    session.yaml, poses.csv, ate.csv, summary.yaml, trajectories_indiv.png, estimate.npz,
    trajectories.csv, covariances.csv, events.csv, alignment.csv (gbp.results), convergence.csv,
    errors_over_time.png, consistency.png, convergence.png (visualization.gbp_plots);
    with --diagnose: factor_consistency_odometry.csv, factor_consistency_sightings.csv, pose_consistency.csv
    --reference-only: <run>/gbp/<yy-mm-dd_HH-MM>_gt_refC1[_<label>]/ with only the reference and diagnostics
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # multi_rover_slam/

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from cslam_bridge import session as sessions  # noqa: E402
from cslam_bridge.evaluate import evaluate, write_ate_csv  # noqa: E402
from gbp import gbp as gbp_a  # noqa: E402   Phase A's loop, used as initializer
from gbp.consistency import (  # noqa: E402
    odometry_consistency, pose_consistency, sighting_consistency, summarize_consistency, true_target_offsets,
)
from gbp.data import keyframe_step, load, read_base_poses  # noqa: E402
from gbp import results as results_csv  # noqa: E402
from gbp.evaluation import pose_ground_truth, pose_metrics, rover_trajectories, summarize_poses, tangent_error  # noqa: E402
from gbp.export import gbp_results  # noqa: E402
from gbp.factors import PriorFactor, build_factors  # noqa: E402
from gbp.init import initialize  # noqa: E402
from gbp.lie import inv  # noqa: E402
from gbp.poses import COV_METHODS, build_pose_graph, keyframe_grid, run_gbp  # noqa: E402
from gbp.n5 import covariance_pass, save_state  # noqa: E402
from gbp.consistency import covariance_ratio, summarize_covariance_ratio  # noqa: E402
from gbp.reference import gauss_newton_reference  # noqa: E402
from visualization import gbp_plots as plots  # noqa: E402
from gbp_phase_a import (  # noqa: E402   tools/ is on sys.path when run as a script
    drift_of, gbp_kwargs_of, mean_ate, new_result_dir, obs_kwargs_of, trajectory_eval_poses, write_rows,
)

FPS = 12.5                  # recording rate; the same default as gbp.data.read_observations
PRIOR_SIGMA = 1e-4          # gauge prior x_{0,0} = I (and Phase A's F_0 = I)
WEAK_PRIOR_SIGMA = 10.0     # weak prior on every other rover's first pose (and Phase A frame)
C1_KEYS = ("bias_mode", "bias_prior_deg_per_m", "odom_floor_rad", "odom_floor_m", "max_s")
RUN_KEYS = ("outer", "inner", "tol", "damping", "step_tol", "schedule")   # gbp_kwargs that go to run_gbp


#####################################
## Pipeline                        ##
#####################################


def phase_a_frames(data) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Phase A on all sightings, as the initializer of C1: Umeyama spanning tree (``F_init``), then GBP over
    the frames (``F_A``). No Comm: initialization is not part of the experiment. Raises RuntimeError if a
    rover is never connected to rover 0 by sightings."""
    n = len(data.streams)
    factors = build_factors(data)
    F_init = initialize(factors, n)
    unreached = [k for k, F in enumerate(F_init) if F is None]
    if unreached:
        raise RuntimeError(f"rovers {unreached} are never connected to rover 0 by observations; "
                           "C1 cannot initialize them (lower --every-s or use a longer run)")
    priors = [PriorFactor(0, np.eye(4), np.full(6, PRIOR_SIGMA))]
    priors += [PriorFactor(k, F_init[k].copy(), np.full(6, WEAK_PRIOR_SIGMA)) for k in range(1, n)]
    F_A = gbp_a.run_gbp(gbp_a.build_graph(factors, priors, F_init))
    return F_init, F_A


def select_keyframes(n_frames: int, step: int, max_s: float | None = None) -> np.ndarray:
    """The C1 keyframe grid ``(K,)``, optionally cut so the graph covers only the first ``max_s`` seconds."""
    frames = keyframe_grid(n_frames, step)
    if max_s is not None:
        frames = frames[frames < round(max_s * FPS)]
    if len(frames) < 2:
        raise ValueError(f"max_s={max_s} leaves {len(frames)} keyframe(s); need at least 2")
    return frames


def run_once(run_dir: Path, drift: dict, obs_kwargs: dict, gbp_kwargs: dict, c1_kwargs: dict,
             with_gbp: bool = True) -> dict:
    """Load → Phase A frames → C1 pose graph → GBP → Gauss-Newton reference, plus the ground truth.

    The reference solves a copy of the graph taken before GBP, so both start from the same Phase A poses.
    With ``max_s`` the pose graph (and its sightings) stops early; Phase A still uses the whole run.
    With ``with_gbp=False`` GBP is skipped (reference-only diagnostics) and the GBP entries are None.
    """
    marker = obs_kwargs.get("marker", "world")
    data = load(run_dir, **drift, **obs_kwargs)
    F_init, F_A = phase_a_frames(data)

    step = keyframe_step(obs_kwargs["every_s"], FPS)
    keyframes = select_keyframes(len(data.odom[0]), step, c1_kwargs["max_s"])
    observations = [o for o in data.observations if o.frame <= keyframes[-1]]
    graph = build_pose_graph(
        replace(data, observations=observations), keyframes, F_A, drift,
        bias_mode=c1_kwargs["bias_mode"],
        odom_floor=(c1_kwargs["odom_floor_rad"], c1_kwargs["odom_floor_m"]),
        prior_sigma=PRIOR_SIGMA, weak_prior_sigma=WEAK_PRIOR_SIGMA,
        bias_prior_sigma=float(np.deg2rad(c1_kwargs.get("bias_prior_deg_per_m", 0.5))),
    )
    X_init = np.array([v.mean.copy() for v in graph.variables])
    graph_ref = copy.deepcopy(graph)                    # before GBP moves the means

    comm = gbp_a.Comm(drop_prob=gbp_kwargs["drop_prob"], seed=obs_kwargs["seed"])
    history: list = []
    iterations: list = []
    X_gbp = cov_gbp = None
    t_gbp = 0.0
    if with_gbp:
        t0 = time.perf_counter()
        X_gbp = np.array(run_gbp(graph, comm=comm, history=history, iterations=iterations,
                                 **{k: gbp_kwargs[k] for k in RUN_KEYS if k in gbp_kwargs}))
        t_gbp = time.perf_counter() - t0
        cov_gbp = np.array([v.belief.cov() for v in graph.variables])

    t0 = time.perf_counter()
    bias_ref: dict = {}
    X_ref, cov_ref = gauss_newton_reference(graph_ref, biases_out=bias_ref)
    t_ref = time.perf_counter() - t0

    X_true = pose_ground_truth(graph, [s.poses for s in data.streams], data.gt_frames[0])
    return dict(data=data, marker=marker, drift=drift, bias_ref=bias_ref, observations=observations, keyframes=keyframes, step=step,
                F_init=F_init, F_A=F_A, graph=graph, comm=comm, history=history, iterations=iterations,
                X_init=X_init, X_gbp=X_gbp, X_ref=np.array(X_ref), X_true=X_true,
                cov_gbp=cov_gbp, cov_ref=np.asarray(cov_ref), t_gbp_s=t_gbp, t_ref_s=t_ref)


#####################################
## Outputs                         ##
#####################################


def eval_on(data, est_poses: list[np.ndarray], cslam, robot_ids: set[int]):
    """:func:`trajectory_eval_poses` on a subset of rovers, with the joint Umeyama alignment refit on that
    subset, so GBP and cslam are averaged over the same rovers and aligned the same way.

    cslam's own numbers cover only the rovers it merged (on some runs only rover 0), while GBP covers all;
    comparing means over different rover sets, or with an alignment fitted on more rovers, is not fair.
    """
    keep = [j for j, s in enumerate(data.streams) if s.robot_id in robot_ids]
    sub = replace(data, streams=[data.streams[j] for j in keep], odom=[data.odom[j] for j in keep])
    return trajectory_eval_poses(sub, [est_poses[j] for j in keep], cslam)



def write_estimate_npz(result: dict, est_c1: list[np.ndarray], est_a: list[np.ndarray], path: Path) -> None:
    """estimate.npz: the data contract of overseer_viz's GbpLayer (Phase A keys, filled with C1 results)
    plus the per-pose arrays of C1 (keyframes, x_gbp_r<j>, x_ref_r<j>, cov_poses_r<j>, iterations).

    ``cov_gbp`` is the belief covariance of each rover's last keyframe; GbpLayer draws it as if it were a
    frame covariance, so its ellipse is only indicative for C1.
    """
    data, graph = result["data"], result["graph"]
    n, K = len(data.streams), len(result["keyframes"])
    arrays = {
        "world_from_shared": data.gt_frames[0],
        "labels": np.array([s.label for s in data.streams]),
        "cov_gbp": np.array([result["cov_gbp"][graph.index[j, K - 1]] for j in range(n)]),
        "gn_steps": len(result["history"]),
        "factor_frames": np.array([o.frame for o in result["observations"]], dtype=int),
        "factor_pairs": np.array([(o.observer, o.target) for o in result["observations"]], dtype=int).reshape(-1, 2),
        "F_gbp": np.array(result["F_A"]),
        "F_init": np.array(result["F_init"]),
        "F_true": np.array([inv(data.gt_frames[0]) @ data.gt_frames[j] for j in range(n)]),
        "keyframes": np.asarray(result["keyframes"], dtype=int),
        "iterations": np.asarray(result["iterations"], dtype=int),
    }
    for j, stream in enumerate(data.streams):
        ids = [graph.index[j, k] for k in range(K)]
        arrays[f"frames_r{j}"] = np.array([int(p.stem) for p in stream.rgb], dtype=int)
        arrays[f"odom_r{j}"] = data.odom[j]
        arrays[f"est_r{j}"] = est_c1[j]
        arrays[f"init_r{j}"] = est_a[j]
        arrays[f"x_gbp_r{j}"] = result["X_gbp"][ids]
        arrays[f"x_ref_r{j}"] = result["X_ref"][ids]
        arrays[f"cov_poses_r{j}"] = result["cov_gbp"][ids]
        arrays[f"cov_ref_r{j}"] = result["cov_ref"][ids]
    np.savez_compressed(path, **arrays)


def write_diagnostics(result: dict, run_dir: Path, out: Path) -> dict:
    """Consistency diagnostics (gbp.consistency): factor residuals at the true poses and pose NEES split
    into rotation and translation, for the reference and (if it ran) GBP.

    Writes factor_consistency_odometry.csv, factor_consistency_sightings.csv, pose_consistency.csv and
    returns the consistency block of summary.yaml.
    """
    graph, data, X_true = result["graph"], result["data"], result["X_true"]
    base = read_base_poses(run_dir, len(data.streams))
    marker = result["marker"]
    offsets_true = [true_target_offsets(s.poses, b, marker=marker) for s, b in zip(data.streams, base)]

    true_bias = [float(np.deg2rad(result["drift"].get("yaw_bias_deg_per_m", 0.0)))] * len(data.streams)
    odom_rows = odometry_consistency(graph, X_true, true_bias)
    sight_rows = sighting_consistency(graph, X_true, offsets_true)
    estimates = {"ref": (result["X_ref"], result["cov_ref"])}
    if result["X_gbp"] is not None:
        estimates["gbp"] = (result["X_gbp"], result["cov_gbp"])
    if result.get("cov_pass") is not None:          # N5: GBP means, covariances of the covariance pass
        estimates["gbp_cov"] = (result["X_gbp"], result["cov_pass"]["cov"])
    pose_rows = pose_consistency(graph, X_true, estimates)

    for rows, name in ((odom_rows, "factor_consistency_odometry.csv"),
                       (sight_rows, "factor_consistency_sightings.csv"),
                       (pose_rows, "pose_consistency.csv")):
        if rows:
            write_rows(rows, out / name)
    block = summarize_consistency(odom_rows, sight_rows, pose_rows, list(estimates))
    gauge = {graph.index[0, 0]}
    ratios = {m: summarize_covariance_ratio(covariance_ratio(cov, result["cov_ref"], gauge))
              for m, (_, cov) in estimates.items() if m != "ref"}
    if ratios:
        block["cov_ratio"] = ratios                 # N5: Σ_ref⁻¹ Σ_est per pose, against the reference
    return block


def bias_summary(result: dict) -> list[dict] | None:
    """Per rover yaw-bias estimates (bias_mode "variable", N4) against the truth of the drift model, in °/m:
    reference and (if it ran) GBP mean and σ, and their 1-D NEES (honest mean 1). None without biases."""
    graph = result["graph"]
    if not graph.biases:
        return None
    truth = float(result["drift"].get("yaw_bias_deg_per_m", 0.0))
    ref = result["bias_ref"]
    rows = []
    for i, bv in enumerate(graph.biases):
        row = {"rover": bv.rover, "truth_deg_per_m": truth,
               "prior_sigma_deg_per_m": float(np.degrees(bv.prior_sigma)),
               "ref_mean_deg_per_m": float(np.degrees(ref["mean"][i])),
               "ref_sigma_deg_per_m": float(np.degrees(np.sqrt(ref["var"][i]))),
               "nees_ref": float((np.degrees(ref["mean"][i]) - truth) ** 2 / np.degrees(np.sqrt(ref["var"][i])) ** 2)}
        if result["X_gbp"] is not None:
            mean, var = float(np.degrees(bv.mean)), float(bv.belief.cov()[0, 0])
            sigma = float(np.degrees(np.sqrt(var)))
            row.update({"gbp_mean_deg_per_m": mean, "gbp_sigma_deg_per_m": sigma,
                        "nees_gbp": float((mean - truth) ** 2 / sigma ** 2)})
        rows.append(row)
    return rows


def resolve_drift(args, cslam_session: Path) -> tuple[dict, bool]:
    """Drift settings of the cslam session, changed by --no-drift / --no-bias; and whether the odometry
    is still the cslam session's (only then its ATE is comparable)."""
    drift = drift_of(cslam_session)
    if args.no_drift:       # Phase A sanity check: no drift at all
        return {k: 0.0 for k in drift}, False
    if args.no_bias:        # consistency check: random drift only, so the odometry model is exact
        drift["yaw_bias_deg_per_m"] = 0.0
        return drift, False
    return drift, True


def evaluate_reference_only(args) -> None:
    """--reference-only: build the C1 graph, solve it with the Gauss-Newton reference only (seconds instead of
    the minutes GBP takes) and write the consistency diagnostics. For iterating on the noise model.

    Output: <run>/gbp/<yy-mm-dd_HH-MM>_gt_refC1[_<label>]/ with session.yaml, summary.yaml and the
    diagnostics CSVs of :func:`write_diagnostics`.
    """
    run_dir, cslam_session = args.run.resolve(), sessions.resolve_session(args.cslam_session)
    drift, _ = resolve_drift(args, cslam_session)
    obs_kwargs, c1_kwargs = obs_kwargs_c(args), c1_kwargs_of(args)
    print(f"run {run_dir.name} (reference only), drift {drift}, obs {obs_kwargs}, c1 {c1_kwargs}", flush=True)

    result = run_once(run_dir, drift, obs_kwargs, {"drop_prob": 0.0}, c1_kwargs, with_gbp=False)
    out = new_result_dir(run_dir, args.label, suffix="gt_refC1", root=args.out_root)
    graph = result["graph"]
    kinds = [fn.kind for fn in graph.factors]
    errors = [tangent_error(Xt, Xr) for Xt, Xr in zip(result["X_true"], result["X_ref"])]
    summary = {
        "consistency": write_diagnostics(result, run_dir, out),
        "bias": bias_summary(result),
        "reference": {
            "rot_ref_deg_mean": float(np.mean([e[0] for e in errors])),
            "trans_ref_m_mean": float(np.mean([e[1] for e in errors])),
            "runtime_s": round(float(result["t_ref_s"]), 2),
        },
        "graph": {"n_variables": len(graph.variables), "n_odometry_nodes": kinds.count("odom"),
                  "n_sighting_nodes": kinds.count("obs"), "n_sightings": len(result["observations"]),
                  "n_keyframes": len(result["keyframes"]), "keyframe_step": int(result["step"])},
    }
    (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    sessions.write_manifest(out, run=run_dir.name, created=datetime.now().isoformat(timespec="seconds"),
                            backend="reference_poses", stage="C1", odom="gt_drift",
                            cslam_session=cslam_session.name, drift=drift, observations=obs_kwargs,
                            gbp={"prior_sigma": PRIOR_SIGMA, "weak_prior_sigma": WEAK_PRIOR_SIGMA},
                            c1={**c1_kwargs, "keyframe_step": int(result["step"])})
    print(yaml.safe_dump(summary, sort_keys=False))
    print(f"wrote {out}")


def evaluate_phase_c(args) -> None:
    """Run C1 on one recorded run and write a result session next to Phase A's (see module docstring)."""
    if args.reference_only:
        evaluate_reference_only(args)
        return
    run_dir, cslam_session = args.run.resolve(), sessions.resolve_session(args.cslam_session)
    drift, comparable = resolve_drift(args, cslam_session)
    obs_kwargs, c1_kwargs = obs_kwargs_c(args), c1_kwargs_of(args)
    if args.schedule is None:   # local: exact per rover, needed for the bias variables; sweep otherwise (C1b)
        args.schedule = "local" if args.bias_mode == "variable" else "sweep"
    gbp_kwargs = {**gbp_kwargs_of(args), "schedule": args.schedule}
    if args.bias_mode == "variable" and args.schedule == "flood":
        raise SystemExit("--bias-mode variable needs --schedule local (or sweep)")
    print(f"run {run_dir.name}, drift {drift}, obs {obs_kwargs}, gbp {gbp_kwargs}, c1 {c1_kwargs}", flush=True)
    if not comparable:
        print("note: odometry differs from the cslam session, its ATE is not comparable", flush=True)

    result = run_once(run_dir, drift, obs_kwargs, gbp_kwargs, c1_kwargs)
    out = new_result_dir(run_dir, args.label, suffix="gt_gbpC1", root=args.out_root)
    graph, data = result["graph"], result["data"]
    result["cov_pass"] = None
    if args.cov_method != "none":
        if gbp_kwargs["schedule"] != "local":
            raise SystemExit("--cov-method needs --schedule local")
        t0 = time.perf_counter()
        result["cov_pass"] = covariance_pass(graph, args.cov_method, args.cov_alpha,
                                             inner=args.inner, tol=args.tol)
        result["cov_pass"]["runtime_s"] = time.perf_counter() - t0
    if args.save_state:
        save_state(out / "state.pkl", graph=graph, X_gbp=result["X_gbp"], cov_gbp=result["cov_gbp"],
                   X_ref=result["X_ref"], cov_ref=result["cov_ref"], X_true=result["X_true"],
                   bias_ref=result["bias_ref"], drift=drift, marker=result["marker"],
                   keyframes=result["keyframes"], run=run_dir.name, schedule=gbp_kwargs["schedule"],
                   tol=args.tol, inner=args.inner)

    rows = pose_metrics(graph, result["X_true"], result["X_init"], result["X_gbp"],
                        result["cov_gbp"], result["X_ref"], result["cov_ref"])
    write_rows(rows, out / "poses.csv")

    cslam = evaluate(data.streams, sessions.logs_dir(cslam_session), sessions.bags_dir(cslam_session))
    est_c1 = rover_trajectories(graph, list(result["X_gbp"]), data.odom)
    est_a = [np.einsum("ij,njk->nik", F, odom) for F, odom in zip(result["F_A"], data.odom)]
    eval_c1 = trajectory_eval_poses(data, est_c1, cslam)
    eval_a = trajectory_eval_poses(data, est_a, cslam)
    write_ate_csv(eval_c1, out / "ate.csv")
    write_estimate_npz(result, est_c1, est_a, out / "estimate.npz")
    write_results(result, cslam, est_c1, est_a, out, gbp_kwargs.get("schedule", "flood"))

    comm = result["comm"]
    kinds = [fn.kind for fn in graph.factors]
    merged = sorted(int(t.robot_id) for t in cslam.tracks if t.merged and len(t.optimized))
    if len(merged) < len(data.streams):
        print(f"note: cslam merged only rovers {merged}; compare with ate_mean_on_cslam_merged", flush=True)
    summary = {
        "poses": summarize_poses(rows),
        # all rovers for GBP; cslam's own numbers cover only the rovers it merged
        "ate_mean": {"gbp_c1": mean_ate(eval_c1), "gbp_phase_a": mean_ate(eval_a), "cslam": mean_ate(cslam)},
        # like for like: every method averaged over the rovers cslam merged (use these to compare with cslam)
        "cslam_merged_rovers": merged,
        "ate_mean_on_cslam_merged": {"gbp_c1": mean_ate(eval_on(data, est_c1, cslam, set(merged))),
                                     "gbp_phase_a": mean_ate(eval_on(data, est_a, cslam, set(merged))),
                                     "cslam": mean_ate(cslam)},
        "comparable_to_cslam": comparable,
        "graph": {
            "n_rovers": len(data.streams),
            "n_keyframes": len(result["keyframes"]),
            "keyframe_step": int(result["step"]),
            "n_variables": len(graph.variables),
            "n_odometry_nodes": kinds.count("odom"),
            "n_sighting_nodes": kinds.count("obs"),
            "n_sightings": len(result["observations"]),
        },
        "gbp": {
            "gn_steps": len(result["history"]),
            "gn_converged": len(result["history"]) < gbp_kwargs["outer"],
            "schedule": gbp_kwargs.get("schedule", "flood"),
            "inner_iterations": [int(i) for i in result["iterations"]],   # rounds with schedule sweep
            "messages_sent": int(sum(comm.sent.values())),
            "messages_dropped": int(comm.dropped),
            "runtime_s": round(float(result["t_gbp_s"]), 2),
        },
        "reference": {"runtime_s": round(float(result["t_ref_s"]), 2)},
    }
    if args.diagnose:
        summary["consistency"] = write_diagnostics(result, run_dir, out)
    if result["cov_pass"] is not None:
        cp = result["cov_pass"]
        summary["cov_pass"] = {"method": args.cov_method, "alpha": args.cov_alpha, "rounds": int(cp["rounds"]),
                               "converged": cp["converged"], "runtime_s": round(float(cp["runtime_s"]), 2),
                               "shift_trans_m_max": float(cp["shift_trans_m"].max()),
                               "shift_rot_deg_max": float(cp["shift_rot_deg"].max()),
                               "weights": [float(w) for w in cp["weights"]]}
    if graph.biases:
        summary["bias"] = bias_summary(result)
    (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    sessions.write_manifest(out, run=run_dir.name, created=datetime.now().isoformat(timespec="seconds"),
                            backend="gbp_poses", stage="C1", odom="gt_drift", cslam_session=cslam_session.name,
                            drift=drift, observations=obs_kwargs,
                            gbp={**gbp_kwargs, "prior_sigma": PRIOR_SIGMA, "weak_prior_sigma": WEAK_PRIOR_SIGMA,
                                 "cov_method": args.cov_method, "cov_alpha": args.cov_alpha},
                            c1={**c1_kwargs, "keyframe_step": int(result["step"])})
    # after session.yaml / summary.yaml / estimate.npz: the figure's setup rows come from them
    from eval_session import plot_gbp_session  # noqa: E402   same figure as tools/eval_session.py
    plot_gbp_session(eval_c1, out, run_dir, "gbp_c1")

    print(yaml.safe_dump(summary, sort_keys=False))
    print(f"wrote {out}")


def write_convergence_csv(result: dict, schedule: str, path: Path) -> None:
    """convergence.csv: per Gauss-Newton step the inner steps used and GBP's largest gap to the reference."""
    rows = []
    for g, (means, inner) in enumerate(zip(result["history"], result["iterations"])):
        gaps = [tangent_error(X_ref, X) for X_ref, X in zip(result["X_ref"], means)]
        rows.append(dict(gn_step=g + 1, inner=int(inner), schedule=schedule,
                         gap_trans_max_m=max(e[1] for e in gaps), gap_rot_max_deg=max(e[0] for e in gaps)))
    if rows:
        write_rows(rows, path)


def write_results(result: dict, cslam, est_c1: list[np.ndarray], est_a: list[np.ndarray], out: Path,
                  schedule: str) -> None:
    """The common CSV results (gbp.results) of this session plus its figures (visualization.gbp_plots)."""
    data, graph = result["data"], result["graph"]
    K = len(result["keyframes"])
    est_ref = rover_trajectories(graph, list(result["X_ref"]), data.odom)
    covs = {}
    # with an N5 covariance pass, GBP's reported covariances are the pass's (means stay GBP's)
    cov_gbp = result["cov_pass"]["cov"] if result.get("cov_pass") is not None else result["cov_gbp"]
    for j, stream in enumerate(data.streams):
        ids = [graph.index[j, k] for k in range(K)]
        covs[("gbp_c1", stream.robot_id)] = (result["keyframes"], cov_gbp[ids])
        covs[("reference_c1", stream.robot_id)] = (result["keyframes"], result["cov_ref"][ids])
    res = gbp_results(data.streams, cslam, data.odom,
                      {"phase_a": est_a, "gbp_c1": est_c1, "reference_c1": est_ref}, data.gt_frames[0], covs,
                      [(o.frame, o.observer, o.target) for o in result["observations"]])
    results_csv.write(res, out)
    write_convergence_csv(result, schedule, out / "convergence.csv")
    name = out.name
    plots.errors_over_time(res, out / "errors_over_time.png", title=f"{name}: anchored position error")
    plots.consistency(out / "poses.csv", out / "consistency.png", title=f"{name}: consistency")
    if (out / "convergence.csv").is_file():
        plots.convergence(out / "convergence.csv", out / "convergence.png", title=f"{name}: GBP vs reference")


#####################################
## CLI                             ##
#####################################


def obs_kwargs_c(args) -> dict:
    """Phase A's observation settings plus the sighting marker (C1 only; load() takes it)."""
    return {**obs_kwargs_of(args), "marker": args.marker}


def c1_kwargs_of(args) -> dict:
    """The C1-specific settings, as stored in session.yaml."""
    return {k: getattr(args, k) for k in C1_KEYS}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("run", type=Path, help="multi_rover_setup run folder")
    parser.add_argument("--cslam-session", type=Path, required=True,
                        help="gt_drift cslam session of the same run (drift settings + keyframes to compare at)")
    parser.add_argument("--sigma-px", type=float, default=2.0, help="pixel noise σ [px]")
    parser.add_argument("--range-rel", type=float, default=0.02, help="range noise σ, relative part")
    parser.add_argument("--range-abs", type=float, default=0.05, help="range noise σ, absolute part [m]")
    parser.add_argument("--marker", choices=("body", "world"), default="body",
                        help="sighting target: rigid on the rover body (sightings recomputed from GT), or the "
                             "recorder's world-z target (median offset error, see docs/gbp_consistency_findings.md)")
    parser.add_argument("--every-s", type=float, default=1.0, help="one observation frame (= keyframe) every N seconds")
    parser.add_argument("--seed", type=int, default=0, help="observation-noise seed (and Comm seed)")
    parser.add_argument("--no-drift", action="store_true",
                        help="drift-free odometry (sanity check; cslam's ATE is then not comparable)")
    parser.add_argument("--no-bias", action="store_true",
                        help="yaw bias 0, random drift kept: the odometry model is exact (NEES ≈ 6 check)")
    parser.add_argument("--bias-mode", choices=("ignore", "inflate", "variable"), default="ignore",
                        help="how the odometry treats the yaw bias; variable: one bias unknown per rover (N4, "
                             "sweep schedule only)")
    parser.add_argument("--bias-prior-deg-per-m", type=float, default=0.5,
                        help="σ of the zero-mean prior on each rover's yaw bias, with --bias-mode variable [°/m]")
    parser.add_argument("--odom-floor-rad", type=float, default=1e-4, help="odometry covariance floor, rotation [rad]")
    parser.add_argument("--odom-floor-m", type=float, default=1e-3, help="odometry covariance floor, translation [m]")
    parser.add_argument("--max-s", type=float, default=None, help="pose graph over the first N seconds only")
    parser.add_argument("--outer", type=int, default=20, help="max Gauss-Newton steps")
    parser.add_argument("--inner", type=int, default=2000, help="max GBP iterations (flood) or rounds (sweep) per step")
    parser.add_argument("--tol", type=float, default=1e-8,
                        help="inner loop stops below this belief change (1e-10 is not reached on recorded data)")
    parser.add_argument("--step-tol", type=float, default=1e-8)
    parser.add_argument("--damping", type=float, default=0.0)
    parser.add_argument("--drop-prob", type=float, default=0.0, help="message drop probability")
    parser.add_argument("--schedule", choices=("sweep", "flood", "local"), default=None,
                        help="inner GBP step: sweeps along each chain + one exchange (C1b, default), flooding, or "
                             "an exact solve per rover + one exchange (N4; default with --bias-mode variable)")
    parser.add_argument("--reference-only", action="store_true",
                        help="skip GBP: Gauss-Newton reference + consistency diagnostics only (seconds, not minutes)")
    parser.add_argument("--diagnose", action="store_true",
                        help="also write the consistency diagnostics (always on with --reference-only)")
    parser.add_argument("--label", help="suffix of the result folder (letters, digits, '-', '.')")
    parser.add_argument("--out-root", type=Path, default=None, help="result folder root (default <run>/gbp)")
    parser.add_argument("--save-state", action="store_true",
                        help="write state.pkl (converged graph, truth, reference) for tools/gbp_n5.py")
    parser.add_argument("--cov-method", choices=COV_METHODS, default="none",
                        help="N5 covariance pass after GBP (schedule local): alpha | degree | ci")
    parser.add_argument("--cov-alpha", type=float, default=0.5, help="weight for --cov-method alpha")

    evaluate_phase_c(parser.parse_args(argv))


if __name__ == "__main__":
    main()
