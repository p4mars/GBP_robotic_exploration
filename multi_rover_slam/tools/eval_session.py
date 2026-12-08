#!/usr/bin/env python3
"""Evaluate one session against the ground truth and (re-)draw its trajectory figure, without rerunning it.

A SLAM session <run>/slam/<session>/ (a run folder means its newest one, slam/latest): reads the cslam logs
and writes into the session folder ate.csv, lc_accuracy.csv, lc_funnel.csv, vo_health.csv, summary.yaml,
loop_closures.png and the trajectory plot.

A GBP session <run>/gbp/<session>/ (Phase A or C1, recognised by its estimate.npz): rebuilds the evaluation
from the stored estimate and odometry, scored at the keyframes of the session's cslam session (same points,
same metric code as Swarm-SLAM), prints the ATE table and redraws only the trajectory plot. Nothing else in
the session is touched.

The plot is trajectories_indiv.png (one panel per rover, default) or trajectories.png (all rovers in one
plot, --plot combined); --out writes it elsewhere.

Usage (from the repo root, or /root/ws in the Swarm-SLAM container):
    python3 multi_rover_slam/tools/eval_session.py multi_rover_slam/out/multi_rover_setup/latest [--plot combined]
    python3 multi_rover_slam/tools/eval_session.py <run>/slam/26-11-19_14-05_vo
    python3 multi_rover_slam/tools/eval_session.py <run>/gbp/26-12-07_18-16_gt_gbpC1_body-biasvar [--out x.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # multi_rover_slam/

from cslam_bridge import load_run  # noqa: E402
from cslam_bridge import session as sessions  # noqa: E402
from cslam_bridge.evaluate import (  # noqa: E402
    Evaluation,
    evaluate,
    loop_closure_errors,
    loop_closure_funnel,
    session_summary,
    vo_health,
    write_ate_csv,
    write_lc_accuracy_csv,
    write_lc_funnel_csv,
    write_vo_health_csv,
)
from cslam_bridge.odometry import drifted_odometry  # noqa: E402
from visualization import style as S  # noqa: E402
from visualization.trajectories import (  # noqa: E402
    _fmt_duration,
    plot_loop_closures,
    plot_trajectories,
    plot_trajectories_indiv,
)

ESTIMATE = "estimate.npz"
PLOT_NAMES = {"indiv": "trajectories_indiv.png", "combined": "trajectories.png"}


#####################################
## Shared                          ##
#####################################


def is_gbp_session(path: Path) -> bool:
    return (Path(path) / ESTIMATE).is_file()


def read_scene(run_dir: Path) -> dict | None:
    path = run_dir / "scene.yaml"
    return yaml.safe_load(path.read_text()) if path.is_file() else None


def plot_session(result: Evaluation, session: Path, run_dir: Path, method: str, plot: str = "indiv",
                 out: Path | None = None, extra_rows: list[tuple[str, str]] | None = None) -> Path:
    """Draw the trajectory figure of ``session`` (``plot``: indiv | combined); returns its path."""
    path = Path(out) if out is not None else session / PLOT_NAMES[plot]
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = read_scene(run_dir)
    if plot == "indiv":
        plot_trajectories_indiv(result, path, scene, run_dir, session, method=method, extra_rows=extra_rows)
    else:
        plot_trajectories(result, path, scene, method=method, extra_rows=extra_rows)
    return path


def print_ate(result: Evaluation, short: str) -> None:
    print(f"{'robot':>5} {'points':>6} {'ATE odom':>9} {'ATE ' + short:>9} {'(joint)':>8} "
          f"{'RPE1m odom':>10} {'RPE1m ' + short:>10}  [m, anchored at the first GT pose]")
    for t in result.tracks:
        print(f"{'r%d' % t.robot_id:>5} {len(t.keys):>6} {t.ate_odometry:>9.3f} {t.ate_optimized_anchored:>9.3f} "
              f"{t.ate_optimized:>8.3f} {t.rpe_odometry(1.0):>10.3f} {t.rpe_optimized(1.0):>10.3f}")


#####################################
## GBP sessions                    ##
#####################################


def gbp_method(npz) -> str:
    """``gbp_c1`` (per-pose estimate, has keyframes) or ``phase_a`` (one frame per rover)."""
    return "gbp_c1" if "keyframes" in npz.files else "phase_a"


def gbp_odometry(npz, streams, manifest: dict) -> list[np.ndarray]:
    """The odometry the session ran on: stored in estimate.npz, else regenerated from its drift settings."""
    if all(f"odom_r{j}" in npz.files for j in range(len(streams))):
        odom = [npz[f"odom_r{j}"] for j in range(len(streams))]
    else:
        drift = manifest.get("drift") or {}
        odom = [drifted_odometry(s.poses, seed=s.robot_id, **{k: float(v) for k, v in drift.items()})
                for s in streams]
    for j, (o, s) in enumerate(zip(odom, streams)):
        if len(o) != len(s):
            raise SystemExit(f"rover {j}: {len(o)} odometry poses in {ESTIMATE}, {len(s)} frames in the run")
    return odom


def evaluate_gbp_session(session: Path) -> tuple[Evaluation, str, Evaluation]:
    """``(evaluation, method, cslam evaluation)`` of a GBP session, from its estimate.npz alone.

    Scored like the GBP tools score it at the end of a run: at the keyframes of the session's cslam session,
    with the same odometry, anchoring and joint alignment (``gbp_phase_a.trajectory_eval_poses``).
    """
    from gbp_phase_a import trajectory_eval_poses  # tools/ is on sys.path when run as a script

    session = Path(session).resolve()
    run_dir = session.parents[1]
    manifest = sessions.read_manifest(session)
    if "cslam_session" not in manifest:
        raise SystemExit(f"{session}/session.yaml names no cslam_session")
    cslam_session = run_dir / sessions.SLAM_DIR / manifest["cslam_session"]
    streams = load_run(run_dir)
    npz = np.load(session / ESTIMATE)
    data = SimpleNamespace(streams=streams, odom=gbp_odometry(npz, streams, manifest))
    est = [npz[f"est_r{j}"] for j in range(len(streams))]
    cslam = evaluate(streams, sessions.logs_dir(cslam_session), sessions.bags_dir(cslam_session))
    return trajectory_eval_poses(data, est, cslam), gbp_method(npz), cslam


def gbp_setup_rows(session: Path) -> list[tuple[str, str]]:
    """Setup rows specific to a GBP session (estimate, drift, sightings, GN steps, runtime), from the files
    it holds; rows whose source is missing are left out."""
    session = Path(session)
    manifest = sessions.read_manifest(session)
    summary_path = session / "summary.yaml"
    summary = (yaml.safe_load(summary_path.read_text()) or {}) if summary_path.is_file() else {}
    npz_path = session / ESTIMATE
    npz = np.load(npz_path) if npz_path.is_file() else None

    rows = []
    if npz is not None and gbp_method(npz) != "gbp_c1":
        rows.append(("Estimate", S.method_label(gbp_method(npz))))
    drift = manifest.get("drift")
    if drift:
        rows.append(("Odometry drift", f"yaw {drift.get('yaw_bias_deg_per_m', 0):g} ± "
                                       f"{drift.get('yaw_sigma_deg_per_m', 0):g} °/m"))
    n_sightings = len(npz["factor_pairs"]) if npz is not None and "factor_pairs" in npz.files else None
    if n_sightings is not None:
        obs = manifest.get("observations") or {}
        every = f", every {obs['every_s']:g} s" if "every_s" in obs else ""
        rows.append(("Sightings", f"{n_sightings}{every}"))
    gbp = summary.get("gbp") if isinstance(summary.get("gbp"), dict) else {}
    gn = gbp.get("gn_steps", summary.get("gn_steps"))
    if gn is not None:
        schedule = gbp.get("schedule") or (manifest.get("gbp") or {}).get("schedule")
        rows.append(("GN steps", f"{gn}" + (f", {schedule} schedule" if schedule else "")))
    if gbp.get("runtime_s") is not None:
        rows.append(("GBP time", _fmt_duration(float(gbp["runtime_s"]))))
    return rows


def plot_gbp_session(result: Evaluation, session: Path, run_dir: Path, method: str, plot: str = "indiv",
                     out: Path | None = None) -> Path:
    """The GBP session's trajectory figure with its setup rows; used by eval_session and the GBP tools."""
    return plot_session(result, session, run_dir, method, plot, out, extra_rows=gbp_setup_rows(session))


def eval_gbp(session: Path, plot: str, out: Path | None) -> None:
    session = Path(session).resolve()
    result, method, _ = evaluate_gbp_session(session)
    print(f"GBP session: {session} ({S.method_label(method)})")
    print_ate(result, "GBP")
    path = plot_gbp_session(result, session, session.parents[1], method, plot, out)
    print(f"wrote {path}")


#####################################
## SLAM sessions                   ##
#####################################


def eval_slam(path: Path, plot: str, out: Path | None) -> None:
    session = sessions.resolve_session(path)
    run_dir = sessions.run_dir_of(session)
    streams = load_run(run_dir)
    result = evaluate(streams, sessions.logs_dir(session), sessions.bags_dir(session))
    print(f"session: {session} (odometry: {sessions.odom_mode(session)})")
    print(f"graph: {result.log_dir}")
    print(f"inter-robot loop closures: {len(result.loop_closures)}")
    print_ate(result, "SLAM")

    write_ate_csv(result, session / "ate.csv")
    plot_path = plot_session(result, session, run_dir, "cslam", plot, out)
    outputs = ["ate.csv", str(plot_path.relative_to(session)) if plot_path.parent == session else str(plot_path)]
    lc_errors = loop_closure_errors(result, streams)
    if lc_errors:
        write_lc_accuracy_csv(lc_errors, session / "lc_accuracy.csv")
        outputs.append("lc_accuracy.csv")
    log = session / "pipeline.log"
    funnel = loop_closure_funnel(log) if log.is_file() else {}
    if funnel:
        write_lc_funnel_csv(funnel, session / "lc_funnel.csv")
        outputs.append("lc_funnel.csv")
    health = vo_health(log, {st.robot_id: len(st) for st in streams}) if log.is_file() else {}
    if health:
        print(f"{'robot':>5} {'frames':>6} {'VO processed':>12} {'VO tracked':>10}")
        for rid, h in health.items():
            print(f"{'r%d' % rid:>5} {h.frames:>6} {h.processed:>12} {h.tracked:>10}")
        write_vo_health_csv(health, session / "vo_health.csv")
        outputs.append("vo_health.csv")
    if plot_loop_closures(result, streams, session / "loop_closures.png"):
        outputs.append("loop_closures.png")
    summary = session_summary(result, lc_errors, funnel, health)
    (session / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    outputs.append("summary.yaml")
    print("summary: " + ", ".join(f"{k}={v}" for k, v in summary.items()))
    print(f"wrote {', '.join(outputs)} to {session}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("path", type=Path,
                        help="SLAM session, GBP session (has estimate.npz), or a run folder (its newest SLAM session)")
    parser.add_argument("--plot", choices=tuple(PLOT_NAMES), default="indiv",
                        help="indiv: one panel per rover (trajectories_indiv.png); "
                             "combined: all rovers in one plot (trajectories.png)")
    parser.add_argument("--out", type=Path, help="write the trajectory plot here instead of into the session")
    args = parser.parse_args()
    if is_gbp_session(args.path):
        eval_gbp(args.path, args.plot, args.out)
    else:
        eval_slam(args.path, args.plot, args.out)


if __name__ == "__main__":
    main()
