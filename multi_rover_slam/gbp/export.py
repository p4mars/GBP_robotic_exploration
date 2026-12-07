"""Build the common CSV results (gbp.results) for GBP sessions, Phase A sessions and cslam sessions.

- ``gbp_results``: used by tools/gbp_phase_c.py at the end of a run (and for older sessions from their
  estimate.npz by ``export_session``).
- ``cslam_results``: Swarm-SLAM sessions; cslam's estimate for a rover it never merged is its odometry
  (rule F3: counted, but outside the shared map).
- ``export_session``: any session folder -> its four CSV files, without rerunning anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cslam_bridge import session as sessions
from cslam_bridge.evaluate import decode_key, evaluate
from cslam_bridge.run_data import load_run

from .evaluation import reconstruct_trajectory
from .results import Results, Track, eval_points, fit_alignments, frame_numbers, make_tracks, write


def sighting_events(streams, sightings: list[tuple[int, int, int]]) -> list[dict]:
    """events.csv rows from (stream index, observer, target) triples."""
    by_id = {s.robot_id: s for s in streams}
    out = []
    for index, observer, target in sightings:
        s = by_id[observer]
        out.append(dict(stamp=float(s.stamps[index]), frame=int(frame_numbers(s)[index]), type="sighting",
                        rover_a=observer, rover_b=target))
    return out


def gbp_results(
    streams,                                    # CameraStreams of the run
    cslam,                                      # cslam Evaluation: evaluation points (rule F2)
    odom: list[np.ndarray],                     # per stream (N,4,4) odometry (identical for all methods, F1)
    methods: dict[str, list[np.ndarray]],       # method -> per stream (N,4,4) estimate, shared frame
    world_from_shared: np.ndarray,              # exact shared -> world (rover 0's true first camera pose)
    covariances: dict | None = None,            # (method, rover) -> (stream indices (K,), cov (K,6,6)); poses from methods
    sightings: list[tuple[int, int, int]] | None = None,
    ) -> Results:
    """Results of one GBP session: odometry (outside the shared map) plus each GBP method."""
    points = eval_points(streams, cslam)
    results = Results()
    results.tracks += make_tracks("odometry", streams, odom, points, in_shared_map=[False] * len(streams))
    for method, est in methods.items():
        results.tracks += make_tracks(method, streams, est, points)
    by_id = {s.robot_id: s for s in streams}
    j_of = {s.robot_id: j for j, s in enumerate(streams)}
    for (method, rover), (index, cov) in (covariances or {}).items():
        index = np.asarray(index, dtype=int)
        results.covariances[(method, rover)] = (frame_numbers(by_id[rover])[index], np.asarray(cov),
                                                np.asarray(methods[method][j_of[rover]])[index])
    results.events = sighting_events(streams, sightings or [])
    fit_alignments(results, {m: world_from_shared for m in methods})
    return results


def cslam_results(streams, cslam, odom: list[np.ndarray | None] | None = None) -> Results:
    """Results of one cslam session: cslam and odometry. Merged rovers: cslam's optimized keyframes (in its
    shared frame) and its logged keyframe odometry. Unmerged rovers: odometry for both, outside the shared
    map, if ``odom`` (recomputed, gt_drift sessions) is given; else they are left out."""
    points = eval_points(streams, cslam)
    track_of = {t.robot_id: t for t in cslam.tracks}
    results = Results()
    for j, (stream, (idx, stamps)) in enumerate(zip(streams, points)):
        frames, gt = frame_numbers(stream)[idx], stream.poses[idx]
        track = track_of.get(stream.robot_id)
        rid = int(stream.robot_id)
        if track is not None and track.merged and len(track.optimized_poses):
            results.tracks.append(Track("cslam", rid, frames, idx, stamps, track.optimized_poses, gt, True))
            results.tracks.append(Track("odometry", rid, frames, idx, stamps, track.odometry_poses, gt, False))
        elif odom is not None and odom[j] is not None:
            est = np.asarray(odom[j])[idx]
            results.tracks.append(Track("cslam", rid, frames, idx, stamps, est, gt, False))
            results.tracks.append(Track("odometry", rid, frames, idx, stamps, est, gt, False))
    by_id = {s.robot_id: s for s in streams}
    for a, b in cslam.loop_closures:
        if a not in cslam.stamps or b not in cslam.stamps:
            continue
        (ra, _), (rb, _) = decode_key(a), decode_key(b)
        stamp = max(cslam.stamps[a], cslam.stamps[b])
        later = by_id[ra if cslam.stamps[a] >= cslam.stamps[b] else rb]
        results.events.append(dict(stamp=stamp, frame=int(frame_numbers(later)[later.nearest(stamp)]),
                                   type="loop_closure", rover_a=ra, rover_b=rb))
    fit_alignments(results)
    return results


def _gt_drift_odometry(session: Path, streams) -> list[np.ndarray] | None:
    """The run's odometry as cslam saw it, recomputed for gt_drift sessions (None for VO sessions)."""
    manifest = sessions.read_manifest(session)
    if manifest.get("odom") != "gt_drift":
        return None
    from cslam_bridge.odometry import drifted_odometry
    d = manifest.get("drift") or {}
    seed = int(d.get("seed", 0))
    return [drifted_odometry(s.poses, trans_sigma=float(d.get("trans", 0.0)),
                             yaw_bias_deg_per_m=float(d.get("yaw_deg_per_m", 0.0)),
                             yaw_sigma_deg_per_m=float(d.get("yaw_sigma_deg_per_m", 0.0)),
                             seed=seed + s.robot_id) for s in streams]


def export_session(session_dir: str | Path) -> Path:
    """Write the CSV results of an existing session (cslam: <run>/slam/<s>; GBP: <run>/gbp/<r> with
    estimate.npz) next to its other files. Returns the folder."""
    d = Path(session_dir).resolve()
    if (d / "estimate.npz").is_file():
        run_dir = d.parents[1]
        manifest = sessions.read_manifest(d)
        cslam_session = run_dir / sessions.SLAM_DIR / manifest["cslam_session"]
        streams = load_run(run_dir)
        cslam = evaluate(streams, sessions.logs_dir(cslam_session), sessions.bags_dir(cslam_session))
        npz = np.load(d / "estimate.npz")
        n = len(streams)
        odom = [npz[f"odom_r{j}"] for j in range(n)]
        sightings = [(int(f), int(i), int(t)) for f, (i, t) in
                     zip(npz["factor_frames"], np.asarray(npz["factor_pairs"]).reshape(-1, 2))]
        if "keyframes" in npz:          # C1
            kf = np.asarray(npz["keyframes"], dtype=int)
            methods = {"phase_a": [npz[f"init_r{j}"] for j in range(n)],
                       "gbp_c1": [npz[f"est_r{j}"] for j in range(n)],
                       "reference_c1": [reconstruct_trajectory(npz[f"x_ref_r{j}"], odom[j], kf) for j in range(n)]}
            covs = {("gbp_c1", streams[j].robot_id): (kf, npz[f"cov_poses_r{j}"]) for j in range(n)}
            for j in range(n):
                if f"cov_ref_r{j}" in npz:
                    covs[("reference_c1", streams[j].robot_id)] = (kf, npz[f"cov_ref_r{j}"])
        else:                           # Phase A
            methods = {"phase_a": [npz[f"est_r{j}"] for j in range(n)]}
            covs = {}
        results = gbp_results(streams, cslam, odom, methods, npz["world_from_shared"], covs, sightings)
    elif sessions.is_session(d):
        streams = load_run(sessions.run_dir_of(d))
        cslam = evaluate(streams, sessions.logs_dir(d), sessions.bags_dir(d))
        results = cslam_results(streams, cslam, _gt_drift_odometry(d, streams))
    else:
        raise ValueError(f"{d} is neither a GBP result (estimate.npz) nor a cslam session")
    write(results, d)
    return d
