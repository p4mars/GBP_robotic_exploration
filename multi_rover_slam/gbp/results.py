"""Common result format of every method (odometry, Phase A, GBP C1, reference, cslam): CSV files per session.

One contract for all methods, so plots, comparisons and overseer layers never need per-method code and
every method is scored the same way (docs/gbp_visualization_strategy.md, rules F1–F8):

``trajectories.csv``  one row per method, rover and evaluation point (cslam keyframe stamps; every frame
                      for rovers cslam never merged): estimate in the method's shared frame + ground truth.
``covariances.csv``   claimed 6x6 covariance per method, rover and keyframe, with the estimated pose it
                      belongs to (GBP, reference only).
``events.csv``        sightings and loop closures (what corrected the estimates).
``alignment.csv``     per method the shared frame -> world transforms: ``umeyama`` (fitted on the evaluation
                      points, as the joint ATE) and ``anchor`` (exact, no fit); ``rover_anchor`` per rover for
                      tracks outside the shared map (odometry, cslam's unmerged rovers).

Poses are camera poses as position + quaternion (x, y, z, qx, qy, qz, qw), covariances as their 21
upper-triangle entries in ``[rot, trans]`` order (right-perturbation tangent of the estimate).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cslam_bridge.evaluate import anchor_to_first, rmse, transform_points, umeyama

TRAJECTORIES, COVARIANCES, EVENTS, ALIGNMENT = "trajectories.csv", "covariances.csv", "events.csv", "alignment.csv"

# One style per method everywhere (static figures and overseer videos, rule V-F4). Rover identity in videos
# comes from the rover colours; there the method is told apart by linestyle and head marker.
METHOD_STYLE = {
    "odometry": dict(color="#8c8c8c", linestyle=(0, (2, 2)), marker="x"),
    "phase_a": dict(color="#e69f00", linestyle=(0, (1, 1.5)), marker="s"),
    "gbp_c1": dict(color="#0072b2", linestyle="-", marker="D"),
    "reference_c1": dict(color="#56b4e9", linestyle=(0, (6, 2)), marker="+"),
    "cslam": dict(color="#cc3311", linestyle=(0, (4, 2)), marker="o"),
}

METHOD_LABELS = {
    "odometry": "odometry",
    "phase_a": "GBP Phase A (frames)",
    "gbp_c1": "GBP C1 (poses)",
    "reference_c1": "C1 reference (centralized)",
    "cslam": "Swarm-SLAM",
}
ALL_ROVERS = -1
_UPPER = np.triu_indices(6)
POSE_COLS = ["x", "y", "z", "qx", "qy", "qz", "qw"]
GT_COLS = [f"gt_{c}" for c in POSE_COLS]
COV_COLS = [f"c{i}{j}" for i, j in zip(*_UPPER)]
T_COLS = [f"t{i}{j}" for i in range(4) for j in range(4)]


@dataclass
class Track:
    """One method's estimate of one rover at its evaluation points."""
    method: str
    rover: int                  # robot id
    frames: np.ndarray          # (K,) recorded frame numbers (time lookup in the overseer)
    index: np.ndarray           # (K,) index into the rover's camera stream
    stamps: np.ndarray          # (K,) ROS stamps
    est: np.ndarray             # (K,4,4) estimate in the method's shared frame
    gt: np.ndarray              # (K,4,4) ground truth, world frame
    in_shared_map: bool = True  # False: not placed in the shared frame (odometry, cslam's unmerged rovers)


@dataclass
class Results:
    tracks: list[Track] = field(default_factory=list)
    covariances: dict = field(default_factory=dict)     # (method, rover) -> (frames (K,), cov (K,6,6), est (K,4,4))
    events: list[dict] = field(default_factory=list)    # stamp, frame, type, rover_a, rover_b
    alignments: dict = field(default_factory=dict)      # (method, rover | ALL_ROVERS, mode) -> (4,4)

    def methods(self) -> list[str]:
        return list(dict.fromkeys(t.method for t in self.tracks))

    def of(self, method: str) -> list[Track]:
        return [t for t in self.tracks if t.method == method]

    def world_poses(self, track: Track, mode: str = "umeyama") -> np.ndarray:
        """(K,4,4) world poses of a track: rover anchor outside the shared map, else the method's alignment."""
        T = self.alignments.get((track.method, track.rover, "rover_anchor")) if not track.in_shared_map else None
        if T is None:
            T = self.alignments[(track.method, ALL_ROVERS, mode)]
        return T @ track.est


# ====================================================================== building

def eval_points(streams, cslam) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per stream: (stream indices, stamps) where every method is scored: cslam's keyframes for merged rovers,
    every frame otherwise (the rule of tools/gbp_phase_a.trajectory_eval_poses)."""
    track_of = {t.robot_id: t for t in cslam.tracks}
    out = []
    for stream in streams:
        track = track_of.get(stream.robot_id)
        if track is not None and track.merged and track.keys:
            stamps = np.array([cslam.stamps[k] for k in track.keys])
            idx = np.array([stream.nearest(s) for s in stamps], dtype=int)
        else:
            idx = np.arange(len(stream))
            stamps = np.asarray(stream.stamps, dtype=float)
        out.append((idx, stamps))
    return out


def frame_numbers(stream) -> np.ndarray:
    """Recorded frame number of every stream index (from the image file names)."""
    return np.array([int(p.stem) for p in stream.rgb], dtype=int)


def make_tracks(method: str, streams, est_poses: list[np.ndarray | None], points, in_shared_map=None) -> list[Track]:
    """Tracks of one method: est_poses per stream (N,4,4) every frame, or None for rovers without estimate."""
    tracks = []
    for j, (stream, (idx, stamps)) in enumerate(zip(streams, points)):
        if est_poses[j] is None:
            continue
        tracks.append(Track(method, int(stream.robot_id), frame_numbers(stream)[idx], idx, stamps,
                            np.asarray(est_poses[j])[idx], stream.poses[idx],
                            True if in_shared_map is None else bool(in_shared_map[j])))
    return tracks


def fit_alignments(results: Results, world_from_shared: dict[str, np.ndarray] | None = None) -> None:
    """Fill results.alignments for every method (rules V-F1): ``umeyama`` fitted on the positions of all
    in-map tracks (as the joint ATE), ``anchor`` exact if given in world_from_shared, else from the lowest
    in-map rover's first point, and ``rover_anchor`` for every track outside the shared map."""
    world_from_shared = world_from_shared or {}
    for method in results.methods():
        tracks = results.of(method)
        in_map = [t for t in tracks if t.in_shared_map]
        for t in tracks:
            if not t.in_shared_map:
                results.alignments[(method, t.rover, "rover_anchor")] = t.gt[0] @ np.linalg.inv(t.est[0])
        if not in_map:
            continue
        src = np.concatenate([t.est[:, :3, 3] for t in in_map])
        dst = np.concatenate([t.gt[:, :3, 3] for t in in_map])
        results.alignments[(method, ALL_ROVERS, "umeyama")] = umeyama(src, dst)
        first = min(in_map, key=lambda t: t.rover)
        results.alignments[(method, ALL_ROVERS, "anchor")] = world_from_shared.get(
            method, first.gt[0] @ np.linalg.inv(first.est[0]))


# ====================================================================== metrics

def ate(results: Results, method: str, rover_ids: set[int] | None = None) -> dict:
    """Mean ATE of one method over a rover set (all its tracks if None), the same definitions as
    cslam_bridge.evaluate: anchored = each rover moved to its first GT pose; joint = one Umeyama transform
    refit on the in-map tracks of this set; coverage = in-map rovers / rovers."""
    tracks = [t for t in results.of(method) if rover_ids is None or t.rover in rover_ids]
    if not tracks:
        return {"anchored_m": None, "joint_m": None, "coverage": 0.0, "n_rovers": 0}
    anchored = [rmse(anchor_to_first(t.est, t.gt[0]), t.gt[:, :3, 3]) for t in tracks]
    in_map = [t for t in tracks if t.in_shared_map]
    joint = None
    if in_map:
        T = umeyama(np.concatenate([t.est[:, :3, 3] for t in in_map]), np.concatenate([t.gt[:, :3, 3] for t in in_map]))
        joint = float(np.mean([rmse(transform_points(T, t.est[:, :3, 3]), t.gt[:, :3, 3]) for t in in_map]))
    return {"anchored_m": float(np.mean(anchored)), "joint_m": joint,
            "coverage": len(in_map) / len(tracks), "n_rovers": len(tracks)}


def anchored_errors(track: Track) -> np.ndarray:
    """(K,) position error [m] of a track anchored at its first GT pose (the per-point anchored ATE)."""
    return np.linalg.norm(anchor_to_first(track.est, track.gt[0]) - track.gt[:, :3, 3], axis=1)


# ====================================================================== CSV io

def _pose_row(T: np.ndarray) -> list[float]:
    q = Rotation.from_matrix(T[:3, :3]).as_quat()          # x, y, z, w
    return [*T[:3, 3], *q]


def _pose(row: dict, cols: list[str]) -> np.ndarray:
    v = [float(row[c]) for c in cols]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(v[3:]).as_matrix()
    T[:3, 3] = v[:3]
    return T


def _fmt(x) -> str:
    return f"{x:.9g}" if isinstance(x, (float, np.floating)) else str(x)


def write(results: Results, out_dir: str | Path) -> None:
    """Write the four CSV files into out_dir."""
    out = Path(out_dir)
    with open(out / TRAJECTORIES, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "rover", "stamp", "frame", "index", "in_shared_map", *POSE_COLS, *GT_COLS])
        for t in results.tracks:
            for k in range(len(t.frames)):
                w.writerow([t.method, t.rover, _fmt(float(t.stamps[k])), int(t.frames[k]), int(t.index[k]),
                            int(t.in_shared_map), *map(_fmt, _pose_row(t.est[k])), *map(_fmt, _pose_row(t.gt[k]))])
    with open(out / COVARIANCES, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "rover", "frame", *POSE_COLS, *COV_COLS])
        for (method, rover), (frames, cov, est) in results.covariances.items():
            for fr, c, X in zip(frames, cov, est):
                w.writerow([method, rover, int(fr), *map(_fmt, _pose_row(X)), *map(_fmt, c[_UPPER])])
    with open(out / EVENTS, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stamp", "frame", "type", "rover_a", "rover_b"])
        for e in sorted(results.events, key=lambda e: e["frame"]):
            w.writerow([_fmt(float(e["stamp"])), int(e["frame"]), e["type"], int(e["rover_a"]), int(e["rover_b"])])
    with open(out / ALIGNMENT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "rover", "mode", *T_COLS])
        for (method, rover, mode), T in results.alignments.items():
            w.writerow([method, rover, mode, *map(_fmt, T.ravel())])


def read(session_dir: str | Path) -> Results:
    """Read the CSV files of a session (covariances / events / alignment optional)."""
    d = Path(session_dir)
    results = Results()
    with open(d / TRAJECTORIES, newline="") as f:
        rows = list(csv.DictReader(f))
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["method"], int(r["rover"])), []).append(r)
    for (method, rover), rs in groups.items():
        results.tracks.append(Track(
            method, rover,
            np.array([int(r["frame"]) for r in rs]), np.array([int(r["index"]) for r in rs]),
            np.array([float(r["stamp"]) for r in rs]),
            np.array([_pose(r, POSE_COLS) for r in rs]), np.array([_pose(r, GT_COLS) for r in rs]),
            bool(int(rs[0]["in_shared_map"]))))
    if (d / COVARIANCES).is_file():
        cov_groups: dict[tuple[str, int], list[dict]] = {}
        with open(d / COVARIANCES, newline="") as f:
            for r in csv.DictReader(f):
                cov_groups.setdefault((r["method"], int(r["rover"])), []).append(r)
        for key, rs in cov_groups.items():
            covs = np.zeros((len(rs), 6, 6))
            for k, r in enumerate(rs):
                covs[k][_UPPER] = [float(r[c]) for c in COV_COLS]
                covs[k] = covs[k] + np.triu(covs[k], 1).T
            results.covariances[key] = (np.array([int(r["frame"]) for r in rs]), covs,
                                        np.array([_pose(r, POSE_COLS) for r in rs]))
    if (d / EVENTS).is_file():
        with open(d / EVENTS, newline="") as f:
            results.events = [dict(stamp=float(r["stamp"]), frame=int(r["frame"]), type=r["type"],
                                   rover_a=int(r["rover_a"]), rover_b=int(r["rover_b"])) for r in csv.DictReader(f)]
    if (d / ALIGNMENT).is_file():
        with open(d / ALIGNMENT, newline="") as f:
            for r in csv.DictReader(f):
                results.alignments[(r["method"], int(r["rover"]), r["mode"])] = \
                    np.array([float(r[c]) for c in T_COLS]).reshape(4, 4)
    return results


def has_results(session_dir: str | Path) -> bool:
    return (Path(session_dir) / TRAJECTORIES).is_file()
