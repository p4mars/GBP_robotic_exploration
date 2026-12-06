from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cslam_bridge.odometry import drifted_odometry
from cslam_bridge.run_data import CameraStream, load_run
from multi_rover_setup.cameras import quat_xyzw_to_matrix


TARGET_OFFSET_M = 0.2   # same as _VISIBILITY_TARGET_OFFSET_M in multi_rover_setup/setup.py


@dataclass
class Observation:
    observer: int       # rover index i
    target: int         # rover index j
    frame: int          # index into streams[i].poses / odom[i]
    z: np.ndarray       # (3,) noisy u, v range
    sigma: np.ndarray   # (3, ) std devs used for this observation

@dataclass
class RunData:
    streams: list[CameraStream]     # GT camera poses (N,4,4), K, stamps
    odom: list[np.ndarray]          # per rover (N,4,4), camera pose in its odom frame
    offsets: list[np.ndarray]       # per rover (3,), o_j in camera frame
    observations: list[Observation]
    gt_frames: list[np.ndarray]     # per rover (4,4) = streams[i].poses[0]


def read_base_poses(
    run_dir: str | Path,
    n_rovers: int
    ) -> list[np.ndarray]:
    """ read trajecotries.csv """

    run_dir = Path(run_dir).resolve()
    trajectories_file = run_dir / "trajectories.csv"
    if not trajectories_file.is_file():
        raise FileNotFoundError(f"no trajectories.csv in {run_dir}")

    with open(trajectories_file, newline="") as f:
        rows = list(csv.DictReader(f))
    
    n_frames = len(rows) // n_rovers
    poses = [np.full((n_frames, 4, 4), np.nan) for rover in range(n_rovers)] # one np.ndarray per rover

    for row in rows:
        quats = quat_xyzw_to_matrix(
            np.array([row['qx'], row['qy'], row['qz'], row['qw']])
        )
        trans = np.array([row['x'], row['y'], row['z']])
        
        # (4, 4) Transformation matrix
        T = np.eye(4)
        T[:3, :3] = quats
        T[:3, 3] = trans

        rover_id = int(row['rover'].split("_")[-1])
        poses[rover_id][int(row['frame'])] = T
        
    return poses

def target_offset(
    cam_poses: np.ndarray,
    base_poses: np.ndarray
    ) -> np.ndarray:
    """ compute median target offset """

    pts_w = base_poses[:, :3, 3] + np.array([0.0, 0.0, TARGET_OFFSET_M])
    pts_cam = np.einsum("nij,nj->ni", np.linalg.inv(cam_poses)[:, :3, :3], pts_w - cam_poses[:, :3, 3])
    
    return np.median(pts_cam, axis=0)

def keyframe_step(
    every_s: float,
    fps: float
    ) -> int:
    """
    Frames between two kept observation frames (= between two keyframes).
    The single definition shared by read_observations and gbp.poses.keyframe_grid.
    Note: Python rounds halves to even, so round(1.0 * 12.5) == 12.
    """
    step = round(every_s * fps)
    if step < 1:
        raise ValueError(f"every_s={every_s} at fps={fps} is less than one frame (step {step})")
    return step

def read_observations(
    run_dir: str,
    *,
    sigma_px: float=2.0, # artificial noise on pixel position
    range_rel: float=0.02,
    range_abs: float=0.05,
    every_s: float=1.0,
    fps: float=12.5,
    seed: int=0
    ) -> list[Observation]:
    """ read observations.csv """

    run_dir = Path(run_dir).resolve()
    observations_file = run_dir / "observations.csv"
    if not observations_file.is_file():
        raise FileNotFoundError(f"no observations.csv in {run_dir}")

    with open(observations_file, newline="") as f:
        rows = list(csv.DictReader(f))

    rng = np.random.default_rng(seed)
    step = keyframe_step(every_s, fps)
    observations = []
    for row in rows:
        if (
            row['visible'] == '0' # visible only
            or
            int(row['frame']) % step != 0 # only every keyframe
        ): continue
        
        i = int(row["observer"].split("__")[0].rsplit("_", 1)[1])
        j = int(row["target"].split("_")[-1])

        # uncertainty
        r = float(row['range_m'])
        sigma = np.array([sigma_px, sigma_px, range_rel * r + range_abs])
        z = np.array([float(row['u']), float(row['v']), r]) + rng.normal(0.0, sigma)

        obs = Observation(
            observer = i,
            target = j,
            frame = int(row['frame']),
            z = z,
            sigma = sigma
        )

        observations.append(obs)
    return observations

def load(
    run_dir: str | Path,
    *,
    trans_sigma: float = 0.0,
    yaw_bias_deg_per_m: float = 0.0,
    yaw_sigma_deg_per_m: float = 0.0,
    **obs_kwargs,
    ) -> RunData:
    """Everything approach A needs from one recorded run.

    obs_kwargs go to read_observations (sigma_px, range_rel, range_abs, every_s, fps, seed).
    """
    run_dir = Path(run_dir).resolve()

    streams = load_run(run_dir)                       # one CameraStream per rover, rover order
    n_rovers = len(streams)

    odom = [
        drifted_odometry(
            s.poses,
            trans_sigma=trans_sigma,
            yaw_bias_deg_per_m=yaw_bias_deg_per_m,
            yaw_sigma_deg_per_m=yaw_sigma_deg_per_m,
            seed=s.robot_id,
        )
        for s in streams
    ]

    base_poses = read_base_poses(run_dir, n_rovers)
    for k, (s, b) in enumerate(zip(streams, base_poses)):
        if len(s.poses) != len(b):
            raise ValueError(f"rover {k}: {len(s.poses)} camera frames but {len(b)} trajectory rows")
    offsets = [target_offset(s.poses, b) for s, b in zip(streams, base_poses)]

    observations = read_observations(run_dir, **obs_kwargs)
    gt_frames = [s.poses[0] for s in streams]          # true F_i, because odom[0] = I

    return RunData(
        streams=streams,
        odom=odom,
        offsets=offsets,
        observations=observations,
        gt_frames=gt_frames,
    )