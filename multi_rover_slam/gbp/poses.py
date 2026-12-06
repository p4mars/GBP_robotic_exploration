""" GBP over one pose variable per keyframe (Phase C1).

Step 1: the keyframe grid. Keyframes are exactly the frames read_observations keeps
(frame % keyframe_step == 0), so every sighting links two existing pose variables.
"""

from __future__ import annotations

import numpy as np

from .data import keyframe_step  # noqa: F401  (re-exported: the grid and the observation filter share it)


def keyframe_grid(
    n_frames: int,                  # frames per rover in the run (same for all rovers)
    step: int,                      # from keyframe_step
    include_last: bool = False      # also make the run's last frame a keyframe
    ) -> np.ndarray:                # (K,) int frame indices 0, step, 2·step, ...
    """
    Frame indices that become pose variables. Strictly increasing, starts at 0, all < n_frames.
    With include_last, n_frames - 1 is appended if it is not on the grid already; that keyframe gets
    odometry factors only (no sighting lands on it).
    """
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    frames = np.arange(0, n_frames, step)
    if include_last and frames[-1] != n_frames - 1:
        frames = np.append(frames, n_frames - 1)
    return frames


def keyframe_index(
    frames: np.ndarray,             # (K,) from keyframe_grid
    frame: int                      # a frame index, e.g. Observation.frame
    ) -> int:                       # k with frames[k] == frame
    """
    Exact lookup frame -> keyframe index. Raises ValueError for a frame that is not a keyframe:
    in C1 that can only be a bug (step or fps mismatch), so it must not be rounded silently.
    """
    k = int(np.searchsorted(frames, frame))     # first position with frames[k] >= frame
    if k == len(frames) or frames[k] != frame:
        raise ValueError(f"frame {frame} is not a keyframe")
    return k


def last_keyframe_index(
    frames: np.ndarray,             # (K,) from keyframe_grid
    query: np.ndarray               # (M,) frame indices, usually np.arange(n_frames)
    ) -> np.ndarray:                # (M,) int, keyframe index per query frame
    """
    For each query frame f: k of the last keyframe with frames[k] <= f.
    side="right" maps a frame that is exactly a keyframe to that keyframe (not the one before).
    frames[0] == 0, so every query >= 0 gets k >= 0; frames after the last keyframe get K-1.
    Used to rebuild full trajectories: est[f] = x[k] @ inv(odom[frames[k]]) @ odom[f].
    """
    return np.searchsorted(frames, query, side="right") - 1
