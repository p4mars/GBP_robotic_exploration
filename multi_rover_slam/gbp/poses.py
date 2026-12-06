""" GBP over one pose variable per keyframe (Phase C1).

Step 1: the keyframe grid. Keyframes are exactly the frames read_observations keeps
(frame % keyframe_step == 0), so every sighting links two existing pose variables.

Step 3: sightings on poses. A sighting at frame f links x_{i,k} and x_{j,k} (k = keyframe of f).
With c_i = c_j = I, ObservationFactor's prediction inv(F_i @ c_i) @ F_j @ c_j @ o_j becomes
inv(x_i) @ x_j @ o_j, the sighting between two camera poses. All sightings between the same two
variables (i saw j and j saw i in the same frame) are grouped into one factor node, ordered so the
lower rover's variable comes first; sightings made by the higher rover are flagged as swapped.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .data import Observation, keyframe_step  # noqa: F401  (keyframe_step re-exported: grid and observation filter share it)
from .factors import ObservationFactor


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


# ====================================================================== Step 3: sightings on poses

SWAP = np.r_[6:12, 0:6]     # (δ_first, δ_second) -> (δ_second, δ_first) in a 12-vector

VarKey = tuple[int, int]    # (rover, k): one pose variable


@dataclass
class PoseSighting:
    """One sighting, attached to pose variables instead of rover frames."""
    frame: int                  # frame index in the run (a keyframe)
    k: int                      # keyframe index of that frame, the same for observer and target
    factor: ObservationFactor   # c_i = c_j = I, so it is evaluated on (x_{i,k}, x_{j,k})

    @property
    def observer_key(self) -> VarKey:
        return (self.factor.i, self.k)

    @property
    def target_key(self) -> VarKey:
        return (self.factor.j, self.k)


def swap_blocks(
    eta: np.ndarray,            # (12,) over (δ_first, δ_second)
    Lam: np.ndarray             # (12,12)
    ) -> tuple[np.ndarray, np.ndarray]:     # same Gaussian over (δ_second, δ_first)
    """
    Reorder a 12-D information-form Gaussian so its two 6-blocks change places.
    It is the same density, only the order of the unknowns changes: swapping twice gives it back.
    """
    return eta[SWAP], Lam[np.ix_(SWAP, SWAP)]


def build_pose_sightings(
    observations: list[Observation],    # from gbp.data.read_observations (RunData.observations)
    offsets: list[np.ndarray],          # per rover (3,): target point o_j in camera j (RunData.offsets)
    intrinsics: list[np.ndarray],       # per rover (3,3): K of rover i's camera (streams[i].K)
    frames: np.ndarray                  # (K,) from keyframe_grid
    ) -> list[PoseSighting]:
    """
    One PoseSighting per observation, with identity camera offsets.
    Raises ValueError (from keyframe_index) if a sighting is not on the keyframe grid.
    """
    I = np.eye(4)
    sightings = []
    for o in observations:
        if o.observer == o.target:
            raise ValueError(f"rover {o.observer} cannot sight itself (frame {o.frame})")
        factor = ObservationFactor(
            i=o.observer,
            j=o.target,
            c_i=I.copy(),
            c_j=I.copy(),
            o_j=offsets[o.target],
            K=intrinsics[o.observer],
            z=o.z,
            sigma=o.sigma,
        )
        sightings.append(PoseSighting(frame=o.frame, k=keyframe_index(frames, o.frame), factor=factor))
    return sightings


def group_sightings(
    sightings: list[PoseSighting]
    ) -> dict[tuple[VarKey, VarKey], list[tuple[ObservationFactor, bool]]]:
    """
    One entry per unordered variable pair: (key_a, key_b) -> [(factor, swapped), ...].
    key_a is the lower rover's variable. swapped is True when the observer is the higher rover,
    i.e. the factor's own order (observer, target) is (b, a). Insertion order follows the input.
    """
    groups: dict[tuple[VarKey, VarKey], list[tuple[ObservationFactor, bool]]] = defaultdict(list)
    for s in sightings:
        obs_key, tgt_key = s.observer_key, s.target_key
        swapped = obs_key[0] > tgt_key[0]
        key = (tgt_key, obs_key) if swapped else (obs_key, tgt_key)
        groups[key].append((s.factor, swapped))
    return dict(groups)


def linearize_oriented(
    measurements: list[tuple[ObservationFactor, bool]],     # one group from group_sightings
    X_a: np.ndarray,            # (4,4) current mean of the first variable (lower rover)
    X_b: np.ndarray,            # (4,4) current mean of the second variable
    eps: float = 1e-6
    ) -> tuple[np.ndarray, np.ndarray]:     # (12,), (12,12) over (δ_a, δ_b)
    """
    Sum of the information-form Gaussians of all sightings in one group, in the node's order.
    A swapped sighting is linearized in its own order (observer = b first), then swapped back.
    """
    eta = np.zeros(12)
    Lam = np.zeros((12, 12))
    for f, swapped in measurements:
        if swapped:
            e, L = swap_blocks(*f.linearize(X_b, X_a, eps))
        else:
            e, L = f.linearize(X_a, X_b, eps)
        eta += e
        Lam += L
    return eta, 0.5 * (Lam + Lam.T)
