"""Evaluation of pose-graph GBP results against ground truth (Phase C1; reused by C1b, C1c and C2).

Conventions as everywhere in gbp/: 6-vectors are [rot, trans], poses are perturbed on the right
(X @ exp(δ)), and every pose variable lives in the shared frame (rover 0's odometry frame).

- tangent_error, nees: error of one pose and its normalized form (E[NEES] = 6 if consistent)
- pose_ground_truth, pose_metrics, summarize_poses: poses.csv rows and the poses block of summary.yaml
- reconstruct_trajectory, rover_trajectories: every frame's pose from the keyframe poses plus odometry
"""

from __future__ import annotations

import numpy as np

from .lie import inv, log
from .poses import PoseGraph, last_keyframe_index

CHI2_6_95 = 12.5916     # 95 % quantile of χ² with 6 degrees of freedom

ERROR_KEYS = ("rot_init_deg", "trans_init_m", "rot_gbp_deg", "trans_gbp_m",
              "rot_ref_deg", "trans_ref_m", "rot_gap_deg", "trans_gap_m")


# ====================================================================== 7.1: one pose

def tangent_error(
    X_true: np.ndarray,         # (4,4) true pose
    X_est: np.ndarray           # (4,4) estimated pose
    ) -> tuple[float, float, np.ndarray]:   # (rotation error [deg], translation error [m], (6,) tangent error)
    """
    Error of one pose estimate, e = log(inv(X_true) @ X_est), so X_est = X_true @ exp(e).
    Returns the rotation angle in degrees (norm of e[:3]), the translation norm in metres (norm of e[3:])
    and e itself, which is what NEES needs.
    """
    e = log(inv(X_true) @ X_est)
    return float(np.degrees(np.linalg.norm(e[:3]))), float(np.linalg.norm(e[3:])), e


def nees(
    e: np.ndarray,              # (6,) tangent error
    cov: np.ndarray             # (6,6) covariance claimed for that estimate, same tangent and order
    ) -> float:
    """
    Normalized estimation error squared e^T cov^-1 e. For a consistent estimate it is χ²₆ distributed:
    mean 6, below CHI2_6_95 in 95 % of the cases. Larger means the estimate claims more certainty than
    it has.
    """
    return float(e @ np.linalg.solve(cov, e))


# ====================================================================== 7.2: all poses

def pose_ground_truth(
    graph: PoseGraph,
    gt_poses: list[np.ndarray],         # per rover (N,4,4): true camera poses in the world frame
    world_from_shared: np.ndarray       # (4,4): the shared frame in the world (rover 0's first camera pose)
    ) -> np.ndarray:                    # (V,4,4): true pose of every variable, in variable order
    """
    True value of every pose variable: x_true = inv(world_from_shared) @ gt_poses[rover][frame].
    The shared frame is rover 0's odometry frame, which starts at rover 0's first camera pose, so
    the variable x_{0,0} is the identity in it.
    """
    to_shared = inv(world_from_shared)
    return np.array([to_shared @ gt_poses[v.rover][v.frame] for v in graph.variables])


def pose_metrics(
    graph: PoseGraph,
    X_true: np.ndarray,         # (V,4,4) from pose_ground_truth
    X_init: np.ndarray,         # (V,4,4) means before GBP (Phase A frames @ odometry)
    X_gbp: np.ndarray,          # (V,4,4) GBP result (run_gbp return value)
    cov_gbp: np.ndarray,        # (V,6,6) GBP belief covariances
    X_ref: np.ndarray,          # (V,4,4) reference means
    cov_ref: np.ndarray         # (V,6,6) reference marginal covariances
    ) -> list[dict]:            # one row per variable, in variable order
    """
    One row of poses.csv per pose variable: errors of the initialization, of GBP and of the reference
    against the truth, the GBP–reference gap, NEES of GBP and of the reference, and the overconfidence
    trace(cov_ref) / trace(cov_gbp) (> 1: GBP claims more certainty than the exact marginal).
    The gauge variable x_{0,0} is fixed by its prior, so its NEES and overconfidence are NaN.
    """
    gauge = graph.index[0, 0]
    rows = []
    for v_id, v in enumerate(graph.variables):
        r_init, t_init, _ = tangent_error(X_true[v_id], X_init[v_id])
        r_gbp, t_gbp, e_gbp = tangent_error(X_true[v_id], X_gbp[v_id])
        r_ref, t_ref, e_ref = tangent_error(X_true[v_id], X_ref[v_id])
        r_gap, t_gap, _ = tangent_error(X_ref[v_id], X_gbp[v_id])        # the reference is the "truth" here
        if v_id == gauge:
            nees_gbp = nees_ref = overconfidence = float("nan")
        else:
            nees_gbp = nees(e_gbp, cov_gbp[v_id])
            nees_ref = nees(e_ref, cov_ref[v_id])
            overconfidence = float(np.trace(cov_ref[v_id]) / np.trace(cov_gbp[v_id]))
        rows.append(dict(
            rover=v.rover, k=v.k, frame=v.frame,
            rot_init_deg=r_init, trans_init_m=t_init,
            rot_gbp_deg=r_gbp, trans_gbp_m=t_gbp,
            rot_ref_deg=r_ref, trans_ref_m=t_ref,
            rot_gap_deg=r_gap, trans_gap_m=t_gap,
            nees_gbp=nees_gbp, nees_ref=nees_ref, overconfidence=overconfidence,
        ))
    return rows


def summarize_poses(
    rows: list[dict]            # from pose_metrics
    ) -> dict:                  # plain floats / ints, ready for yaml
    """
    The poses block of summary.yaml: the mean of every error column over all poses except the gauge,
    the worst GBP–reference gap, mean NEES of GBP and reference, the fraction of poses with NEES below
    CHI2_6_95 (0.95 if consistent), the median overconfidence and the number of evaluated poses
    (gauge excluded).
    """
    others = [r for r in rows if not np.isnan(r["nees_gbp"])]
    if not others:
        raise ValueError("no pose besides the gauge to summarize")
    summary = {key: float(np.mean([r[key] for r in others])) for key in ERROR_KEYS}
    summary["trans_gap_max_m"] = float(max(r["trans_gap_m"] for r in others))
    summary["rot_gap_max_deg"] = float(max(r["rot_gap_deg"] for r in others))
    for who in ("gbp", "ref"):
        x = np.array([r[f"nees_{who}"] for r in others])
        summary[f"nees_{who}_mean"] = float(np.mean(x))
        summary[f"nees_{who}_inside95"] = float(np.mean(x < CHI2_6_95))
    summary["overconfidence_median"] = float(np.median([r["overconfidence"] for r in others]))
    summary["n_poses"] = len(others)
    return summary


# ====================================================================== 7.3: trajectories

def reconstruct_trajectory(
    x_key: np.ndarray,          # (K,4,4) estimated poses of one rover's keyframes
    odom: np.ndarray,           # (N,4,4) that rover's odometry, every frame
    keyframes: np.ndarray       # (K,) frame index of each keyframe (graph.keyframes)
    ) -> np.ndarray:            # (N,4,4) estimated pose at every frame, shared frame
    """
    Every frame's pose from the last keyframe at or before it: est[f] = x_k @ inv(odom[f_k]) @ odom[f].
    Exact at keyframes; frames after the last keyframe are extrapolated by odometry from it
    (relevant for --max-s, where the graph stops early).
    """
    k = last_keyframe_index(np.asarray(keyframes), np.arange(len(odom)))    # (N,) keyframe per frame
    f_k = np.asarray(keyframes)[k]                                          # (N,) its frame
    return np.asarray(x_key)[k] @ np.linalg.inv(odom[f_k]) @ odom


def rover_trajectories(
    graph: PoseGraph,
    means: list[np.ndarray],    # (4,4) per variable, variable order (e.g. run_gbp's return value)
    odom: list[np.ndarray]      # per rover (N,4,4)
    ) -> list[np.ndarray]:      # per rover (N,4,4)
    """reconstruct_trajectory for every rover, keyframe poses looked up via graph.index."""
    K = len(graph.keyframes)
    return [
        reconstruct_trajectory(np.array([means[graph.index[i, k]] for k in range(K)]), odom[i], graph.keyframes)
        for i in range(len(odom))
    ]
