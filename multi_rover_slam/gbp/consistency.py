"""Consistency diagnostics for the C1 pose graph (consistency track N1).

Answers "which part of the model claims more certainty than it has", without any solver:

- factor level: every factor's residual evaluated at the TRUE poses is exactly its measurement error,
  so for an honest noise model
    odometry:  r^T cov^-1 r ~ χ²₆ (mean 6), split into rotation (mean 3) and translation (mean 3);
    sightings: (z - predict(true poses)) / sigma ~ N(0, 1) per component (u, v, range), NIS ~ χ²₃.
  Sightings are also scored with the true per-frame target offset instead of the median o_j the factor
  uses, which isolates the error of the median offset (the recorder's target sits 0.2 m above the rover
  root along WORLD z, so in the camera frame it moves with pitch and roll; gbp.data.load(marker="body")
  removes that error).
- pose level: NEES of an estimate split into rotation (mean 3) and translation (mean 3) parts.

Conventions as everywhere in gbp/: 6-vectors are [rot, trans], poses are perturbed on the right.
"""

from __future__ import annotations

import numpy as np

from .data import TARGET_OFFSET_M, target_points_in_camera
from .evaluation import tangent_error
from .factors import predict
from .lie import inv
from .poses import PoseGraph

CHI2_95 = {3: 7.81473, 6: 12.5916}      # 95 % quantiles of χ² with 3 and 6 degrees of freedom
COMPONENTS = ("u", "v", "r")             # sighting components: pixel u, pixel v, range


# ====================================================================== helpers

def split_nees(
    e: np.ndarray,              # (6,) tangent error, [rot, trans]
    cov: np.ndarray             # (6,6) claimed covariance, same order
    ) -> tuple[float, float, float]:    # (full NEES, rotation part, translation part)
    """
    NEES of the whole error and of its rotation and translation parts on their own, each against the
    marginal covariance of that part (cov[:3,:3], cov[3:,3:]). Consistent: means 6, 3 and 3.
    The parts do not add up to the full NEES unless cov is block diagonal.
    """
    full = float(e @ np.linalg.solve(cov, e))
    rot = float(e[:3] @ np.linalg.solve(cov[:3, :3], e[:3]))
    trans = float(e[3:] @ np.linalg.solve(cov[3:, 3:], e[3:]))
    return full, rot, trans


def true_target_offsets(
    cam_poses: np.ndarray,      # (N,4,4) one rover's camera poses in the world
    base_poses: np.ndarray,     # (N,4,4) the same rover's root poses in the world (trajectories.csv)
    height: float = TARGET_OFFSET_M,
    marker: str = "world"
    ) -> np.ndarray:            # (N,3) target point in the camera frame, per frame
    """
    The true sighting target in the rover's camera frame at every frame, for the marker the sightings
    were made with (gbp.data.target_points). gbp.data.target_offset returns the median of these points.
    """
    return target_points_in_camera(cam_poses, base_poses, marker, height)


def _mean_inside(values: list[float], dof: int) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    return float(np.mean(x)), float(np.mean(x < CHI2_95[dof]))


# ====================================================================== factor level

def odometry_consistency(
    graph: PoseGraph,
    X_true: np.ndarray,                     # (V,4,4) true pose of every variable (evaluation.pose_ground_truth)
    true_bias: list[float] | None = None    # per rover true yaw bias [rad/m], for biased odometry factors
    ) -> list[dict]:                        # one row per odometry factor
    """
    Every odometry factor's residual at the true poses against its covariance.
    The residual r = log(inv(z) @ inv(x_a) @ x_b) at the truth is minus the odometry error over the
    segment, and NEES is blind to the sign. Biased odometry factors (N4) are evaluated at the true bias
    (0 if true_bias is None), so only their random part remains.
    """
    rows = []
    for fn in graph.factors:
        if fn.kind != "odom":
            continue
        f, _ = fn.measurements[0]
        if fn.c is None:
            r = f.residual(X_true[fn.a], X_true[fn.b])
        else:
            beta = 0.0 if true_bias is None else float(true_bias[fn.c])
            r = f.residual(X_true[fn.a], X_true[fn.b], beta)
        full, rot, trans = split_nees(r, f.cov)
        va, vb = graph.variables[fn.a], graph.variables[fn.b]
        rows.append(dict(
            rover=va.rover, k=va.k, frame_a=va.frame, frame_b=vb.frame,
            err_rot_deg=float(np.degrees(np.linalg.norm(r[:3]))),
            err_trans_m=float(np.linalg.norm(r[3:])),
            sigma_rot_deg=float(np.degrees(np.sqrt(np.trace(f.cov[:3, :3])))),     # RMS-type claimed size
            sigma_trans_m=float(np.sqrt(np.trace(f.cov[3:, 3:]))),
            nees=full, nees_rot=rot, nees_trans=trans,
        ))
    return rows


def sighting_consistency(
    graph: PoseGraph,
    X_true: np.ndarray,                             # (V,4,4) true pose of every variable
    true_offsets: list[np.ndarray] | None = None    # per rover (N,3), from true_target_offsets
    ) -> list[dict]:                                # one row per sighting
    """
    Every sighting's error at the true poses in units of its stated sigma (z_u, z_v, z_r) and its NIS
    (sum of squares, χ²₃ if honest). With true_offsets, the same against the true per-frame target point
    (suffix _true) and the bias the median offset alone causes (bias_*: prediction with the median offset
    minus prediction with the true one, in sigmas).
    """
    rows = []
    for fn in graph.factors:
        if fn.kind != "obs":
            continue
        for f, swapped in fn.measurements:
            obs_var, tgt_var = (fn.b, fn.a) if swapped else (fn.a, fn.b)
            frame = graph.variables[obs_var].frame
            Xi, Xj = X_true[obs_var], X_true[tgt_var]
            pred = predict(Xi, Xj, f.c_i, f.c_j, f.o_j, f.K)
            zs = (f.z - pred) / f.sigma
            row = dict(observer=f.i, target=f.j, frame=frame, range_m=float(f.z[2]),
                       **{f"z_{c}": float(x) for c, x in zip(COMPONENTS, zs)}, nis=float(zs @ zs))
            if true_offsets is not None:
                pred_t = predict(Xi, Xj, f.c_i, f.c_j, true_offsets[f.j][frame], f.K)
                zt = (f.z - pred_t) / f.sigma
                bias = (pred - pred_t) / f.sigma
                row.update({f"z_{c}_true": float(x) for c, x in zip(COMPONENTS, zt)})
                row["nis_true"] = float(zt @ zt)
                row.update({f"bias_{c}": float(x) for c, x in zip(COMPONENTS, bias)})
            rows.append(row)
    return rows


# ====================================================================== pose level

def pose_consistency(
    graph: PoseGraph,
    X_true: np.ndarray,                     # (V,4,4)
    estimates: dict[str, tuple[np.ndarray, np.ndarray]]    # method -> ((V,4,4) means, (V,6,6) covariances)
    ) -> list[dict]:                        # one row per variable except the gauge x_{0,0}
    """
    NEES of every pose estimate, whole and split into rotation and translation, per method
    (columns nees_<m>, nees_<m>_rot, nees_<m>_trans). The gauge is fixed by its prior and skipped.
    """
    gauge = graph.index[0, 0]
    rows = []
    for v_id, v in enumerate(graph.variables):
        if v_id == gauge:
            continue
        row = dict(rover=v.rover, k=v.k, frame=v.frame)
        for name, (X, cov) in estimates.items():
            _, _, e = tangent_error(X_true[v_id], X[v_id])
            full, rot, trans = split_nees(e, cov[v_id])
            row.update({f"nees_{name}": full, f"nees_{name}_rot": rot, f"nees_{name}_trans": trans})
        rows.append(row)
    return rows


# ====================================================================== summary

def summarize_consistency(
    odom_rows: list[dict],
    sight_rows: list[dict],
    pose_rows: list[dict],
    methods: list[str]
    ) -> dict:                  # the consistency block of summary.yaml, plain floats
    """
    Means against their honest values: odometry NEES 6 (rot 3, trans 3); sightings z mean 0 and std 1
    per component, NIS 3; pose NEES 6 (rot 3, trans 3). inside95: fraction below the χ² 95 % quantile
    (0.95 if honest).
    """
    out: dict = {"honest": {"nees": 6.0, "nees_part": 3.0, "nis": 3.0, "z_std": 1.0, "inside95": 0.95}}

    if odom_rows:
        mean, inside = _mean_inside([r["nees"] for r in odom_rows], 6)
        out["odometry"] = {
            "n": len(odom_rows), "nees_mean": mean, "nees_inside95": inside,
            "nees_rot_mean": float(np.mean([r["nees_rot"] for r in odom_rows])),
            "nees_trans_mean": float(np.mean([r["nees_trans"] for r in odom_rows])),
            "err_rot_deg_rms": float(np.sqrt(np.mean([r["err_rot_deg"] ** 2 for r in odom_rows]))),
            "sigma_rot_deg_rms": float(np.sqrt(np.mean([r["sigma_rot_deg"] ** 2 for r in odom_rows]))),
        }

    if sight_rows:
        block = {"n": len(sight_rows)}
        for suffix in ("", "_true"):
            if f"z_u{suffix}" not in sight_rows[0]:
                continue
            for c in COMPONENTS:
                z = np.array([r[f"z_{c}{suffix}"] for r in sight_rows])
                block[f"z_{c}{suffix}_mean"] = float(z.mean())
                block[f"z_{c}{suffix}_std"] = float(z.std())
            mean, inside = _mean_inside([r[f"nis{suffix}"] for r in sight_rows], 3)
            block[f"nis{suffix}_mean"], block[f"nis{suffix}_inside95"] = mean, inside
        if "bias_u" in sight_rows[0]:
            for c in COMPONENTS:
                block[f"bias_{c}_rms"] = float(np.sqrt(np.mean([r[f"bias_{c}"] ** 2 for r in sight_rows])))
        out["sightings"] = block

    if pose_rows:
        poses = {"n": len(pose_rows)}
        for m in methods:
            mean, inside = _mean_inside([r[f"nees_{m}"] for r in pose_rows], 6)
            poses[m] = {"nees_mean": mean, "nees_inside95": inside,
                        "nees_rot_mean": float(np.mean([r[f"nees_{m}_rot"] for r in pose_rows])),
                        "nees_trans_mean": float(np.mean([r[f"nees_{m}_trans"] for r in pose_rows]))}
        out["poses"] = poses
    return out


# ====================================================================== N5: covariance against the reference

def covariance_ratio(
    cov_est: np.ndarray,        # (N,6,6) covariances to check (GBP)
    cov_ref: np.ndarray,        # (N,6,6) the exact marginals (Gauss-Newton reference)
    skip: set[int] | None = None,   # indices to leave out (the gauge pose)
    ) -> list[dict]:            # one row per pose: index, ratio_mean, ratio_min, ratio_max
    """
    Per pose, the eigenvalues of Σ_ref⁻¹ Σ_est (computed as L⁻¹ Σ_est L⁻ᵀ with Σ_ref = L Lᵀ): how much
    larger the estimate's variance is than the exact one, per direction. ratio_mean = trace / 6,
    ratio_min ≥ 1 means "not overconfident in any direction" relative to the best achievable covariance.
    Unlike NEES this needs no ground truth and has no sampling noise.
    """
    skip = skip or set()
    rows = []
    for i, (Se, Sr) in enumerate(zip(cov_est, cov_ref)):
        if i in skip:
            continue
        L = np.linalg.cholesky(0.5 * (Sr + Sr.T))
        Li = np.linalg.inv(L)
        M = Li @ Se @ Li.T
        ev = np.linalg.eigvalsh(0.5 * (M + M.T))
        rows.append({"index": i, "ratio_mean": float(ev.mean()), "ratio_min": float(ev.min()),
                     "ratio_max": float(ev.max())})
    return rows


def summarize_covariance_ratio(rows: list[dict]) -> dict:
    """Mean and median of the ratios, and the fraction of poses with ratio_min ≥ 1 (not overconfident)."""
    out = {"n": len(rows)}
    for k in ("ratio_mean", "ratio_min", "ratio_max"):
        v = np.array([r[k] for r in rows])
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_median"] = float(np.median(v))
    out["frac_min_ge_1"] = float(np.mean([r["ratio_min"] >= 1.0 - 1e-9 for r in rows]))   # round-off
    return out
