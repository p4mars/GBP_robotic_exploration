"""Tests for gbp.consistency (consistency track N1) and the driver's --reference-only / --diagnose.

    cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_consistency.py -q -k <name>

The synthetic tests generate measurements from exactly the model the factors assume, so the
diagnostics must report honest values (NEES ≈ 6, z-scores ≈ N(0, 1)); a known model error (an ignored
yaw bias) must show up. The driver test needs the 9R wander run and its cslam gt_drift session.
"""

import importlib
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]                      # multi_rover_slam/
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cslam_bridge.odometry import drifted_odometry  # noqa: E402
from gbp import consistency as C  # noqa: E402
from gbp.lie import exp  # noqa: E402
from test_gbp_init import make_pose  # noqa: E402
from test_gbp_poses import SIGMA, build, shared_frame_scene  # noqa: E402

RUN = ROOT / "out" / "multi_rover_setup" / "26-11-17_13-49__9R__wander__60s"
SESSION = RUN / "slam" / "26-11-17_14-09_gt"
needs_session = pytest.mark.skipif(
    not (RUN / "observations.csv").is_file() or not (SESSION / "logs").is_dir(),
    reason=f"run {RUN.name} or its gt session {SESSION.name} not found",
)

NO_BIAS = {"trans_sigma": 0.02, "yaw_bias_deg_per_m": 0.0, "yaw_sigma_deg_per_m": 0.5}
TINY_FLOOR = (1e-6, 1e-6)           # keeps cov invertible without inflating it


def drifted_scene(drift: dict):
    """Synthetic scene with odometry drawn from drifted_odometry (the model odometry_covariance assumes)
    and sightings with Gaussian noise of exactly SIGMA. Returns the graph and the true poses."""
    gt, _, F, observations = shared_frame_scene()
    odom = [drifted_odometry(g, trans_sigma=drift["trans_sigma"], yaw_bias_deg_per_m=drift["yaw_bias_deg_per_m"],
                             yaw_sigma_deg_per_m=drift["yaw_sigma_deg_per_m"], seed=10 + i)
            for i, g in enumerate(gt)]
    F = [g[0] for g in gt]                                  # odom_i[0] = I, so F_i = x_{i,0}
    rng = np.random.default_rng(3)
    noisy = [replace(o, z=o.z + rng.normal(0.0, SIGMA)) for o in observations]
    graph = build(odom, noisy, F, drift, odom_floor=TINY_FLOOR)
    X_true = np.array([gt[v.rover][v.frame] for v in graph.variables])
    return graph, X_true, gt


# ====================================================================== helpers

def test_helpers_split_nees_block_diagonal():
    rng = np.random.default_rng(0)
    e = rng.normal(size=6)
    cov = np.diag(rng.uniform(0.5, 2.0, 6))
    full, rot, trans = C.split_nees(e, cov)
    assert np.isclose(full, rot + trans)
    assert np.isclose(rot, np.sum(e[:3] ** 2 / np.diag(cov)[:3]))


def test_helpers_true_target_offsets():
    """A camera rigidly mounted on the rover: yaw-only motion keeps the world-z target fixed in the camera,
    pitching the rover moves it (the recorder's target is not body-fixed)."""
    mount = make_pose([-np.pi / 2, 0.0, 0.0], [0.1, 0.0, 0.3])        # base -> camera
    yaws = np.array([make_pose([0.0, 0.0, a], [a, 2 * a, 0.0]) for a in np.linspace(0, 3, 20)])
    off = C.true_target_offsets(yaws @ mount, yaws)
    np.testing.assert_allclose(off, np.repeat(off[:1], len(off), axis=0), atol=1e-12)
    expected = (np.linalg.inv(mount) @ np.array([0.0, 0.0, 0.2, 1.0]))[:3]   # same point, body frame = world z
    np.testing.assert_allclose(off[0], expected, atol=1e-12)

    pitched = np.array([make_pose([0.0, p, 0.0], [0.0, 0.0, 0.0]) for p in np.radians([0.0, 10.0])])
    off = C.true_target_offsets(pitched @ mount, pitched)
    assert np.linalg.norm(off[1] - off[0]) > 0.02            # 0.2 m · sin 10° ≈ 3.5 cm


# ====================================================================== factor level

def test_odometry_honest_model_gives_nees_6():
    graph, X_true, _ = drifted_scene(NO_BIAS)
    rows = C.odometry_consistency(graph, X_true)
    assert len(rows) == len([fn for fn in graph.factors if fn.kind == "odom"])
    summary = C.summarize_consistency(rows, [], [], [])["odometry"]
    # mean of n χ²₆ samples: standard deviation sqrt(12 / n), here about 0.4
    assert 4.5 < summary["nees_mean"] < 7.5, summary


def test_odometry_ignored_bias_is_detected():
    drift = {**NO_BIAS, "yaw_bias_deg_per_m": 0.5}
    graph, X_true, _ = drifted_scene(drift)                 # bias in the data, bias_mode ignore in the model
    summary = C.summarize_consistency(C.odometry_consistency(graph, X_true), [], [], [])["odometry"]
    assert summary["nees_mean"] > 15, summary
    assert summary["nees_rot_mean"] > summary["nees_trans_mean"]


def test_sightings_honest_noise_gives_unit_z_scores():
    graph, X_true, gt = drifted_scene(NO_BIAS)
    from test_gbp_init import O_J
    true_offsets = [np.repeat(O_J[None], len(g), axis=0) for g in gt]   # the synthetic target is body-fixed
    rows = C.sighting_consistency(graph, X_true, true_offsets)
    n = sum(len(fn.measurements) for fn in graph.factors if fn.kind == "obs")
    assert len(rows) == n
    s = C.summarize_consistency([], rows, [], [])["sightings"]
    for c in C.COMPONENTS:
        assert abs(s[f"z_{c}_mean"]) < 0.2, s
        assert 0.85 < s[f"z_{c}_std"] < 1.15, s
        assert s[f"bias_{c}_rms"] < 1e-9                    # median offset == true offset here
    assert 2.6 < s["nis_mean"] < 3.4, s
    assert np.isclose(s["nis_mean"], s["nis_true_mean"])


# ====================================================================== pose level

def test_pose_consistency_skips_gauge_and_splits():
    graph, X_true, _ = drifted_scene(NO_BIAS)
    rng = np.random.default_rng(1)
    cov = np.array([np.diag(np.full(6, 0.01 ** 2)) for _ in graph.variables])
    X_est = np.array([X @ exp(rng.normal(0.0, 0.01, 6)) for X in X_true])
    rows = C.pose_consistency(graph, X_true, {"m": (X_est, cov)})
    assert len(rows) == len(graph.variables) - 1
    assert all({"nees_m", "nees_m_rot", "nees_m_trans"} <= set(r) for r in rows)
    s = C.summarize_consistency([], [], rows, ["m"])["poses"]["m"]
    assert 5.0 < s["nees_mean"] < 7.0, s
    assert 2.4 < s["nees_rot_mean"] < 3.6 and 2.4 < s["nees_trans_mean"] < 3.6, s


# ====================================================================== driver

@needs_session
def test_driver_reference_only(tmp_path):
    phase_c = importlib.import_module("gbp_phase_c")
    phase_c.main([str(RUN), "--cslam-session", str(SESSION), "--reference-only", "--no-bias",
                  "--max-s", "10", "--out-root", str(tmp_path), "--label", "test"])
    (out,) = [p for p in tmp_path.iterdir() if p.is_dir() and not p.is_symlink()]
    assert "gt_refC1" in out.name
    for name in ("summary.yaml", "session.yaml", "factor_consistency_odometry.csv",
                 "factor_consistency_sightings.csv", "pose_consistency.csv"):
        assert (out / name).is_file(), name
    summary = yaml.safe_load((out / "summary.yaml").read_text())
    block = summary["consistency"]
    assert {"odometry", "sightings", "poses"} <= set(block)
    assert "ref" in block["poses"] and "gbp" not in block["poses"]
    assert "z_u_true_mean" in block["sightings"]


# ====================================================================== bias (N4)

def test_bias_odometry_consistency_at_true_bias():
    """Biased odometry factors scored at the true bias leave only the random part: NEES back to honest,
    while scoring them at bias 0 shows the bias."""
    from test_gbp_poses import biased_scene
    gt, graph, truth = biased_scene()
    X_true = np.array([gt[v.rover][v.frame] for v in graph.variables])
    at_truth = C.summarize_consistency(C.odometry_consistency(graph, X_true, list(truth)), [], [], [])
    at_zero = C.summarize_consistency(C.odometry_consistency(graph, X_true), [], [], [])
    assert at_truth["odometry"]["nees_mean"] < 0.2 * at_zero["odometry"]["nees_mean"], (at_truth, at_zero)


@needs_session
def test_bias_driver_reference_only(tmp_path):
    """--reference-only --bias-mode variable writes the per-rover bias block."""
    phase_c = importlib.import_module("gbp_phase_c")
    phase_c.main([str(RUN), "--cslam-session", str(SESSION), "--reference-only", "--bias-mode", "variable",
                  "--max-s", "10", "--out-root", str(tmp_path), "--label", "bias"])
    (out,) = [p for p in tmp_path.iterdir() if p.is_dir() and not p.is_symlink()]
    summary = yaml.safe_load((out / "summary.yaml").read_text())
    assert len(summary["bias"]) == 9
    row = summary["bias"][0]
    assert row["ref_sigma_deg_per_m"] > 0 and "gbp_mean_deg_per_m" not in row


# ====================================================================== N5: covariance ratio

def test_covariance_ratio():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(6, 6))
    S = A @ A.T + np.eye(6)
    rows = C.covariance_ratio(np.array([S, 2 * S]), np.array([S, S]))
    assert np.allclose([rows[0]["ratio_min"], rows[0]["ratio_max"]], 1.0)
    assert np.allclose([rows[1]["ratio_mean"], rows[1]["ratio_min"]], 2.0)
    # anisotropic: S_est = L diag(d) Lᵀ with S_ref = L Lᵀ → eigenvalues d
    L = np.linalg.cholesky(S)
    d = np.array([0.5, 1, 1, 2, 3, 4])
    (row,) = C.covariance_ratio(np.array([L @ np.diag(d) @ L.T]), np.array([S]))
    assert np.isclose(row["ratio_min"], 0.5) and np.isclose(row["ratio_max"], 4.0)
    assert np.isclose(row["ratio_mean"], d.mean())
    assert len(C.covariance_ratio(np.array([S, S]), np.array([S, S]), skip={0})) == 1
    s = C.summarize_covariance_ratio(rows)
    assert s["frac_min_ge_1"] == 1.0
