"""Tests for gbp.reference: the centralized least-squares solve that GBP must reproduce."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/ (shared synthetic scene)

from gbp.factors import PriorFactor  # noqa: E402
from gbp.init import initialize  # noqa: E402
from gbp.lie import exp  # noqa: E402
from gbp.reference import solve_reference  # noqa: E402
from test_gbp_init import RUN_DIR, frame_errors, synthetic_factors, synthetic_scene  # noqa: E402


def gauge_priors(n_rovers: int, mean0: np.ndarray) -> list[PriorFactor]:
    """Tight prior on rover 0 (fixes the shared frame), effectively none on the others."""
    priors = [PriorFactor(0, mean0, np.full(6, 1e-4))]
    priors += [PriorFactor(k, np.eye(4), np.full(6, 1e3)) for k in range(1, n_rovers)]
    return priors


def perturb(F, rot_sigma=0.05, trans_sigma=0.2, seed=1):
    """Move every frame except rover 0 by a random rotation [rad] and translation [m]."""
    rng = np.random.default_rng(seed)
    out = [F[0].copy()]
    for T in F[1:]:
        delta = np.concatenate([rng.normal(0, rot_sigma, 3), rng.normal(0, trans_sigma, 3)])
        out.append(T @ exp(delta))
    return out


@pytest.fixture(scope="module")
def scene():
    return synthetic_scene()


def test_returns_one_pose_per_rover(scene):
    gt, odom, F_true = scene
    F = solve_reference(synthetic_factors(gt, odom, F_true), gauge_priors(len(gt), F_true[0]), F_true)
    assert len(F) == len(F_true)
    assert all(T.shape == (4, 4) for T in F)
    for T in F:                                                   # valid rigid transforms
        np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(T[3], [0, 0, 0, 1])


def test_does_not_modify_initial_guess(scene):
    gt, odom, F_true = scene
    F0 = perturb(F_true)
    before = [T.copy() for T in F0]
    solve_reference(synthetic_factors(gt, odom, F_true), gauge_priors(len(gt), F_true[0]), F0)
    for a, b in zip(F0, before):
        np.testing.assert_array_equal(a, b)


def test_truth_is_a_fixed_point(scene):
    """Started at the true frames with exact data, the solver must stay there."""
    gt, odom, F_true = scene
    F = solve_reference(synthetic_factors(gt, odom, F_true), gauge_priors(len(gt), F_true[0]), F_true)
    for trans, rot in frame_errors(F, F_true):
        assert trans < 1e-6 and rot < 1e-4


def test_recovers_truth_from_perturbed_start(scene):
    """Exact data, start 0.2 m / ~3 deg off: must converge back to the true frames."""
    gt, odom, F_true = scene
    F = solve_reference(synthetic_factors(gt, odom, F_true), gauge_priors(len(gt), F_true[0]),
                        perturb(F_true))
    for trans, rot in frame_errors(F, F_true):
        assert trans < 1e-5 and rot < 1e-3


def test_gauge_prior_pins_rover_0(scene):
    gt, odom, F_true = scene
    F = solve_reference(synthetic_factors(gt, odom, F_true), gauge_priors(len(gt), F_true[0]),
                        perturb(F_true))
    np.testing.assert_allclose(F[0], F_true[0], atol=1e-6)


def test_noisy_data_improves_on_initialization(scene):
    """Realistic noise: the solve must be at least as good as the Umeyama init, and cm-accurate."""
    gt, odom, F_true = scene
    factors = synthetic_factors(gt, odom, F_true, sigma_px=2.0, sigma_r=0.05)
    F_init = initialize(factors, len(gt))
    F = solve_reference(factors, gauge_priors(len(gt), F_init[0]), F_init)
    err_init = frame_errors(F_init, F_true)
    err_ref = frame_errors(F, F_true)
    assert sum(t for t, _ in err_ref) <= sum(t for t, _ in err_init) + 1e-9
    for trans, rot in err_ref:
        assert trans < 0.02 and rot < 0.5


@pytest.mark.skipif(not (RUN_DIR / "observations.csv").is_file(), reason="recorded run not available")
def test_reference_on_recorded_run():
    from gbp.data import load
    from gbp.factors import build_factors

    data = load(RUN_DIR)                                      # default noise, zero drift
    factors = build_factors(data)
    F_init = initialize(factors, len(data.streams))
    keep = [k for k, T in enumerate(F_init) if T is not None]
    assert keep == list(range(len(keep))), "test assumes connected rovers are 0..m-1"
    factors = [f for f in factors if f.i in keep and f.j in keep]
    F = solve_reference(factors, gauge_priors(len(keep), np.eye(4)), [F_init[k] for k in keep])
    for j, (trans, rot) in enumerate(frame_errors(F, data.gt_frames[:len(keep)]), start=1):
        # target offset is a median over a tilting rover -> a few cm of model error remain
        assert trans < 0.1, f"rover {j}: {trans:.3f} m"
        assert rot < 3.0, f"rover {j}: {rot:.2f} deg"
