"""Tests for gbp/lie.py: SE(3) helpers exp, log, inv, and (C1.2) hat, adjoint.

hat / adjoint are reached through the module (``L.hat``), so the older tests run while they are still missing.
Run C1.2 only:  cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_lie.py -q -k "hat or adjoint"
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/

from gbp import lie as L  # noqa: E402
from gbp.lie import exp, inv, log  # noqa: E402

RNG = np.random.default_rng(0)


def random_delta(max_angle: float = np.pi - 1e-3, max_trans: float = 10.0) -> np.ndarray:
    """Random tangent vector (ω, v) with rotation angle |ω| < max_angle."""
    axis = RNG.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = RNG.uniform(0.0, max_angle)
    return np.concatenate([axis * angle, RNG.uniform(-max_trans, max_trans, 3)])


def random_pose() -> np.ndarray:
    return exp(random_delta())


def test_exp_zero_is_identity():
    np.testing.assert_allclose(exp(np.zeros(6)), np.eye(4), atol=1e-12)


def test_exp_returns_valid_pose():
    for _ in range(100):
        T = exp(random_delta())
        R = T[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)    # orthonormal
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)       # no reflection
        np.testing.assert_allclose(T[3], [0, 0, 0, 1], atol=0)         # bottom row


@pytest.mark.parametrize("max_angle", [1e-6, 0.1, 1.0, np.pi - 1e-3])
def test_log_exp_roundtrip(max_angle):
    for _ in range(100):
        d = random_delta(max_angle=max_angle)
        np.testing.assert_allclose(log(exp(d)), d, atol=1e-9)


def test_exp_log_roundtrip():
    for _ in range(100):
        T = random_pose()
        np.testing.assert_allclose(exp(log(T)), T, atol=1e-9)


def test_tangent_order_is_rotation_first():
    """Guards the (ω, v) convention: a pure translation must land in the last three entries."""
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 3.0]
    np.testing.assert_allclose(log(T), [0, 0, 0, 1, 2, 3], atol=1e-12)


def test_inv_gives_identity_both_sides():
    for _ in range(100):
        T = random_pose()
        np.testing.assert_allclose(inv(T) @ T, np.eye(4), atol=1e-9)
        np.testing.assert_allclose(T @ inv(T), np.eye(4), atol=1e-9)


def test_inv_matches_numpy():
    for _ in range(100):
        T = random_pose()
        np.testing.assert_allclose(inv(T), np.linalg.inv(T), atol=1e-9)


def test_log_of_difference_is_zero_for_equal_poses():
    """The pattern used by PriorFactor: log(inv(A) @ B) measures how far B is from A."""
    A = random_pose()
    np.testing.assert_allclose(log(inv(A) @ A), np.zeros(6), atol=1e-9)


# ---------------------------------------------------------------- C1.2: hat, adjoint

def test_hat_is_cross_product():
    """hat(a) @ b == a × b. A sign error here silently breaks every adjoint built from it."""
    for _ in range(20):
        a, b = RNG.normal(size=3), RNG.normal(size=3)
        np.testing.assert_allclose(L.hat(a) @ b, np.cross(a, b), atol=1e-12)


def test_adjoint_moves_perturbation_across_pose():
    """T exp(ξ) T⁻¹ ≈ exp(Ad_T ξ) to first order, with our exp and [rot, trans] order.

    This is the identity the odometry covariance is built on; it also pins the block layout
    [[R, 0], [hat(t) R, R]].
    """
    for _ in range(20):
        T = random_pose()
        xi = RNG.normal(size=6) * 1e-6
        Ad = L.adjoint(T)
        assert Ad.shape == (6, 6)
        # |ξ| ~ 1e-6, so second-order terms are ~1e-11 (|t| ≤ 10 m in random_pose)
        np.testing.assert_allclose(log(T @ exp(xi) @ inv(T)), Ad @ xi, rtol=1e-4, atol=1e-10)

