"""Tests for gbp/factors.py: the observation factor h(F_i, F_j), the prior factor, and (C1.2) the
odometry factor with its covariance.

Run all:        cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_factors.py -q
Run one:        cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_factors.py::test_residual_zero_at_ground_truth -v
Run C1.2:       cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_factors.py -q -k odometry

The observation tests need the recorded run (marked ``needs_run``); the prior and odometry tests are synthetic.
C1.2 code is reached through the module (``Fm.OdometryFactor``), so the older tests run while it is missing.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/

from cslam_bridge.odometry import drifted_odometry  # noqa: E402
from cslam_bridge.run_data import load_run  # noqa: E402
from gbp.data import TARGET_OFFSET_M, read_base_poses, read_observations, target_offset  # noqa: E402
from gbp import factors as Fm  # noqa: E402
from gbp import lie as L  # noqa: E402
from gbp.factors import ObservationFactor, PriorFactor  # noqa: E402
from gbp.lie import exp, inv, log  # noqa: E402

RUN_FOLDER = "26-11-17_13-49__9R__wander__60s"
RUN = Path(__file__).resolve().parents[2] / "out" / "multi_rover_setup" / RUN_FOLDER
N_ROVERS = int(RUN_FOLDER.split("__")[1].rstrip("R"))
SIGMA = np.array([2.0, 2.0, 0.05])     # fixed noise model for the factors under test (px, px, m)
N_SAMPLES = 200                        # observations per test; numeric Jacobians are 24 residual calls each

needs_run = pytest.mark.skipif(not (RUN / "observations.csv").is_file(), reason=f"run {RUN_FOLDER} not found")
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- fixtures (loaded once per module)

@pytest.fixture(scope="module")
def streams():
    return load_run(RUN)


@pytest.fixture(scope="module")
def base_poses():
    return read_base_poses(RUN, N_ROVERS)


@pytest.fixture(scope="module")
def odom(streams):
    """Zero drift: odom[i][k] = inv(poses[0]) @ poses[k], i.e. camera pose in its own odom frame."""
    return [drifted_odometry(s.poses) for s in streams]


@pytest.fixture(scope="module")
def gt_frames(streams):
    """True F_i: odom frame of rover i = its camera at frame 0."""
    return [s.poses[0] for s in streams]


@pytest.fixture(scope="module")
def observations():
    """Noise-free z (all noise switched off), a random subset for speed."""
    obs = read_observations(RUN, sigma_px=0.0, range_rel=0.0, range_abs=0.0)
    picks = RNG.choice(len(obs), size=min(N_SAMPLES, len(obs)), replace=False)
    return [obs[k] for k in picks]


@pytest.fixture(scope="module")
def median_offsets(streams, base_poses):
    return [target_offset(s.poses[: len(b)], b[: len(s.poses)]) for s, b in zip(streams, base_poses)]


# ---------------------------------------------------------------- helpers

def exact_offset(streams, base_poses, j: int, frame: int) -> np.ndarray:
    """Target point in rover j's camera frame at exactly this frame (no tilt error)."""
    point_w = base_poses[j][frame, :3, 3] + np.array([0.0, 0.0, TARGET_OFFSET_M])
    return (inv(streams[j].poses[frame]) @ np.append(point_w, 1.0))[:3]


def make_factor(o, streams, odom, o_j) -> ObservationFactor:
    return ObservationFactor(
        i=o.observer, j=o.target,
        c_i=odom[o.observer][o.frame], c_j=odom[o.target][o.frame],
        o_j=o_j, K=streams[o.observer].K,
        z=o.z.copy(), sigma=SIGMA.copy(),
    )


def random_pose(max_angle: float = 0.5, max_trans: float = 2.0) -> np.ndarray:
    return exp(np.concatenate([RNG.uniform(-max_angle, max_angle, 3), RNG.uniform(-max_trans, max_trans, 3)]))


# ---------------------------------------------------------------- residual

@needs_run
def test_residual_zero_at_ground_truth(observations, streams, base_poses, odom, gt_frames):
    """At the true frames, with the exact target offset and noise-free z, the model reproduces the CSV."""
    for o in observations:
        f = make_factor(o, streams, odom, exact_offset(streams, base_poses, o.target, o.frame))
        r = f.residual(gt_frames[o.observer], gt_frames[o.target])
        assert np.abs(r[:2]).max() < 0.1, f"frame {o.frame}, {o.observer}->{o.target}: pixel residual {r[:2]}"
        assert abs(r[2]) < 1e-3, f"frame {o.frame}, {o.observer}->{o.target}: range residual {r[2]:.4f} m"


@needs_run
def test_residual_small_with_median_offset(observations, streams, odom, gt_frames, median_offsets):
    """The offset GBP will actually use (one median per rover): error must stay well below the 2 px noise."""
    errs = np.array([
        make_factor(o, streams, odom, median_offsets[o.target]).residual(gt_frames[o.observer], gt_frames[o.target])
        for o in observations
    ])
    assert np.median(np.abs(errs[:, :2])) < 1.0, f"median pixel residual {np.median(np.abs(errs[:, :2])):.2f} px"
    assert np.median(np.abs(errs[:, 2])) < 0.02, f"median range residual {np.median(np.abs(errs[:, 2])):.3f} m"


@needs_run
def test_residual_invariant_to_shared_frame(observations, streams, odom, gt_frames, median_offsets):
    """Moving the shared frame (G @ F for all rovers) changes nothing: why F_0 needs a prior (gauge)."""
    G = random_pose(max_angle=np.pi / 2, max_trans=10.0)
    for o in observations[:20]:
        f = make_factor(o, streams, odom, median_offsets[o.target])
        F_i, F_j = gt_frames[o.observer], gt_frames[o.target]
        np.testing.assert_allclose(f.residual(G @ F_i, G @ F_j), f.residual(F_i, F_j), atol=1e-6)


@needs_run
def test_residual_detects_wrong_frame(observations, streams, odom, gt_frames, median_offsets):
    """Sanity: rotating the target's frame by 10 deg must produce a clearly non-zero residual."""
    o = observations[0]
    f = make_factor(o, streams, odom, median_offsets[o.target])
    wrong = gt_frames[o.target] @ exp(np.array([0.0, np.deg2rad(10.0), 0.0, 0.0, 0.0, 0.0]))
    assert np.abs(f.residual(gt_frames[o.observer], wrong)[:2]).max() > 5.0


# ---------------------------------------------------------------- Jacobian

@needs_run
def test_jacobian_independent_of_step_size(observations, streams, odom, gt_frames, median_offsets):
    """Central differences with eps=1e-6 and 1e-5 agree: the step size is not dominating the result."""
    for o in observations[:50]:
        f = make_factor(o, streams, odom, median_offsets[o.target])
        F_i, F_j = gt_frames[o.observer] @ random_pose(0.05, 0.1), gt_frames[o.target] @ random_pose(0.05, 0.1)
        J6, J5 = f.jacobian(F_i, F_j, eps=1e-6), f.jacobian(F_i, F_j, eps=1e-5)
        assert J6.shape == (3, 12)
        scale = np.abs(J5).max()           # pixel rows reach ~1e2-1e3 px/rad: compare relative to that
        assert np.abs(J6 - J5).max() < 1e-4 * scale, f"max diff {np.abs(J6 - J5).max():.2e}, scale {scale:.1e}"


@needs_run
def test_jacobian_predicts_residual_change(observations, streams, odom, gt_frames, median_offsets):
    """First-order Taylor check: r(F_i exp(d_i), F_j exp(d_j)) ≈ r0 + J d for a small step d."""
    for o in observations[:50]:
        f = make_factor(o, streams, odom, median_offsets[o.target])
        F_i, F_j = gt_frames[o.observer], gt_frames[o.target]
        J = f.jacobian(F_i, F_j, eps=1e-6)
        d = RNG.normal(scale=1e-4, size=12)
        actual = f.residual(F_i @ exp(d[:6]), F_j @ exp(d[6:])) - f.residual(F_i, F_j)
        np.testing.assert_allclose(actual, J @ d, atol=1e-3 * np.abs(J @ d).max() + 1e-9)


# ---------------------------------------------------------------- information form

@needs_run
def test_linearize_information_form(observations, streams, odom, gt_frames, median_offsets):
    """Lam = J^T W J (symmetric, PSD, rank 3: one 3-D measurement), eta = -J^T W r0."""
    o = observations[0]
    f = make_factor(o, streams, odom, median_offsets[o.target])
    F_i, F_j = gt_frames[o.observer] @ random_pose(0.05, 0.1), gt_frames[o.target]
    eta, Lam = f.linearize(F_i, F_j)
    J, r0, W = f.jacobian(F_i, F_j, eps=1e-6), f.residual(F_i, F_j), np.diag(1.0 / SIGMA**2)

    assert eta.shape == (12,) and Lam.shape == (12, 12)
    np.testing.assert_allclose(Lam, Lam.T, atol=1e-9 * np.abs(Lam).max())
    assert np.linalg.eigvalsh(Lam).min() > -1e-6 * np.abs(Lam).max(), "Lam must be positive semi-definite"
    assert np.linalg.matrix_rank(Lam, tol=1e-6 * np.abs(Lam).max()) == 3, "one (u, v, range) factor carries 3 DoF"
    np.testing.assert_allclose(Lam, J.T @ W @ J, rtol=1e-6, atol=1e-9 * np.abs(Lam).max())
    np.testing.assert_allclose(eta, -J.T @ W @ r0, rtol=1e-6, atol=1e-9 * np.abs(eta).max())


# ---------------------------------------------------------------- prior

def test_prior_zero_at_mean_and_pulls_back():
    """At its mean the prior gives eta = 0; displaced, the step solve(Lam, eta) points back to the mean."""
    mean = random_pose()
    p = PriorFactor(var=0, mean=mean, sigma=np.array([1e-2] * 3 + [1e-1] * 3))

    eta, Lam = p.linearize(mean)
    np.testing.assert_allclose(eta, 0.0, atol=1e-9)
    np.testing.assert_allclose(Lam, np.diag(1.0 / p.sigma**2))

    d = np.array([0.01, -0.02, 0.005, 0.1, 0.0, -0.05])
    eta, Lam = p.linearize(mean @ exp(d))
    np.testing.assert_allclose(np.linalg.solve(Lam, eta), -d, atol=1e-4)


# ================================================================ C1.2: odometry factor and its covariance
#
# Implement in this order and run the matching tests (-k <name>):
#   odometry_covariance (no bias, no floor) -> monte_carlo; bias -> bias; floor -> floor;
#   OdometryFactor.residual -> residual; .jacobian -> jacobian; .linearize -> linearize.

def segment_poses(m: int = 12, step_len: float = 0.1) -> np.ndarray:
    """(m+1, 4, 4) ground-truth camera poses of one curving, slightly tilted keyframe segment.

    Each step turns about optical y (the drift axis) and a little about x and z, so the yaw axis of
    later steps differs from the first one and the lever arm of early heading errors matters.
    """
    poses = [exp(np.array([0.1, -0.2, 0.15, 1.0, 2.0, 3.0]))]
    step = exp(np.array([0.02, 0.07, -0.015, 0.01, -0.005, step_len]))
    for _ in range(m):
        poses.append(poses[-1] @ step)
    return np.array(poses)


def steps_of(poses: np.ndarray) -> np.ndarray:
    """(m, 4, 4) frame steps inv(P_s) @ P_{s+1}."""
    return np.array([inv(a) @ b for a, b in zip(poses[:-1], poses[1:])])


def drift_errors(poses: np.ndarray, n: int, **drift) -> np.ndarray:
    """(n, 6) errors log(inv(z̄) @ z) of the segment's relative motion over n drift seeds."""
    z_bar = inv(poses[0]) @ poses[-1]
    out = []
    for seed in range(n):
        odom = drifted_odometry(poses, seed=seed, **drift)     # odom[0] = I, so z = odom[-1]
        out.append(log(inv(z_bar) @ odom[-1]))
    return np.array(out)


def random_cov(scale_rot: float = 0.01, scale_trans: float = 0.05) -> np.ndarray:
    """Full (6, 6) SPD covariance with correlations, [rot, trans] order."""
    A = RNG.normal(size=(6, 6)) * 0.3
    D = np.diag([scale_rot] * 3 + [scale_trans] * 3)
    return D @ (A @ A.T + np.eye(6)) @ D


def odometry_factor(small: float = 0.3) -> tuple:
    """(factor, X_a, z): a random relative motion z between a random pose X_a and X_a @ z."""
    z = random_pose(small, small)
    return Fm.OdometryFactor(z=z, cov=random_cov()), random_pose(), z


# ---------------------------------------------------------------- covariance

def test_odometry_covariance_matches_monte_carlo():
    """Predicted covariance of z equals the sample covariance of drifted_odometry within ~10 %.

    The test for the propagation math: noise of each step rotated into the step frame and carried to
    the segment end by the adjoint (incl. the lever arm of early heading errors).
    """
    poses = segment_poses()
    drift = dict(trans_sigma=0.05, yaw_sigma_deg_per_m=10.0)
    C_pred = Fm.odometry_covariance(steps_of(poses), floor=(0.0, 0.0), **drift)
    C_mc = np.cov(drift_errors(poses, 4000, **drift).T)

    assert C_pred.shape == (6, 6)
    np.testing.assert_allclose(C_pred, C_pred.T, atol=1e-15)
    d = np.diag(C_pred)
    tol = 0.1 * np.sqrt(np.outer(d, d)) + 1e-3 * d.max()      # 10 % of the entry's scale; tiny entries absolute
    assert np.all(np.abs(C_mc - C_pred) <= tol), f"max excess {np.max(np.abs(C_mc - C_pred) - tol):.2e}"


def test_odometry_covariance_bias_is_deterministic_error():
    """With only the bias, every seed gives the same error e; 'inflate' must add exactly outer(e, e)."""
    poses = segment_poses()
    bias = dict(trans_sigma=0.0, yaw_sigma_deg_per_m=0.0, yaw_bias_deg_per_m=2.0)
    e = drift_errors(poses, 1, **bias)[0]
    assert np.linalg.norm(e) > 1e-3, "setup: the bias must produce a visible error"

    C_ignore = Fm.odometry_covariance(steps_of(poses), bias_mode="ignore", floor=(0.0, 0.0), **bias)
    C_inflate = Fm.odometry_covariance(steps_of(poses), bias_mode="inflate", floor=(0.0, 0.0), **bias)
    np.testing.assert_allclose(C_ignore, 0.0, atol=1e-15)     # no random noise at all
    # first order in the total heading error (~2.4° here), so allow a few percent
    np.testing.assert_allclose(C_inflate, np.outer(e, e), atol=0.03 * np.abs(np.outer(e, e)).max())


def test_odometry_covariance_floor_makes_it_invertible():
    """gt_drift sessions have trans = 0: yaw-only noise leaves the covariance singular; the floor fixes that.

    (Rank 1 on a straight segment; on a curving one the transported yaw axes differ, but it stays < 6.)
    """
    steps = steps_of(segment_poses())
    drift = dict(trans_sigma=0.0, yaw_sigma_deg_per_m=0.5)
    C0 = Fm.odometry_covariance(steps, floor=(0.0, 0.0), **drift)
    assert np.linalg.matrix_rank(C0, tol=1e-9 * np.abs(C0).max()) < 6

    floor = (1e-4, 1e-3)
    C = Fm.odometry_covariance(steps, floor=floor, **drift)
    np.testing.assert_allclose(C - C0, np.diag([floor[0] ** 2] * 3 + [floor[1] ** 2] * 3), atol=1e-15)
    assert np.linalg.eigvalsh(C).min() > 0
    np.linalg.cholesky(C)                                     # raises if not positive definite


# ---------------------------------------------------------------- OdometryFactor

def test_odometry_residual_zero_at_truth():
    """r = log(inv(z) inv(X_a) X_b) is 0 when X_b = X_a @ z, and equals the offset when X_b is moved."""
    f, X_a, z = odometry_factor()
    r = f.residual(X_a, X_a @ z)
    assert r.shape == (6,)
    np.testing.assert_allclose(r, 0.0, atol=1e-9)

    d = np.array([0.01, -0.02, 0.03, 0.1, -0.05, 0.2])
    np.testing.assert_allclose(f.residual(X_a, X_a @ z @ exp(d)), d, atol=1e-9)


def test_odometry_jacobian_at_truth():
    """At X_b = X_a @ z the Jacobian is [-Ad(inv(z)), I]: catches swapped (δ_a, δ_b) blocks and sign errors."""
    f, X_a, z = odometry_factor()
    J = f.jacobian(X_a, X_a @ z, eps=1e-6)
    assert J.shape == (6, 12)
    np.testing.assert_allclose(J[:, 6:], np.eye(6), atol=1e-6)
    np.testing.assert_allclose(J[:, :6], -L.adjoint(inv(z)), atol=1e-6)


def test_odometry_jacobian_predicts_residual_change():
    """First-order Taylor check away from the truth: r(X_a exp(d_a), X_b exp(d_b)) ≈ r0 + J d."""
    for _ in range(10):
        f, X_a, z = odometry_factor()
        X_b = X_a @ z @ exp(RNG.normal(scale=0.05, size=6))
        J = f.jacobian(X_a, X_b, eps=1e-6)
        d = RNG.normal(scale=1e-4, size=12)
        actual = f.residual(X_a @ exp(d[:6]), X_b @ exp(d[6:])) - f.residual(X_a, X_b)
        np.testing.assert_allclose(actual, J @ d, atol=1e-3 * np.abs(J @ d).max() + 1e-9)


def test_odometry_linearize_pulls_back():
    """Information form of a relative factor, and a Gauss-Newton step on X_b alone lands on X_a @ z.

    Lam = Jᵀ W J with W = inv(cov): symmetric, PSD, rank 6 (it fixes the relative pose, not where the
    pair sits); eta = -Jᵀ W r0.
    """
    f, X_a, z = odometry_factor()
    offset = np.array([0.01, -0.008, 0.012, 0.02, -0.01, 0.015])
    X_b = X_a @ z @ exp(offset)
    eta, Lam = f.linearize(X_a, X_b)
    J, r0, W = f.jacobian(X_a, X_b, eps=1e-6), f.residual(X_a, X_b), np.linalg.inv(f.cov)

    assert eta.shape == (12,) and Lam.shape == (12, 12)
    scale = np.abs(Lam).max()
    np.testing.assert_allclose(Lam, Lam.T, atol=1e-9 * scale)
    assert np.linalg.eigvalsh(Lam).min() > -1e-9 * scale, "Lam must be positive semi-definite"
    assert np.linalg.matrix_rank(Lam, tol=1e-8 * scale) == 6, "a relative pose factor carries 6 DoF"
    np.testing.assert_allclose(Lam, J.T @ W @ J, rtol=1e-6, atol=1e-9 * scale)
    np.testing.assert_allclose(eta, -J.T @ W @ r0, rtol=1e-6, atol=1e-9 * np.abs(eta).max())

    # hold δ_a = 0 and solve for δ_b: one step removes the offset up to second order
    delta_b = np.linalg.solve(Lam[6:, 6:], eta[6:])
    left = log(inv(X_a @ z) @ X_b @ exp(delta_b))
    assert np.linalg.norm(left) < 0.05 * np.linalg.norm(offset), f"left {np.linalg.norm(left):.2e}"


# ---------------------------------------------------------------- run as a script

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

# ================================================================ N4: biased odometry factor
#   python3 -m pytest gbp/tests/test_gbp_factors.py -q -k bias
#   guide: docs/coding_guide_n4_bias_variable.md, Step 1

def test_bias_direction_matches_drift():
    """A bias-only drift moves the segment's relative motion by beta * b, to first order: sign and lever
    arm of odometry_bias_direction."""
    poses = segment_poses()
    bias_deg = 2.0
    e = drift_errors(poses, 1, trans_sigma=0.0, yaw_sigma_deg_per_m=0.0, yaw_bias_deg_per_m=bias_deg)[0]
    b = Fm.odometry_bias_direction(steps_of(poses))
    np.testing.assert_allclose(np.deg2rad(bias_deg) * b, e, atol=0.03 * np.abs(e).max())


def test_bias_residual_zero_at_true_bias():
    """At the true poses, the residual with the true bias is ~0 (second order); with beta = 0 it is the
    bias error itself."""
    poses = segment_poses()
    beta = np.deg2rad(2.0)
    odom = drifted_odometry(poses, trans_sigma=0.0, yaw_sigma_deg_per_m=0.0, yaw_bias_deg_per_m=2.0)
    f = Fm.BiasedOdometryFactor(z=odom[-1], cov=random_cov(), b=Fm.odometry_bias_direction(steps_of(poses)))
    X_a, X_b = poses[0], poses[-1]
    r0 = f.residual(X_a, X_b, 0.0)
    assert np.abs(r0).max() > 1e-3
    assert np.abs(f.residual(X_a, X_b, beta)).max() < 0.03 * np.abs(r0).max()


def test_bias_linearize_pose_block_and_bias_column():
    """With b = 0 the 13-D Gaussian is OdometryFactor's 12-D one plus an empty bias row/column; at
    X_b = X_a @ z the bias column of the Jacobian is b."""
    f12, X_a, z = odometry_factor()
    f13 = Fm.BiasedOdometryFactor(z=f12.z, cov=f12.cov, b=np.zeros(6))
    X_b = X_a @ z @ exp(RNG.normal(0, 0.01, 6))
    eta12, Lam12 = f12.linearize(X_a, X_b)
    eta13, Lam13 = f13.linearize(X_a, X_b, 0.0)
    assert eta13.shape == (13,) and Lam13.shape == (13, 13)
    np.testing.assert_allclose(eta13[:12], eta12, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(Lam13[:12, :12], Lam12, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(Lam13[12], 0.0, atol=1e-9)

    b = RNG.normal(0, 0.05, 6)
    f13 = Fm.BiasedOdometryFactor(z=f12.z, cov=f12.cov, b=b)
    J = f13.jacobian(X_a, X_a @ z, 0.0, 1e-6)
    np.testing.assert_allclose(J[:, 12], b, atol=1e-6)
