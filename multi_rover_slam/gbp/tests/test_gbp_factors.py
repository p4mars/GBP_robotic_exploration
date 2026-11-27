"""Tests for gbp/factors.py: the observation factor h(F_i, F_j) and the prior factor.

Run all:        cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_factors.py -q
Run one:        cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_factors.py::test_residual_zero_at_ground_truth -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/

from cslam_bridge.odometry import drifted_odometry  # noqa: E402
from cslam_bridge.run_data import load_run  # noqa: E402
from gbp.data import TARGET_OFFSET_M, read_base_poses, read_observations, target_offset  # noqa: E402
from gbp.factors import ObservationFactor, PriorFactor  # noqa: E402
from gbp.lie import exp, inv  # noqa: E402

RUN_FOLDER = "26-11-17_13-49__9R__wander__60s"
RUN = Path(__file__).resolve().parents[2] / "out" / "multi_rover_setup" / RUN_FOLDER
N_ROVERS = int(RUN_FOLDER.split("__")[1].rstrip("R"))
SIGMA = np.array([2.0, 2.0, 0.05])     # fixed noise model for the factors under test (px, px, m)
N_SAMPLES = 200                        # observations per test; numeric Jacobians are 24 residual calls each

pytestmark = pytest.mark.skipif(not (RUN / "observations.csv").is_file(), reason=f"run {RUN_FOLDER} not found")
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

def test_residual_zero_at_ground_truth(observations, streams, base_poses, odom, gt_frames):
    """At the true frames, with the exact target offset and noise-free z, the model reproduces the CSV."""
    for o in observations:
        f = make_factor(o, streams, odom, exact_offset(streams, base_poses, o.target, o.frame))
        r = f.residual(gt_frames[o.observer], gt_frames[o.target])
        assert np.abs(r[:2]).max() < 0.1, f"frame {o.frame}, {o.observer}->{o.target}: pixel residual {r[:2]}"
        assert abs(r[2]) < 1e-3, f"frame {o.frame}, {o.observer}->{o.target}: range residual {r[2]:.4f} m"


def test_residual_small_with_median_offset(observations, streams, odom, gt_frames, median_offsets):
    """The offset GBP will actually use (one median per rover): error must stay well below the 2 px noise."""
    errs = np.array([
        make_factor(o, streams, odom, median_offsets[o.target]).residual(gt_frames[o.observer], gt_frames[o.target])
        for o in observations
    ])
    assert np.median(np.abs(errs[:, :2])) < 1.0, f"median pixel residual {np.median(np.abs(errs[:, :2])):.2f} px"
    assert np.median(np.abs(errs[:, 2])) < 0.02, f"median range residual {np.median(np.abs(errs[:, 2])):.3f} m"


def test_residual_invariant_to_shared_frame(observations, streams, odom, gt_frames, median_offsets):
    """Moving the shared frame (G @ F for all rovers) changes nothing: why F_0 needs a prior (gauge)."""
    G = random_pose(max_angle=np.pi / 2, max_trans=10.0)
    for o in observations[:20]:
        f = make_factor(o, streams, odom, median_offsets[o.target])
        F_i, F_j = gt_frames[o.observer], gt_frames[o.target]
        np.testing.assert_allclose(f.residual(G @ F_i, G @ F_j), f.residual(F_i, F_j), atol=1e-6)


def test_residual_detects_wrong_frame(observations, streams, odom, gt_frames, median_offsets):
    """Sanity: rotating the target's frame by 10 deg must produce a clearly non-zero residual."""
    o = observations[0]
    f = make_factor(o, streams, odom, median_offsets[o.target])
    wrong = gt_frames[o.target] @ exp(np.array([0.0, np.deg2rad(10.0), 0.0, 0.0, 0.0, 0.0]))
    assert np.abs(f.residual(gt_frames[o.observer], wrong)[:2]).max() > 5.0


# ---------------------------------------------------------------- Jacobian

def test_jacobian_independent_of_step_size(observations, streams, odom, gt_frames, median_offsets):
    """Central differences with eps=1e-6 and 1e-5 agree: the step size is not dominating the result."""
    for o in observations[:50]:
        f = make_factor(o, streams, odom, median_offsets[o.target])
        F_i, F_j = gt_frames[o.observer] @ random_pose(0.05, 0.1), gt_frames[o.target] @ random_pose(0.05, 0.1)
        J6, J5 = f.jacobian(F_i, F_j, eps=1e-6), f.jacobian(F_i, F_j, eps=1e-5)
        assert J6.shape == (3, 12)
        scale = np.abs(J5).max()           # pixel rows reach ~1e2-1e3 px/rad: compare relative to that
        assert np.abs(J6 - J5).max() < 1e-4 * scale, f"max diff {np.abs(J6 - J5).max():.2e}, scale {scale:.1e}"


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


# ---------------------------------------------------------------- run as a script

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))