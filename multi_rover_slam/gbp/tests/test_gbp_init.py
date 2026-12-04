"""Tests for gbp.init: pairwise Umeyama alignment and the frame propagation from rover 0."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/

from cslam_bridge.evaluate import rotation_angle_deg  # noqa: E402
from gbp.factors import ObservationFactor, predict  # noqa: E402
from gbp.init import initialize, observed_point, pairwise_transforms  # noqa: E402
from gbp.lie import inv  # noqa: E402

K = np.array([[184.75, 0.0, 320.0], [0.0, 184.75, 240.0], [0.0, 0.0, 1.0]])
O_J = np.array([0.0, 0.25, 0.4])        # target point in the target's camera frame (any fixed value works)
RUN_DIR = Path(__file__).resolve().parents[2] / "out/multi_rover_setup/26-11-17_12-24__9R__orbit__60s"


# ---------------------------------------------------------------- synthetic scene

def make_pose(rotvec, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = t
    return T


def synthetic_scene(n_rovers: int = 4, n_frames: int = 200, seed: int = 0):
    """GT camera poses per rover, zero-drift odometry, and the true frames F_i = G_i[0].

    Each rover drives a circle around its own centre and turns, so it sees the others from many
    directions (non-collinear points for Umeyama).
    """
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-4, 4, size=(n_rovers, 3)) * [1, 1, 0.1]
    gt, odom = [], []
    for k in range(n_rovers):
        phase = rng.uniform(0, 2 * np.pi)
        poses = []
        for t in range(n_frames):
            a = phase + 2 * np.pi * t / n_frames
            pos = centres[k] + 1.5 * np.array([np.cos(a), np.sin(a), 0.0])
            rot = rng.normal(0, 0.05, 3) + [0.0, a + k, 0.0]   # mostly turning about optical y
            poses.append(make_pose(rot, pos))
        poses = np.array(poses)
        gt.append(poses)
        odom.append(np.array([inv(poses[0]) @ P for P in poses]))   # odom[0] = I, like drifted_odometry
    F_true = [g[0] for g in gt]
    return gt, odom, F_true


def synthetic_factors(gt, odom, F_true, *, sigma_px=0.0, sigma_r=0.0, seed=0, skip=lambda i, j: False):
    """One exact (or noisy) observation per frame and ordered pair, if the target is in front of the camera."""
    rng = np.random.default_rng(seed)
    factors = []
    n_rovers, n_frames = len(gt), len(gt[0])
    for t in range(n_frames):
        for i in range(n_rovers):
            for j in range(n_rovers):
                if i == j or skip(i, j):
                    continue
                p = (inv(gt[i][t]) @ gt[j][t] @ np.append(O_J, 1.0))[:3]
                if p[2] < 0.5:                                   # behind or too close to the camera
                    continue
                z = predict(F_true[i], F_true[j], odom[i][t], odom[j][t], O_J, K)
                sigma = np.array([sigma_px, sigma_px, sigma_r])
                z_noisy = z + rng.normal(0.0, sigma) if (sigma_px or sigma_r) else z
                factors.append(ObservationFactor(i, j, odom[i][t], odom[j][t], O_J, K, z_noisy,
                                                 np.maximum(sigma, 1e-3)))
    return factors


def frame_errors(F, F_true):
    """Per rover j >= 1: translation [m] and rotation [deg] error of F_0^-1 F_j."""
    out = []
    for j in range(1, len(F)):
        E = inv(inv(F[0]) @ F[j]) @ (inv(F_true[0]) @ F_true[j])
        out.append((float(np.linalg.norm(E[:3, 3])), rotation_angle_deg(E)))
    return out


@pytest.fixture(scope="module")
def scene():
    return synthetic_scene()


# ---------------------------------------------------------------- tests

def test_scene_has_observations_for_every_pair(scene):
    """Guards the test setup itself: every ordered pair must be observed often enough."""
    factors = synthetic_factors(*scene)
    counts = {}
    for f in factors:
        counts[f.i, f.j] = counts.get((f.i, f.j), 0) + 1
    n = len(scene[0])
    assert len(counts) == n * (n - 1)
    assert min(counts.values()) >= 5


def test_observed_point_inverts_projection(scene):
    """(u, v, range) -> 3-D point must give back the true point in the observer camera."""
    gt, odom, F_true = scene
    f = synthetic_factors(gt, odom, F_true)[0]
    p_true = (inv(F_true[f.i] @ f.c_i) @ F_true[f.j] @ f.c_j @ np.append(f.o_j, 1.0))[:3]
    np.testing.assert_allclose(observed_point(f), p_true, atol=1e-9)


def test_pairwise_transform_is_exact_without_noise(scene):
    """T_ji must equal F_j^-1 F_i for every observed pair."""
    gt, odom, F_true = scene
    pairs = pairwise_transforms(synthetic_factors(gt, odom, F_true))
    for (i, j), (T_ji, n_obs) in pairs.items():
        T_true = inv(F_true[j]) @ F_true[i]
        np.testing.assert_allclose(T_ji, T_true, atol=1e-6)
        assert n_obs >= 5


def test_initialize_exact_without_noise(scene):
    gt, odom, F_true = scene
    F = initialize(synthetic_factors(gt, odom, F_true), len(gt))
    np.testing.assert_allclose(F[0], np.eye(4))                    # gauge: shared frame = odom_0
    for trans, rot in frame_errors(F, F_true):
        assert trans < 1e-6 and rot < 1e-4


def test_initialize_uses_reverse_direction(scene):
    """Only rover j observes rover 0, never the other way round: the T_ji branch must still place j."""
    gt, odom, F_true = scene
    factors = synthetic_factors(gt, odom, F_true, skip=lambda i, j: i == 0)  # rover 0 observes nobody
    F = initialize(factors, len(gt))
    for trans, rot in frame_errors(F, F_true):
        assert trans < 1e-6 and rot < 1e-4


def test_initialize_chain_through_other_rovers(scene):
    """No direct link 0 <-> 3: rover 3 must be reached via 1 or 2."""
    gt, odom, F_true = scene
    factors = synthetic_factors(gt, odom, F_true, skip=lambda i, j: {i, j} == {0, 3})
    F = initialize(factors, len(gt))
    assert F[3] is not None
    for trans, rot in frame_errors(F, F_true):
        assert trans < 1e-6 and rot < 1e-4


def test_initialize_disconnected_rover_is_none(scene):
    gt, odom, F_true = scene
    last = len(gt) - 1
    factors = synthetic_factors(gt, odom, F_true, skip=lambda i, j: last in (i, j))
    F = initialize(factors, len(gt))
    assert F[last] is None
    assert all(F[k] is not None for k in range(last))


def test_initialize_ignores_pairs_below_min_obs(scene):
    gt, odom, F_true = scene
    factors = synthetic_factors(gt, odom, F_true)
    F = initialize(factors, len(gt), min_obs=10**6)               # no pair qualifies
    assert F[0] is not None and all(F[k] is None for k in range(1, len(gt)))


def test_initialize_with_noise_is_close(scene):
    """Realistic noise: init only has to be good enough for GBP to converge."""
    gt, odom, F_true = scene
    F = initialize(synthetic_factors(gt, odom, F_true, sigma_px=2.0, sigma_r=0.05), len(gt))
    for trans, rot in frame_errors(F, F_true):
        assert trans < 0.10 and rot < 2.0


# ---------------------------------------------------------------- real recording (optional)

@pytest.mark.skipif(not (RUN_DIR / "observations.csv").is_file(), reason="recorded run not available")
def test_initialize_on_recorded_run():
    from gbp.data import load
    from gbp.factors import build_factors

    data = load(RUN_DIR, sigma_px=0.0, range_rel=0.0, range_abs=0.0)
    F = initialize(build_factors(data), len(data.streams))
    for j, (trans, rot) in enumerate(frame_errors(F, data.gt_frames), start=1):
        if F[j] is None:
            continue
        # target offset is a median (rover tilt) -> a few cm, not exact
        assert trans < 0.1, f"rover {j}: {trans:.3f} m"
        assert rot < 3.0, f"rover {j}: {rot:.2f} deg"