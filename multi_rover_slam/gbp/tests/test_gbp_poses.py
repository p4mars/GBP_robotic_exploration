"""Tests for gbp.poses: GBP over one pose variable per keyframe (Phase C1).

Implement gbp/poses.py step by step (docs/coding_guide_c1_*.md); each step's tests run on their own:

    cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_poses.py -q -k <section>

Sections so far: keyframes (Step 1), sightings (Step 3).

``gbp.poses`` is imported as a module (``P``) so that a section's tests run as soon as its functions
exist, even while later ones are still missing.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/

from gbp import poses as P  # noqa: E402
from gbp.data import keyframe_step, read_base_poses, read_observations  # noqa: E402

RUN_DIR = Path(__file__).resolve().parents[2] / "out" / "multi_rover_setup"
RUN_FOLDER = "26-11-17_13-49__9R__wander__60s"
RUN = RUN_DIR / RUN_FOLDER
N_ROVERS = int(RUN_FOLDER.split("__")[1].rstrip("R"))   # '9R' -> 9

needs_run = pytest.mark.skipif(not (RUN / "observations.csv").is_file(), reason=f"run {RUN_FOLDER} not found")


# ====================================================================== keyframes (Step 1)
#   python3 -m pytest gbp/tests/test_gbp_poses.py -q -k keyframes

def test_keyframes_grid_shape():
    """Starts at 0, constant spacing, nothing past the end; include_last adds the last frame exactly once."""
    frames = P.keyframe_grid(100, 12)
    np.testing.assert_array_equal(frames, np.arange(0, 100, 12))   # 0, 12, ..., 96
    assert frames.dtype.kind == "i"
    assert len(frames) == int(np.ceil(100 / 12))

    with_last = P.keyframe_grid(100, 12, include_last=True)
    np.testing.assert_array_equal(with_last, np.append(np.arange(0, 100, 12), 99))

    already_on_grid = P.keyframe_grid(97, 12, include_last=True)   # 96 = 97 - 1 is on the grid
    np.testing.assert_array_equal(already_on_grid, np.arange(0, 97, 12))

    with pytest.raises(ValueError):
        P.keyframe_grid(100, 0)
    with pytest.raises(ValueError):
        P.keyframe_grid(0, 12)


def test_keyframes_index_roundtrip_and_off_grid():
    """frame -> k is exact on the grid and refuses everything else (no silent rounding)."""
    frames = P.keyframe_grid(100, 12)
    for k, f in enumerate(frames):
        assert P.keyframe_index(frames, int(f)) == k
        assert isinstance(P.keyframe_index(frames, int(f)), int)
    for off_grid in (5, 13, 97, 120):                # between keyframes, and past the last one
        with pytest.raises(ValueError):
            P.keyframe_index(frames, off_grid)


def test_keyframes_last_index():
    """Every frame maps to the keyframe at or before it; frames on a keyframe map to that keyframe."""
    frames = P.keyframe_grid(50, 12)                 # 0, 12, 24, 36, 48
    query = np.arange(50)
    np.testing.assert_array_equal(P.last_keyframe_index(frames, query), query // 12)

    frames = P.keyframe_grid(50, 12, include_last=True)   # 0, 12, 24, 36, 48, 49
    k = P.last_keyframe_index(frames, np.array([47, 48, 49]))
    np.testing.assert_array_equal(k, [3, 4, 5])


@needs_run
def test_keyframes_every_sighting_on_grid():
    """The property C1 rests on: every kept sighting is at a keyframe, so it links two existing poses."""
    base = read_base_poses(RUN, N_ROVERS)
    n_frames = {len(b) for b in base}
    assert len(n_frames) == 1, f"rovers have different frame counts: {n_frames}"

    frames = P.keyframe_grid(n_frames.pop(), keyframe_step(1.0, 12.5))
    observations = read_observations(RUN, every_s=1.0, fps=12.5)
    assert observations, "no sightings kept"
    for o in observations:
        P.keyframe_index(frames, o.frame)            # raises if the sighting is off the grid


# ====================================================================== sightings (Step 3)
#   python3 -m pytest gbp/tests/test_gbp_poses.py -q -k sightings

sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/ (shared synthetic scene)

from dataclasses import replace  # noqa: E402

from gbp.data import Observation  # noqa: E402
from gbp.factors import ObservationFactor, predict  # noqa: E402
from gbp.lie import exp  # noqa: E402
from test_gbp_init import K, O_J, synthetic_factors, synthetic_scene  # noqa: E402

SIGMA = np.array([2.0, 2.0, 0.05])     # [px, px, m]
STEP = 12


def synthetic_observations(gt, step=STEP, sigma=SIGMA):
    """Exact sightings at every keyframe for every ordered pair whose target is in front of the camera.

    The synthetic poses are in the world frame, so the true pose variables are simply gt[i][f].
    """
    obs = []
    n_rovers, n_frames = len(gt), len(gt[0])
    for f in range(0, n_frames, step):
        for i in range(n_rovers):
            for j in range(n_rovers):
                if i == j:
                    continue
                p = (np.linalg.inv(gt[i][f]) @ gt[j][f] @ np.append(O_J, 1.0))[:3]
                if p[2] < 0.5:
                    continue
                z = predict(np.eye(4), np.eye(4), gt[i][f], gt[j][f], O_J, K)
                obs.append(Observation(observer=i, target=j, frame=f, z=z, sigma=sigma.copy()))
    return obs


def energy(eta, Lam, delta):
    """Negative log-density (up to a constant) of an information-form Gaussian at delta."""
    return 0.5 * delta @ Lam @ delta - eta @ delta


@pytest.fixture(scope="module")
def sighting_scene():
    gt, odom, F_true = synthetic_scene()
    n = len(gt)
    frames = P.keyframe_grid(len(gt[0]), STEP)
    observations = synthetic_observations(gt)
    sightings = P.build_pose_sightings(observations, [O_J] * n, [K] * n, frames)
    return gt, frames, observations, sightings


def test_sightings_swap_blocks_is_the_same_density():
    """Swapping reorders the unknowns only: same energy for the reordered vector, and swapping twice is a no-op."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(12, 12))
    Lam = A @ A.T + np.eye(12)
    eta = rng.normal(size=12)
    eta_s, Lam_s = P.swap_blocks(eta, Lam)

    d_a, d_b = rng.normal(size=6), rng.normal(size=6)
    assert np.isclose(energy(eta, Lam, np.r_[d_a, d_b]), energy(eta_s, Lam_s, np.r_[d_b, d_a]))
    np.testing.assert_allclose(Lam_s[:6, :6], Lam[6:, 6:])
    np.testing.assert_allclose(Lam_s[:6, 6:], Lam[6:, :6])

    eta_2, Lam_2 = P.swap_blocks(eta_s, Lam_s)
    np.testing.assert_array_equal(eta_2, eta)
    np.testing.assert_array_equal(Lam_2, Lam)


def test_sightings_pose_factor_equals_frame_factor():
    """The claim Step 3 rests on: with c = I, a sighting on poses x = F @ c gives Phase A's residual."""
    gt, odom, F_true = synthetic_scene()
    rng = np.random.default_rng(1)
    for f in synthetic_factors(gt, odom, F_true)[:50]:
        pose_f = replace(f, c_i=np.eye(4), c_j=np.eye(4))
        F_i = F_true[f.i] @ exp(rng.normal(0, 0.1, 6))       # arbitrary frames, not the truth
        F_j = F_true[f.j] @ exp(rng.normal(0, 0.1, 6))
        np.testing.assert_allclose(pose_f.residual(F_i @ f.c_i, F_j @ f.c_j), f.residual(F_i, F_j),
                                   rtol=1e-9, atol=1e-9)


def test_sightings_build_fields(sighting_scene):
    """One PoseSighting per observation, on the right keyframe, with identity c and the right o_j / K."""
    gt, frames, observations, sightings = sighting_scene
    n = len(gt)
    offsets = [O_J + 0.01 * r for r in range(n)]             # distinguishable per rover
    intrinsics = [K * (1.0 + 0.1 * r) for r in range(n)]
    built = P.build_pose_sightings(observations, offsets, intrinsics, frames)

    assert len(built) == len(observations) > 0
    for o, s in zip(observations, built):
        assert s.frame == o.frame and frames[s.k] == o.frame and s.k == o.frame // STEP
        assert s.observer_key == (o.observer, s.k) and s.target_key == (o.target, s.k)
        np.testing.assert_array_equal(s.factor.c_i, np.eye(4))
        np.testing.assert_array_equal(s.factor.c_j, np.eye(4))
        np.testing.assert_array_equal(s.factor.o_j, offsets[o.target])      # target's point
        np.testing.assert_array_equal(s.factor.K, intrinsics[o.observer])   # observer's camera
        np.testing.assert_array_equal(s.factor.z, o.z)


def test_sightings_residual_zero_at_true_poses(sighting_scene):
    """Exact sightings evaluated at the true poses fit perfectly."""
    gt, frames, observations, sightings = sighting_scene
    for s in sightings:
        r = s.factor.residual(gt[s.factor.i][s.frame], gt[s.factor.j][s.frame])
        np.testing.assert_allclose(r, 0.0, atol=1e-9)


def test_sightings_build_rejects_bad_input():
    """Off-grid frames and self-sightings are bugs and must raise, not be rounded or skipped."""
    frames = P.keyframe_grid(100, STEP)
    off_grid = Observation(observer=0, target=1, frame=5, z=np.zeros(3), sigma=SIGMA)
    with pytest.raises(ValueError):
        P.build_pose_sightings([off_grid], [O_J] * 2, [K] * 2, frames)
    self_sight = Observation(observer=1, target=1, frame=12, z=np.zeros(3), sigma=SIGMA)
    with pytest.raises(ValueError):
        P.build_pose_sightings([self_sight], [O_J] * 2, [K] * 2, frames)


def test_sightings_group_unordered_pairs():
    """Mutual sightings in one frame share a node; lower rover first; swapped = observer is the higher rover."""
    frames = P.keyframe_grid(100, STEP)
    z = np.array([320.0, 240.0, 3.0])
    observations = [
        Observation(0, 1, 0, z, SIGMA),     # 0 sees 1 at k=0
        Observation(1, 0, 0, z, SIGMA),     # 1 sees 0 at k=0  -> same node, swapped
        Observation(2, 0, 12, z, SIGMA),    # 2 sees 0 at k=1  -> swapped
        Observation(0, 2, 24, z, SIGMA),    # 0 sees 2 at k=2  -> different keyframe, own node
        Observation(0, 1, 36, z, SIGMA),    # same rover pair as the first, other keyframe
    ]
    sightings = P.build_pose_sightings(observations, [O_J] * 3, [K] * 3, frames)
    groups = P.group_sightings(sightings)

    assert list(groups) == [((0, 0), (1, 0)), ((0, 1), (2, 1)), ((0, 2), (2, 2)), ((0, 3), (1, 3))]
    assert [sw for _, sw in groups[(0, 0), (1, 0)]] == [False, True]
    assert groups[(0, 0), (1, 0)][1][0] is sightings[1].factor
    assert [sw for _, sw in groups[(0, 1), (2, 1)]] == [True]
    assert [sw for _, sw in groups[(0, 2), (2, 2)]] == [False]
    assert sum(len(m) for m in groups.values()) == len(observations)


def test_sightings_linearize_oriented_matches_hand_assembly(sighting_scene):
    """The node's 12-D Gaussian equals each sighting's own Gaussian placed at its variables' slots by index.

    The hand assembly never calls swap_blocks, so it checks the swap logic independently.
    """
    gt, frames, observations, sightings = sighting_scene
    groups = P.group_sightings(sightings)
    mutual = [k for k, m in groups.items() if len(m) == 2]
    assert mutual, "synthetic scene has no mutual sighting"

    rng = np.random.default_rng(2)
    for (key_a, key_b) in mutual[:10]:
        X = {key: gt[key[0]][frames[key[1]]] @ exp(rng.normal(0, 0.05, 6)) for key in (key_a, key_b)}
        slot = {key_a: np.arange(0, 6), key_b: np.arange(6, 12)}

        eta_ref, Lam_ref = np.zeros(12), np.zeros((12, 12))
        for f, _ in groups[key_a, key_b]:
            obs_key, tgt_key = (f.i, key_a[1]), (f.j, key_a[1])
            e, L = f.linearize(X[obs_key], X[tgt_key])            # factor's own order (observer, target)
            idx = np.r_[slot[obs_key], slot[tgt_key]]
            eta_ref[idx] += e
            Lam_ref[np.ix_(idx, idx)] += L

        eta, Lam = P.linearize_oriented(groups[key_a, key_b], X[key_a], X[key_b])
        np.testing.assert_allclose(eta, eta_ref, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(Lam, Lam_ref, rtol=1e-8, atol=1e-6)
        np.testing.assert_allclose(Lam, Lam.T)


def test_sightings_no_pull_at_true_poses(sighting_scene):
    """At the truth every node's information vector is zero (no correction) and its precision is PSD."""
    gt, frames, observations, sightings = sighting_scene
    for (key_a, key_b), meas in P.group_sightings(sightings).items():
        eta, Lam = P.linearize_oriented(meas, gt[key_a[0]][frames[key_a[1]]], gt[key_b[0]][frames[key_b[1]]])
        scale = np.abs(Lam).max()
        np.testing.assert_allclose(eta, 0.0, atol=1e-6 * np.sqrt(scale))
        assert np.linalg.eigvalsh(Lam).min() > -1e-6 * scale


@needs_run
def test_sightings_recorded_run_groups():
    """On a recorded run: nothing lost, every node links two different rovers at the same keyframe."""
    base = read_base_poses(RUN, N_ROVERS)
    frames = P.keyframe_grid(len(base[0]), keyframe_step(1.0, 12.5))
    observations = read_observations(RUN, every_s=1.0, fps=12.5)
    sightings = P.build_pose_sightings(observations, [O_J] * N_ROVERS, [K] * N_ROVERS, frames)
    groups = P.group_sightings(sightings)

    assert sum(len(m) for m in groups.values()) == len(observations)
    for (key_a, key_b), meas in groups.items():
        assert key_a[0] < key_b[0] and key_a[1] == key_b[1]
        assert 1 <= len(meas) <= 2                                # at most i->j and j->i per frame
