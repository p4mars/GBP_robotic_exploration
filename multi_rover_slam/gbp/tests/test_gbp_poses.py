"""Tests for gbp.poses: GBP over one pose variable per keyframe (Phase C1).

Implement gbp/poses.py step by step (docs/coding_guide_c1_*.md); each step's tests run on their own:

    cd multi_rover_slam && python3 -m pytest gbp/tests/test_gbp_poses.py -q -k <section>

Sections so far: keyframes (Step 1), sightings (Step 3), build (Step 4), loop (Step 5).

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


# ====================================================================== build (Step 4)
#   python3 -m pytest gbp/tests/test_gbp_poses.py -q -k build

from gbp.factors import OdometryFactor, odometry_covariance  # noqa: E402
from gbp.gbp import Gaussian  # noqa: E402
from gbp.lie import inv, log  # noqa: E402

DRIFT = {"trans_sigma": 0.02, "yaw_bias_deg_per_m": 0.5, "yaw_sigma_deg_per_m": 0.5}


def shared_frame_scene():
    """Synthetic scene expressed in rover 0's odom frame (the shared frame of C1).

    Returns gt (true poses in the shared frame, so gt[0][0] = I), the drift-free odometry, the true
    frames F (odom_i -> shared) and exact sightings on the keyframe grid.
    """
    gt_world, odom, _ = synthetic_scene()
    to_shared = inv(gt_world[0][0])
    gt = [np.einsum("ij,njk->nik", to_shared, g) for g in gt_world]
    F = [g[0] for g in gt]                                   # odom_i[0] = I, so F_i = x_{i,0}
    return gt, odom, F, synthetic_observations(gt)


def build(odom, observations, F, drift=None, **kwargs):
    n = len(odom)
    frames = P.keyframe_grid(len(odom[0]), STEP)
    return P.build_pose_graph_from(odom, observations, [O_J] * n, [K] * n, frames, F, drift or {}, **kwargs)


def joint_information(graph):
    """Dense joint Gaussian over all 6·N tangent unknowns: priors on the diagonal, nodes at (a, b)."""
    n = len(graph.variables)
    eta, Lam = np.zeros(6 * n), np.zeros((6 * n, 6 * n))
    for v_id, v in enumerate(graph.variables):
        s = slice(6 * v_id, 6 * v_id + 6)
        eta[s] += v.prior.eta
        Lam[s, s] += v.prior.Lam
    for fn in graph.factors:
        idx = np.r_[6 * fn.a:6 * fn.a + 6, 6 * fn.b:6 * fn.b + 6]
        eta[idx] += fn.linear.eta
        Lam[np.ix_(idx, idx)] += fn.linear.Lam
    return eta, Lam


@pytest.fixture(scope="module")
def built_scene():
    gt, odom, F, observations = shared_frame_scene()
    return gt, odom, F, observations, build(odom, observations, F)


def test_build_variables_and_index(built_scene):
    """K variables per rover, rover by rover; index maps (rover, k) to them; means = F_i @ odom_i[f_k]."""
    gt, odom, F, observations, graph = built_scene
    n, K_ = len(odom), len(graph.keyframes)
    assert len(graph.variables) == n * K_
    assert sorted(graph.index.values()) == list(range(n * K_))
    for (i, k), v_id in graph.index.items():
        v = graph.variables[v_id]
        assert (v.rover, v.k, v.frame) == (i, k, graph.keyframes[k])
        np.testing.assert_allclose(v.mean, F[i] @ odom[i][v.frame], atol=1e-12)
        np.testing.assert_allclose(v.mean, gt[i][v.frame], atol=1e-9)      # true F -> true poses


def test_build_odometry_chains(built_scene):
    """K-1 odometry nodes per rover linking (i, k) -> (i, k+1) in order; z is the measured relative motion."""
    gt, odom, F, observations, graph = built_scene
    assert len(graph.chains) == len(odom)
    for i, chain in enumerate(graph.chains):
        assert len(chain) == len(graph.keyframes) - 1
        for k, fid in enumerate(chain):
            fn = graph.factors[fid]
            assert fn.kind == "odom"
            assert (fn.a, fn.b) == (graph.index[i, k], graph.index[i, k + 1])
            (factor, swapped), = fn.measurements
            assert isinstance(factor, OdometryFactor) and not swapped
            f_a, f_b = graph.keyframes[k], graph.keyframes[k + 1]
            np.testing.assert_allclose(factor.z, inv(odom[i][f_a]) @ odom[i][f_b], atol=1e-12)
            # initial means come from the same odometry, so every odometry residual starts at zero
            r = factor.residual(graph.variables[fn.a].mean, graph.variables[fn.b].mean)
            np.testing.assert_allclose(r, 0.0, atol=1e-9)


def test_build_odometry_covariance_passthrough():
    """Each node's covariance is odometry_covariance of exactly its segment, with drift, bias mode and floor."""
    gt, odom, F, observations = shared_frame_scene()
    floor = (2e-4, 3e-3)
    graph = build(odom, observations, F, DRIFT, bias_mode="inflate", odom_floor=floor)
    for i, chain in enumerate(graph.chains):
        for k in (0, len(chain) - 1):
            f_a, f_b = int(graph.keyframes[k]), int(graph.keyframes[k + 1])
            steps = P.segment_steps(odom[i], f_a, f_b)
            assert len(steps) == f_b - f_a
            expected = odometry_covariance(steps, DRIFT["trans_sigma"], DRIFT["yaw_sigma_deg_per_m"],
                                           DRIFT["yaw_bias_deg_per_m"], "inflate", floor)
            (factor, _), = graph.factors[chain[k]].measurements
            np.testing.assert_allclose(factor.cov, expected, rtol=1e-12, atol=1e-18)


def test_build_sighting_nodes(built_scene):
    """One 'obs' node per unordered variable pair (lower rover first, same keyframe); no sighting lost."""
    gt, odom, F, observations, graph = built_scene
    obs_nodes = [fn for fn in graph.factors if fn.kind == "obs"]
    assert obs_nodes
    pairs = [(fn.a, fn.b) for fn in obs_nodes]
    assert len(set(pairs)) == len(pairs)
    assert sum(len(fn.measurements) for fn in obs_nodes) == len(observations)
    for fn in obs_nodes:
        va, vb = graph.variables[fn.a], graph.variables[fn.b]
        assert va.rover < vb.rover and va.k == vb.k
        for factor, swapped in fn.measurements:
            assert {factor.i, factor.j} == {va.rover, vb.rover}
            assert swapped == (factor.i == vb.rover)


def test_build_factor_ids_are_the_incidence(built_scene):
    """variable.factor_ids lists exactly the nodes touching it; no two nodes share an unordered pair."""
    gt, odom, F, observations, graph = built_scene
    touching = {v_id: [] for v_id in range(len(graph.variables))}
    for fid, fn in enumerate(graph.factors):
        assert fn.a != fn.b
        touching[fn.a].append(fid)
        touching[fn.b].append(fid)
    for v_id, v in enumerate(graph.variables):
        assert v.factor_ids == touching[v_id]
    pairs = [frozenset((fn.a, fn.b)) for fn in graph.factors]
    assert len(set(pairs)) == len(pairs)


def test_build_priors(built_scene):
    """Tight identity prior on (0, 0), weak priors on every other rover's first pose, nothing else."""
    gt, odom, F, observations, graph = built_scene
    assert len(graph.priors) == len(odom)
    tight, *weak = graph.priors
    assert tight.var == graph.index[0, 0]
    np.testing.assert_array_equal(tight.mean, np.eye(4))
    np.testing.assert_array_equal(tight.sigma, np.full(6, 1e-4))
    assert [p.var for p in weak] == [graph.index[i, 0] for i in range(1, len(odom))]
    for p in weak:
        np.testing.assert_allclose(p.mean, graph.variables[p.var].mean)
        np.testing.assert_array_equal(p.sigma, np.full(6, 10.0))


def test_build_rejects_bad_input():
    gt, odom, F, observations = shared_frame_scene()
    with pytest.raises(ValueError):
        build(odom, observations, F[:-1])                     # one frame missing
    with pytest.raises(ValueError):
        build(odom, observations, [F[0], None] + F[2:])       # rover not placed by Phase A
    frames = np.array([0, 12, len(odom[0])])                  # last keyframe beyond the odometry
    with pytest.raises(ValueError):
        P.build_pose_graph_from(odom, [], [O_J] * len(odom), [K] * len(odom), frames, F, {})


def test_build_linearize_at_truth(built_scene):
    """At the true poses nothing pulls (all eta ~ 0), messages are reset, belief = prior, Lam symmetric PSD."""
    gt, odom, F, observations, graph = built_scene
    for fn in graph.factors:                                  # leftovers that linearize must clear
        fn.msg_to_a = fn.msg_to_b = fn.inbox_a = fn.inbox_b = random_gaussian6()
    P.linearize(graph)
    for v in graph.variables:
        np.testing.assert_array_equal(v.belief.eta, v.prior.eta)
        np.testing.assert_array_equal(v.belief.Lam, v.prior.Lam)
    for fn in graph.factors:
        for g in (fn.msg_to_a, fn.msg_to_b, fn.inbox_a, fn.inbox_b):
            assert not g.eta.any() and not g.Lam.any()
        scale = np.abs(fn.linear.Lam).max()
        np.testing.assert_allclose(fn.linear.eta, 0.0, atol=1e-6 * np.sqrt(scale))
        np.testing.assert_allclose(fn.linear.Lam, fn.linear.Lam.T, atol=1e-9 * scale)
        assert np.linalg.eigvalsh(fn.linear.Lam).min() > -1e-6 * scale
    fn = graph.factors[graph.chains[1][3]]                    # an odometry node equals its factor alone
    (factor, _), = fn.measurements
    eta, Lam = factor.linearize(graph.variables[fn.a].mean, graph.variables[fn.b].mean)
    np.testing.assert_allclose(fn.linear.eta, eta, atol=1e-9)
    np.testing.assert_allclose(fn.linear.Lam, 0.5 * (Lam + Lam.T), rtol=1e-9)


def random_gaussian6(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(6, 6))
    return Gaussian(rng.normal(size=6), A @ A.T)


def test_build_gauss_newton_reaches_truth():
    """The graph is well-posed and means the right thing: started from wrong rover frames, a few dense
    Gauss-Newton steps on the linearized graph reach the true poses. Odometry alone cannot do that
    (it only fixes poses within a rover), so this checks that sightings tie the rovers together."""
    gt, odom, F_true, observations = shared_frame_scene()
    rng = np.random.default_rng(3)
    # frame errors of the size Phase A leaves (~0.5 deg, ~5 cm). Much larger ones (3 deg, 20 cm) make
    # undamped Gauss-Newton diverge on this scene: the reason C1 starts from Phase A's frames.
    F_wrong = [F_true[0]] + [Fi @ exp(np.r_[rng.normal(0, 0.01, 3), rng.normal(0, 0.05, 3)])
               for Fi in F_true[1:]]                                   # rover 0 stays the gauge
    graph = build(odom, observations, F_wrong)

    def worst_error():
        return max(np.abs(log(inv(gt[v.rover][v.frame]) @ v.mean)).max() for v in graph.variables)

    assert worst_error() > 0.01
    for _ in range(6):
        P.linearize(graph)
        eta, Lam = joint_information(graph)
        assert np.linalg.eigvalsh(Lam).min() > 0                          # every direction constrained
        delta = np.linalg.solve(Lam, eta)
        for v_id, v in enumerate(graph.variables):
            v.mean = v.mean @ exp(delta[6 * v_id:6 * v_id + 6])
    # weak priors (10 m / 10 rad) sit at the wrong frames and pull a little; sightings dominate
    assert worst_error() < 1e-6


@needs_run
def test_build_recorded_run_structure():
    """Recorded run (GT base poses as stand-in odometry): sizes add up and sightings connect every rover to rover 0."""
    base = read_base_poses(RUN, N_ROVERS)
    odom = [np.einsum("ij,njk->nik", inv(b[0]), b) for b in base]
    frames = P.keyframe_grid(len(base[0]), keyframe_step(1.0, 12.5))
    observations = read_observations(RUN, every_s=1.0, fps=12.5)
    graph = P.build_pose_graph_from(odom, observations, [O_J] * N_ROVERS, [K] * N_ROVERS, frames,
                                    [np.eye(4)] * N_ROVERS, {})
    assert len(graph.variables) == N_ROVERS * len(frames)
    assert sum(fn.kind == "odom" for fn in graph.factors) == N_ROVERS * (len(frames) - 1)
    assert sum(len(fn.measurements) for fn in graph.factors if fn.kind == "obs") == len(observations)

    linked = {0}                                              # rover graph via sighting nodes
    edges = {(graph.variables[fn.a].rover, graph.variables[fn.b].rover)
             for fn in graph.factors if fn.kind == "obs"}
    changed = True
    while changed:
        changed = False
        for i, j in edges:
            if (i in linked) != (j in linked):
                linked |= {i, j}
                changed = True
    assert linked == set(range(N_ROVERS)), f"rovers {set(range(N_ROVERS)) - linked} never sighted"


# ====================================================================== loop (Step 5)
#   python3 -m pytest gbp/tests/test_gbp_poses.py -q -k loop
#   guide: docs/coding_guide_c1_step5_gbp_loop.md

from gbp.gbp import Comm, factor_message  # noqa: E402


def chain_graph(seed=5):
    """One rover, no sightings: a pure odometry chain (a tree) with the tight prior on x_{0,0}.

    Means k >= 1 are moved off the truth so the linearized system has a non-zero solution.
    """
    gt, odom, F, _ = shared_frame_scene()
    graph = build(odom[:1], [], F[:1], DRIFT)
    rng = np.random.default_rng(seed)
    for v in graph.variables[1:]:
        v.mean = v.mean @ exp(np.r_[rng.normal(0, 0.005, 3), rng.normal(0, 0.02, 3)])
    return gt, graph


def small_shared_frame_scene(n_rovers=3, n_frames=96):
    """shared_frame_scene, smaller: 3 rovers x 8 keyframes. Flooding on the loopy graph needs hundreds
    of iterations per Gauss-Newton step (about 1000 on the default 4 x 17 scene), so keep it small."""
    gt_world, odom, _ = synthetic_scene(n_rovers=n_rovers, n_frames=n_frames)
    to_shared = inv(gt_world[0][0])
    gt = [np.einsum("ij,njk->nik", to_shared, g) for g in gt_world]
    return gt, odom, [g[0] for g in gt], synthetic_observations(gt)


def wrong_frames_graph(seed=3):
    """Rovers with sightings (loopy), frames off by ~0.5 deg / 5 cm as Phase A leaves them."""
    gt, odom, F_true, observations = small_shared_frame_scene()
    rng = np.random.default_rng(seed)
    F_wrong = [F_true[0]] + [Fi @ exp(np.r_[rng.normal(0, 0.01, 3), rng.normal(0, 0.05, 3)])
               for Fi in F_true[1:]]
    return gt, build(odom, observations, F_wrong)


def worst_pose_error(gt, graph):
    return max(np.abs(log(inv(gt[v.rover][v.frame]) @ v.mean)).max() for v in graph.variables)


def inner_loop(graph, tol=1e-12, max_iter=5000):
    """Flooding until the beliefs stop changing; returns the number of iterations used."""
    for n in range(1, max_iter + 1):
        if P.iterate(graph) < tol:
            return n
    raise AssertionError(f"inner loop did not converge in {max_iter} iterations")


def random_spd_gaussian(seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(6, 6))
    return Gaussian(rng.normal(size=6), A @ A.T + 6 * np.eye(6))


def assert_gaussian_equal(g, h, **tol):
    np.testing.assert_allclose(g.eta, h.eta, **tol)
    np.testing.assert_allclose(g.Lam, h.Lam, **tol)


def test_loop_is_informative():
    """Only a positive definite precision counts; round-off around zero must not (matrix_rank would accept it)."""
    assert not P.is_informative(Gaussian.zeros(6))
    assert not P.is_informative(Gaussian(np.zeros(6), np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])))   # rank 5
    noise = np.diag([1e-9, 1e-9, 1e-9, 1e-9, 1e-9, -1e-12])                                      # round-off
    assert not P.is_informative(Gaussian(np.zeros(6), noise))
    assert P.is_informative(random_spd_gaussian(0))


def test_loop_variable_messages_cross_link_only():
    """inbox = belief - message; only sighting nodes' inbox_b (b -> a) goes through Comm, nothing local does."""
    _, graph = wrong_frames_graph()
    P.linearize(graph)
    for v_id, v in enumerate(graph.variables):                # informative beliefs everywhere
        v.belief = random_spd_gaussian(v_id)
    for fid, fn in enumerate(graph.factors):                  # non-zero old messages, to see the subtraction
        fn.msg_to_a, fn.msg_to_b = random_gaussian6(2 * fid), random_gaussian6(2 * fid + 1)
    V = graph.variables
    n_obs = sum(fn.kind == "obs" for fn in graph.factors)
    assert n_obs > 0

    comm = Comm(drop_prob=1.0)                                # every radio message is lost
    P.send_variable_messages(graph, comm)
    for fn in graph.factors:
        assert_gaussian_equal(fn.inbox_a, V[fn.a].belief - fn.msg_to_a, atol=1e-12)
        if fn.kind == "odom":
            assert_gaussian_equal(fn.inbox_b, V[fn.b].belief - fn.msg_to_b, atol=1e-12)
        else:
            assert not fn.inbox_b.eta.any() and not fn.inbox_b.Lam.any()     # dropped: unchanged
    assert comm.dropped == n_obs and sum(comm.sent.values()) == 0

    comm = Comm(drop_prob=0.0)
    P.send_variable_messages(graph, comm)
    assert sum(comm.sent.values()) == n_obs
    for fn in graph.factors:
        assert_gaussian_equal(fn.inbox_b, V[fn.b].belief - fn.msg_to_b, atol=1e-12)
        if fn.kind == "obs":                                  # sent by b's rover, to a's rover (the owner)
            assert comm.sent[V[fn.b].rover, V[fn.a].rover] > 0


def test_loop_factor_messages_skip_empty_inbox():
    """Right after linearize only the first poses (priors) carry information: exactly the messages
    leaving them are computed (and equal factor_message), every other message stays exactly zero."""
    _, graph = wrong_frames_graph()
    P.linearize(graph)
    P.send_variable_messages(graph)
    P.send_factor_messages(graph)
    V = graph.variables
    n_computed = 0
    for fn in graph.factors:
        for msg, source, to_first in ((fn.msg_to_a, fn.b, True), (fn.msg_to_b, fn.a, False)):
            if V[source].prior.Lam.any():
                expected = factor_message(fn.linear, V[source].prior, to_first=to_first)
                assert_gaussian_equal(msg, expected, rtol=1e-9, atol=1e-9)
                n_computed += 1
            else:
                assert not msg.eta.any() and not msg.Lam.any()
    assert n_computed > 0


def test_loop_beliefs_report_singular_until_informed():
    """On a chain, information moves one hop per iteration: update_beliefs reports inf until the last
    pose is informed (K-1 iterations), then finite changes; each belief is prior + its incoming messages."""
    _, graph = chain_graph()
    K_ = len(graph.variables)
    P.linearize(graph)
    changes = [P.iterate(graph) for _ in range(K_ + 2)]
    assert all(c == np.inf for c in changes[:K_ - 1]), changes
    assert all(np.isfinite(c) for c in changes[K_ - 1:]), changes
    for v_id, v in enumerate(graph.variables):
        expected = v.prior.copy()
        for fid in v.factor_ids:
            expected = expected + P.message_to(graph.factors[fid], v_id)
        assert_gaussian_equal(v.belief, expected, atol=1e-12)


def test_loop_inner_matches_joint_solve():
    """(a) Chain = tree: GBP beliefs equal the exact marginals, means and covariances.
    (b) Sightings make the graph loopy: the means are still exact (covariances are not, not checked)."""
    for make, check_cov in ((chain_graph, True), (wrong_frames_graph, False)):
        _, graph = make()
        P.linearize(graph)
        inner_loop(graph)
        eta, Lam = joint_information(graph)
        mu = np.linalg.solve(Lam, eta)
        cov = np.linalg.inv(Lam) if check_cov else None
        for v_id, v in enumerate(graph.variables):
            s = slice(6 * v_id, 6 * v_id + 6)
            np.testing.assert_allclose(v.belief.mean(), mu[s], atol=1e-9, err_msg=f"{make.__name__} var {v_id}")
            if check_cov:
                np.testing.assert_allclose(v.belief.cov(), cov[s, s], rtol=1e-6, atol=1e-14)


def test_loop_run_gbp_reaches_truth():
    """Relinearization + message passing reach the true poses, also with stale messages from a lossy
    radio; update_means refuses to step while a belief is not informative and leaves the graph unchanged."""
    gt, graph = wrong_frames_graph()
    assert worst_pose_error(gt, graph) > 0.01
    history, iterations = [], []
    means = P.run_gbp(graph, history=history, iterations=iterations)
    assert worst_pose_error(gt, graph) < 1e-6
    assert len(means) == len(graph.variables)
    assert len(iterations) == len(history) > 0 and all(n >= 1 for n in iterations)

    gt, graph = wrong_frames_graph()
    comm = Comm(drop_prob=0.3, seed=0)
    P.run_gbp(graph, comm=comm)
    assert worst_pose_error(gt, graph) < 1e-6
    assert comm.dropped > 0

    _, graph = chain_graph()
    P.linearize(graph)                                        # beliefs = priors: only x_{0,0} informative
    before = [v.mean.copy() for v in graph.variables]
    with pytest.raises(RuntimeError):
        P.update_means(graph)
    for v, m in zip(graph.variables, before):
        np.testing.assert_array_equal(v.mean, m)


# ====================================================================== sweep (Step 8, C1b)
#   python3 -m pytest gbp/tests/test_gbp_poses.py -q -k sweep

def sweep_inner_loop(graph, tol=1e-12, max_rounds=2000):
    """Sweep rounds until the beliefs stop changing; returns the number of rounds used."""
    for n in range(1, max_rounds + 1):
        if P.sweep_round(graph) < tol:
            return n
    raise AssertionError(f"sweep rounds did not converge in {max_rounds}")


def test_sweep_chain_is_exact_in_one_round():
    """A chain is a tree: one forward + backward sweep gives the exact marginals (means and covariances)
    at once, where flooding needs K-1 iterations just to inform the last pose."""
    _, graph = chain_graph()
    P.linearize(graph)
    change = P.sweep_round(graph)
    assert change == np.inf                                   # beliefs were singular before the round
    eta, Lam = joint_information(graph)
    mu, cov = np.linalg.solve(Lam, eta), np.linalg.inv(Lam)
    for v_id, v in enumerate(graph.variables):
        s = slice(6 * v_id, 6 * v_id + 6)
        np.testing.assert_allclose(v.belief.mean(), mu[s], atol=1e-9)
        np.testing.assert_allclose(v.belief.cov(), cov[s, s], rtol=1e-6, atol=1e-14)
    assert P.sweep_round(graph) < 1e-9                        # nothing left to change


def test_sweep_loopy_matches_joint_solve_and_flooding():
    """With sightings (loopy) the sweep schedule reaches the same means as the joint solve (= the
    flooding fixed point), in far fewer rounds than flooding needs iterations; every belief is
    prior + its messages afterwards."""
    _, g_sweep = wrong_frames_graph()
    _, g_flood = wrong_frames_graph()
    P.linearize(g_sweep)
    P.linearize(g_flood)
    rounds = sweep_inner_loop(g_sweep)
    iterations = inner_loop(g_flood)
    assert rounds < iterations, (rounds, iterations)

    eta, Lam = joint_information(g_sweep)
    mu = np.linalg.solve(Lam, eta)
    for v_id, (v, w) in enumerate(zip(g_sweep.variables, g_flood.variables)):
        s = slice(6 * v_id, 6 * v_id + 6)
        np.testing.assert_allclose(v.belief.mean(), mu[s], atol=1e-9)
        np.testing.assert_allclose(v.belief.mean(), w.belief.mean(), atol=1e-9)
        expected = v.prior.copy()
        for fid in v.factor_ids:
            expected = expected + P.message_to(g_sweep.factors[fid], v_id)
        assert_gaussian_equal(v.belief, expected, atol=1e-9)


def test_sweep_run_gbp_reaches_truth():
    """run_gbp(schedule="sweep") reaches the true poses, also over a lossy radio; only sighting messages
    use the radio; an unknown schedule is refused."""
    gt, graph = wrong_frames_graph()
    iterations = []
    P.run_gbp(graph, schedule="sweep", iterations=iterations)
    assert worst_pose_error(gt, graph) < 1e-6
    assert all(n >= 1 for n in iterations)

    gt, graph = wrong_frames_graph()
    comm = Comm(drop_prob=0.3, seed=0)
    P.run_gbp(graph, schedule="sweep", comm=comm)
    assert worst_pose_error(gt, graph) < 1e-6
    assert comm.dropped > 0
    rovers = {(graph.variables[fn.a].rover, graph.variables[fn.b].rover) for fn in graph.factors
              if fn.kind == "obs"}
    for src, dst in comm.sent:                                # radio traffic only between sighting pairs
        assert (min(src, dst), max(src, dst)) in rovers

    with pytest.raises(ValueError):
        P.run_gbp(graph, schedule="bogus")


# ====================================================================== bias (N4: yaw-bias variable per rover)
#   python3 -m pytest gbp/tests/test_gbp_poses.py -q -k bias
#   guide: docs/coding_guide_n4_bias_variable.md, Steps 2, 4, 5

from cslam_bridge.odometry import drifted_odometry  # noqa: E402
from gbp.factors import BiasedOdometryFactor  # noqa: E402

BIAS_DEG = (1.0, -0.5, 0.5)                     # different per rover, so the biases are observable
BIAS_DRIFT = {"trans_sigma": 0.01, "yaw_sigma_deg_per_m": 0.5}   # the random part the factors model
BIAS_PRIOR = np.deg2rad(2.0)                    # rad/m, wide enough not to pull the estimates


def biased_scene(bias_deg=BIAS_DEG, seed=20):
    """Small synthetic scene (3 rovers x 8 keyframes) whose odometry has a different yaw bias per rover,
    with the graph built with bias_mode="variable". Returns (gt, graph, true biases in rad/m)."""
    gt, _, F, observations = small_shared_frame_scene(n_rovers=len(bias_deg))
    odom = [drifted_odometry(g, yaw_bias_deg_per_m=bd, seed=seed + i, **BIAS_DRIFT)
            for i, (g, bd) in enumerate(zip(gt, bias_deg))]
    graph = build(odom, observations, F, BIAS_DRIFT, bias_mode="variable", bias_prior_sigma=BIAS_PRIOR)
    return gt, graph, np.deg2rad(np.array(bias_deg))


def test_bias_build_structure():
    """One bias per rover; every odometry node is (x_a, x_b, beta_rover) with the random-part covariance;
    sighting nodes have no bias; each bias knows exactly its rover's chain."""
    _, graph, _ = biased_scene()
    assert [bv.rover for bv in graph.biases] == list(range(len(BIAS_DEG)))
    for i, bv in enumerate(graph.biases):
        assert bv.factor_ids == graph.chains[i]
        assert bv.mean == 0.0 and np.isclose(bv.prior_sigma, BIAS_PRIOR)
    for fn in graph.factors:
        if fn.kind == "odom":
            (f, swapped), = fn.measurements
            assert isinstance(f, BiasedOdometryFactor) and not swapped
            assert fn.c == graph.variables[fn.a].rover == graph.variables[fn.b].rover
            assert f.b.shape == (6,) and np.abs(f.b).max() > 0
        else:
            assert fn.c is None
    # the covariance is the "ignore" one (random part only)
    gt, _, F, observations = small_shared_frame_scene(n_rovers=len(BIAS_DEG))
    odom = [drifted_odometry(g, yaw_bias_deg_per_m=bd, seed=20 + i, **BIAS_DRIFT)
            for i, (g, bd) in enumerate(zip(gt, BIAS_DEG))]
    ignore = build(odom, observations, F, BIAS_DRIFT, bias_mode="ignore")
    for fn, fi in zip(graph.factors, ignore.factors):
        if fn.kind == "odom":
            np.testing.assert_allclose(fn.measurements[0][0].cov, fi.measurements[0][0].cov)


def test_bias_linearize_dimensions():
    """After linearize: odometry nodes 13-D, sighting nodes 12-D; bias prior w = 1/σ² centred on the mean;
    bias messages reset."""
    _, graph, _ = biased_scene()
    for fn in graph.factors:
        fn.msg_to_c = Gaussian(np.ones(1), np.ones((1, 1)))
    P.linearize(graph)
    for fn in graph.factors:
        n = 13 if fn.kind == "odom" else 12
        assert fn.linear.eta.shape == (n,) and fn.linear.Lam.shape == (n, n)
        assert not fn.msg_to_c.Lam.any() and not fn.inbox_c.Lam.any()
    for bv in graph.biases:
        np.testing.assert_allclose(bv.prior.Lam, [[1 / BIAS_PRIOR ** 2]])
        np.testing.assert_allclose(bv.prior.eta, [0.0])
        np.testing.assert_allclose(bv.belief.Lam, bv.prior.Lam)


def test_bias_node_message_is_the_marginal():
    """node_message = marginal of (linear + incoming) on the kept block, computed by full inversion;
    on a 12-D node it is gbp.gbp.factor_message."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(13, 13))
    linear = Gaussian(rng.normal(size=13), A @ A.T + 13 * np.eye(13))
    in_a, in_b = random_spd_gaussian(1), random_spd_gaussian(2)
    in_c = Gaussian(rng.normal(size=1), np.array([[3.0]]))
    blocks = {"a": (P.A_IDX, in_a), "b": (P.B_IDX, in_b), "c": (P.C_IDX, in_c)}
    for keep in ("a", "b", "c"):
        incoming = [blk for name, blk in blocks.items() if name != keep]
        msg = P.node_message(linear, incoming, blocks[keep][0])
        g = linear.copy()
        for idx, m in incoming:
            g.eta[idx] += m.eta
            g.Lam[np.ix_(idx, idx)] += m.Lam
        cov = np.linalg.inv(g.Lam)
        mu = cov @ g.eta
        k = blocks[keep][0]
        expected_Lam = np.linalg.inv(cov[np.ix_(k, k)])
        np.testing.assert_allclose(msg.Lam, expected_Lam, rtol=1e-8)
        np.testing.assert_allclose(msg.eta, expected_Lam @ mu[k], rtol=1e-8)

    lin12 = Gaussian(linear.eta[:12].copy(), linear.Lam[:12, :12].copy())
    assert_gaussian_equal(P.node_message(lin12, [(P.A_IDX, in_a)], P.B_IDX),
                          factor_message(lin12, incoming=in_a, to_first=False), atol=1e-9)


def joint_solution(graph):
    """Solve of the linearized joint system (poses then biases), via gbp.reference."""
    from gbp.reference import joint_system_sparse
    from scipy.sparse.linalg import spsolve
    eta, Lam = joint_system_sparse(graph)
    return spsolve(Lam.tocsc(), eta)


def test_bias_sweep_matches_joint_solve():
    """The sweep schedule with bias nodes reaches the exact joint solution (poses and biases)."""
    _, graph, _ = biased_scene()
    P.linearize(graph)
    mu = joint_solution(graph)
    sweep_inner_loop(graph, tol=1e-12, max_rounds=5000)
    n = 6 * len(graph.variables)
    for v_id, v in enumerate(graph.variables):
        np.testing.assert_allclose(v.belief.mean(), mu[6 * v_id:6 * v_id + 6], atol=1e-8)
    for i, bv in enumerate(graph.biases):
        np.testing.assert_allclose(bv.belief.mean()[0], mu[n + i], atol=1e-9)


def test_bias_local_chain_equals_sweep():
    """Without biases, the exact local solve of a chain gives the sweep's beliefs (means and covariances)."""
    _, g_local = chain_graph()
    _, g_sweep = chain_graph()
    P.linearize(g_local)
    P.linearize(g_sweep)
    P.local_round(g_local)
    P.sweep_round(g_sweep)
    for v, w in zip(g_local.variables, g_sweep.variables):
        np.testing.assert_allclose(v.belief.mean(), w.belief.mean(), atol=1e-9)
        np.testing.assert_allclose(v.belief.cov(), w.belief.cov(), rtol=1e-6, atol=1e-14)


def test_bias_local_matches_joint_solve():
    """The local schedule (exact per rover, GBP between rovers) reaches the exact joint solution."""
    _, graph, _ = biased_scene()
    P.linearize(graph)
    mu = joint_solution(graph)
    for _ in range(2000):
        if P.local_round(graph) < 1e-12:
            break
    else:
        raise AssertionError("local rounds did not converge")
    n = 6 * len(graph.variables)
    for v_id, v in enumerate(graph.variables):
        np.testing.assert_allclose(v.belief.mean(), mu[6 * v_id:6 * v_id + 6], atol=1e-8)
    for i, bv in enumerate(graph.biases):
        np.testing.assert_allclose(bv.belief.mean()[0], mu[n + i], atol=1e-9)


@pytest.mark.parametrize("schedule", ["local", "sweep"])
def test_bias_run_gbp_matches_reference(schedule):
    """run_gbp with biases = gauss_newton_reference (poses and biases); flooding is refused."""
    from gbp.reference import gauss_newton_reference
    _, graph, _ = biased_scene()
    out = {}
    X_ref, _ = gauss_newton_reference(graph, biases_out=out)
    X = P.run_gbp(graph, schedule=schedule, tol=1e-12)
    for a, b in zip(X, X_ref):
        assert np.abs(log(inv(b) @ a)).max() < 1e-6
    np.testing.assert_allclose([bv.mean for bv in graph.biases], out["mean"], atol=1e-7)
    with pytest.raises(ValueError):
        P.run_gbp(biased_scene()[1], schedule="flood")


# ====================================================================== N5: weighted cross-rover information

def converged_local(graph, tol=1e-12, max_rounds=3000, **kw):
    for _ in range(max_rounds):
        if P.local_round(graph, **kw) < tol:
            return graph
    raise AssertionError("local rounds did not converge")


def test_n5_alpha_one_equals_plain_local():
    """cov_method alpha with α = 1 gives the plain local schedule's beliefs."""
    _, g1, _ = biased_scene()
    _, g2, _ = biased_scene()
    P.linearize(g1)
    P.linearize(g2)
    converged_local(g1)
    converged_local(g2, cov_method="alpha", alpha=1.0)
    assert g1.cross_weight is None
    for v1, v2 in zip(g1.variables, g2.variables):
        np.testing.assert_allclose(v1.belief.Lam, v2.belief.Lam, rtol=1e-9, atol=1e-6)
        np.testing.assert_allclose(v1.belief.mean(), v2.belief.mean(), atol=1e-10)


def test_n5_alpha_below_one_inflates_every_covariance():
    """α < 1 makes every pose covariance larger (Loewner order) than plain GBP's."""
    _, g1, _ = biased_scene()
    _, g2, _ = biased_scene()
    P.linearize(g1)
    P.linearize(g2)
    converged_local(g1)
    converged_local(g2, cov_method="alpha", alpha=0.5)
    assert g2.cross_weight == [0.5] * len(g2.chains)
    for v1, v2 in zip(g1.variables, g2.variables):
        diff = v2.belief.cov() - v1.belief.cov()
        assert np.linalg.eigvalsh(0.5 * (diff + diff.T)).min() > -1e-12


def test_n5_degree_weights():
    """degree: α_r = 1 / number of neighbouring rovers (3 rovers, all linked: 1/2)."""
    _, graph, _ = biased_scene()
    neigh = P.rover_neighbours(graph)
    assert all(len(n) == 2 for n in neigh), neigh
    assert P.rover_alphas(graph, "degree") == [0.5, 0.5, 0.5]
    assert P.rover_alphas(graph, "none") == [1.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        P.rover_alphas(graph, "bogus")


def test_n5_ci_weight():
    """ci_weight: no foreign information → 1; overwhelming foreign information → small ω; interior
    optimum of log det."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    own = A @ A.T + 6 * np.eye(6)
    assert P.ci_weight(own, np.zeros((6, 6))) == 1.0
    assert P.ci_weight(own, 1e6 * own) < 0.01
    foreign = np.diag([1e3, 1e3, 1e3, 0, 0, 0])
    w = P.ci_weight(own, foreign)
    f = lambda x: np.linalg.slogdet(x * own + (1 - x) * foreign)[1]   # noqa: E731
    assert f(w) >= max(f(w - 1e-3), f(w + 1e-3)) - 1e-9 and 0 < w < 1
