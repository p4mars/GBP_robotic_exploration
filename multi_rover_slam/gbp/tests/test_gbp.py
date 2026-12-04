"""Tests for gbp.gbp: Gaussian belief propagation over the rover frames F_i.

Implement gbp.py section by section in the order of this file; each section's tests run on their
own with ``-k`` (the section headers below give the command). Everything except the last section
uses the synthetic scene from test_gbp_init.py, so no recorded run is needed.

    python3 -m pytest multi_rover_slam/gbp/tests/test_gbp.py -q -k <section>

Design note: observations are grouped into one factor node per (observer i, target j) pair.
They all connect the same two variables, so summing them is exact; keeping them as separate GBP
factors would make ~100 parallel loops that converge very slowly and double-count information.

``gbp.gbp`` is imported as a module (``G``) instead of ``from gbp.gbp import ...`` so that a
section's tests run as soon as its functions exist, even while later ones are still missing.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # multi_rover_slam/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/ (shared synthetic scene)

from gbp import gbp as G  # noqa: E402
from gbp.factors import PriorFactor  # noqa: E402
from gbp.lie import exp  # noqa: E402
from test_gbp_init import RUN_DIR, frame_errors, synthetic_factors, synthetic_scene  # noqa: E402

SIGMA = np.array([2.0, 2.0, 0.05])     # realistic [px, px, m]; GBP needs sane precisions, not 1e-3


# ====================================================================== helpers

def random_spd(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Random symmetric positive definite (dim, dim) matrix."""
    A = rng.normal(size=(dim, dim))
    return A @ A.T + dim * np.eye(dim)


def random_gaussian(dim: int, seed: int = 0) -> "G.Gaussian":
    rng = np.random.default_rng(seed)
    return G.Gaussian(rng.normal(size=dim), random_spd(dim, rng))


def rank3_factor(seed: int = 0) -> "G.Gaussian":
    """Information form J^T W J of one (u, v, range) measurement over 12 numbers: rank 3, like an ObservationFactor."""
    rng = np.random.default_rng(seed)
    J = rng.normal(size=(3, 12))
    W = np.diag(1.0 / SIGMA**2)
    r0 = rng.normal(size=3)
    return G.Gaussian(-J.T @ W @ r0, J.T @ W @ J)


def realistic(factors):
    """Same (exact or noisy) measurements, but with SIGMA as their stated uncertainty."""
    return [replace(f, sigma=SIGMA.copy()) for f in factors]


def make_priors(F_ref):
    """Tight prior on rover 0 (fixes the shared frame), weak priors (10 rad / 10 m) on the others.

    Centred on F_ref; the weak ones only keep every belief invertible.
    """
    priors = [PriorFactor(0, F_ref[0].copy(), np.full(6, 1e-3))]
    priors += [PriorFactor(k, F_ref[k].copy(), np.full(6, 10.0)) for k in range(1, len(F_ref))]
    return priors


def perturb(F, rot_sigma=0.05, trans_sigma=0.2, seed=1):
    """Move every frame except rover 0 by a random rotation [rad] and translation [m]."""
    rng = np.random.default_rng(seed)
    out = [F[0].copy()]
    for T in F[1:]:
        out.append(T @ exp(np.concatenate([rng.normal(0, rot_sigma, 3), rng.normal(0, trans_sigma, 3)])))
    return out


def block(k: int) -> slice:
    """Rows/columns of rover k in the stacked 6n system."""
    return slice(6 * k, 6 * k + 6)


def converge(graph, damping=0.0, max_iter=3000, tol=1e-10, comm=None) -> int:
    """Iterate linear GBP until the beliefs stop moving; returns the number of iterations used."""
    for n in range(1, max_iter + 1):
        if G.iterate(graph, damping, comm) < tol:
            return n
    return max_iter


@pytest.fixture(scope="module")
def scene():
    """3 rovers (one loop), 40 frames: (gt, odom, F_true) as in test_gbp_init.synthetic_scene."""
    return synthetic_scene(n_rovers=3, n_frames=40)


@pytest.fixture(scope="module")
def exact_factors(scene):
    gt, odom, F_true = scene
    return realistic(synthetic_factors(gt, odom, F_true))


@pytest.fixture(scope="module")
def noisy_factors(scene):
    gt, odom, F_true = scene
    return realistic(synthetic_factors(gt, odom, F_true, sigma_px=2.0, sigma_r=0.05, seed=3))


# ====================================================================== 1. Gaussian   (-k gaussian)

def test_gaussian_zeros():
    g = G.Gaussian.zeros(6)
    assert g.eta.shape == (6,) and g.Lam.shape == (6, 6)
    assert not g.eta.any() and not g.Lam.any()


def test_gaussian_zeros_are_independent_objects():
    a, b = G.Gaussian.zeros(6), G.Gaussian.zeros(6)
    a.eta[0] = 1.0
    assert b.eta[0] == 0.0


def test_gaussian_add_and_sub():
    a, b = random_gaussian(6, 0), random_gaussian(6, 1)
    s = a + b
    np.testing.assert_allclose(s.eta, a.eta + b.eta)
    np.testing.assert_allclose(s.Lam, a.Lam + b.Lam)
    d = s - b
    np.testing.assert_allclose(d.eta, a.eta)
    np.testing.assert_allclose(d.Lam, a.Lam)


def test_gaussian_add_does_not_modify_inputs():
    a, b = random_gaussian(6, 0), random_gaussian(6, 1)
    a_eta, a_Lam = a.eta.copy(), a.Lam.copy()
    _ = a + b
    _ = a - b
    np.testing.assert_array_equal(a.eta, a_eta)
    np.testing.assert_array_equal(a.Lam, a_Lam)


def test_gaussian_mean_and_cov_from_moment_form():
    rng = np.random.default_rng(2)
    mu, S = rng.normal(size=6), random_spd(6, rng)
    Lam = np.linalg.inv(S)
    g = G.Gaussian(Lam @ mu, Lam)
    np.testing.assert_allclose(g.mean(), mu, atol=1e-10)
    np.testing.assert_allclose(g.cov(), S, atol=1e-10)


def test_gaussian_product_is_precision_weighted_average():
    """Two independent estimates of the same 6-vector: mean 0 with precision 1, mean 1 with precision 3."""
    a = G.Gaussian(np.zeros(6), np.eye(6))
    b = G.Gaussian(3.0 * np.ones(6), 3.0 * np.eye(6))
    np.testing.assert_allclose((a + b).mean(), 0.75 * np.ones(6))


def test_gaussian_copy_is_deep():
    a = random_gaussian(6)
    c = a.copy()
    c.eta[0] += 1.0
    c.Lam[0, 0] += 1.0
    assert c.eta[0] != a.eta[0] and c.Lam[0, 0] != a.Lam[0, 0]


# ====================================================================== 2. marginalize   (-k marginalize)

def test_marginalize_constants():
    assert G.FIRST == slice(0, 6)
    assert G.SECOND == slice(6, 12)


@pytest.mark.parametrize("keep", ["FIRST", "SECOND"])
def test_marginalize_matches_covariance_form(keep):
    """Marginal in covariance form = sub-block of the full covariance and mean."""
    g = random_gaussian(12, 4)
    S, mu = np.linalg.inv(g.Lam), np.linalg.solve(g.Lam, g.eta)
    s = getattr(G, keep)
    m = G.marginalize(g, s)
    assert m.eta.shape == (6,) and m.Lam.shape == (6, 6)
    np.testing.assert_allclose(m.cov(), S[s, s], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(m.mean(), mu[s], rtol=1e-6, atol=1e-9)


def test_marginalize_independent_blocks_is_the_block():
    rng = np.random.default_rng(5)
    A, B = random_spd(6, rng), random_spd(6, rng)
    Lam = np.zeros((12, 12))
    Lam[:6, :6], Lam[6:, 6:] = A, B
    eta = rng.normal(size=12)
    m = G.marginalize(G.Gaussian(eta, Lam), G.FIRST)
    np.testing.assert_allclose(m.Lam, A, atol=1e-6)
    np.testing.assert_allclose(m.eta, eta[:6], atol=1e-6)


def test_marginalize_result_is_symmetric():
    m = G.marginalize(random_gaussian(12, 6), G.SECOND)
    np.testing.assert_allclose(m.Lam, m.Lam.T, atol=1e-12)


def test_marginalize_does_not_modify_input():
    g = random_gaussian(12, 7)
    eta, Lam = g.eta.copy(), g.Lam.copy()
    G.marginalize(g, G.FIRST)
    np.testing.assert_array_equal(g.eta, eta)
    np.testing.assert_array_equal(g.Lam, Lam)


# ====================================================================== 3. factor_message   (-k factor_message)

def embed(g6, where: slice) -> "G.Gaussian":
    """A 6-d Gaussian placed into the `where` block of a 12-d one."""
    out = G.Gaussian.zeros(12)
    out.eta[where] = g6.eta
    out.Lam[where, where] = g6.Lam
    return out


@pytest.mark.parametrize("to_first", [True, False])
def test_factor_message_is_product_then_marginal(to_first):
    """Message to one variable = (factor x message from the other variable), other variable integrated out."""
    linear, incoming = rank3_factor(0), random_gaussian(6, 1)
    keep, other = (G.FIRST, G.SECOND) if to_first else (G.SECOND, G.FIRST)
    expected = G.marginalize(linear + embed(incoming, other), keep)
    m = G.factor_message(linear, incoming, to_first)
    np.testing.assert_allclose(m.eta, expected.eta, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(m.Lam, expected.Lam, rtol=1e-9, atol=1e-9)


def test_factor_message_does_not_modify_inputs():
    linear, incoming = rank3_factor(0), random_gaussian(6, 1)
    snapshot = (linear.eta.copy(), linear.Lam.copy(), incoming.eta.copy(), incoming.Lam.copy())
    G.factor_message(linear, incoming, True)
    for a, b in zip((linear.eta, linear.Lam, incoming.eta, incoming.Lam), snapshot):
        np.testing.assert_array_equal(a, b)


def test_factor_message_with_nearly_empty_incoming_is_finite():
    """Rank-3 factor, almost no knowledge about the other variable (first iteration): no NaN/inf."""
    weak = G.Gaussian(np.zeros(6), 1e-6 * np.eye(6))
    m = G.factor_message(rank3_factor(0), weak, True)
    assert np.isfinite(m.eta).all() and np.isfinite(m.Lam).all()
    np.testing.assert_allclose(m.Lam, m.Lam.T, atol=1e-6)


def test_factor_message_relative_factor_without_incoming_is_empty(scene, exact_factors):
    """A relative measurement alone says nothing about rover i: with no information about rover j,
    the message to i must be (numerically) zero. A single observation has a rank-3, singular
    Lam_jj; inverting it with a small regularizer (inv(Lam + 1e-9 I)) blows up rounding errors by
    ~1e9 here. Use a pseudo-inverse (np.linalg.pinv, hermitian=True) in marginalize."""
    _, _, F_true = scene
    f = exact_factors[0]
    eta, Lam = f.linearize(F_true[f.i], F_true[f.j])
    m = G.factor_message(G.Gaussian(eta, Lam), G.Gaussian.zeros(6), True)
    assert np.abs(m.Lam).max() < 1e-6 * np.abs(Lam).max()


def test_factor_message_certain_other_variable_gives_conditional():
    """If the other variable is known exactly (huge precision, mean 0), the message is the factor's own block."""
    linear = rank3_factor(2)
    certain = G.Gaussian(np.zeros(6), 1e9 * np.eye(6))
    m = G.factor_message(linear, certain, True)
    np.testing.assert_allclose(m.Lam, linear.Lam[:6, :6], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(m.eta, linear.eta[:6], rtol=1e-4, atol=1e-4)


# ====================================================================== 4. damp   (-k damp)

def test_damp_zero_returns_new():
    new, old = random_gaussian(6, 0), random_gaussian(6, 1)
    d = G.damp(new, old, 0.0)
    np.testing.assert_allclose(d.eta, new.eta)
    np.testing.assert_allclose(d.Lam, new.Lam)


def test_damp_one_returns_old():
    new, old = random_gaussian(6, 0), random_gaussian(6, 1)
    d = G.damp(new, old, 1.0)
    np.testing.assert_allclose(d.eta, old.eta)
    np.testing.assert_allclose(d.Lam, old.Lam)


def test_damp_half_is_average():
    new, old = random_gaussian(6, 0), random_gaussian(6, 1)
    d = G.damp(new, old, 0.5)
    np.testing.assert_allclose(d.eta, 0.5 * (new.eta + old.eta))
    np.testing.assert_allclose(d.Lam, 0.5 * (new.Lam + old.Lam))


# ====================================================================== 5. build_graph   (-k build_graph)

def test_build_graph_sizes(scene, exact_factors):
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    assert len(graph.variables) == len(F_true)
    assert len(graph.factors) == len({(f.i, f.j) for f in exact_factors})   # one node per ordered pair
    assert len(graph.priors) == len(F_true)


def test_build_graph_groups_observations_by_pair(scene, exact_factors):
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    assert sum(len(fn.observations) for fn in graph.factors) == len(exact_factors)
    for fn in graph.factors:
        assert fn.i != fn.j
        assert all((f.i, f.j) == (fn.i, fn.j) for f in fn.observations)
    assert len({(fn.i, fn.j) for fn in graph.factors}) == len(graph.factors)      # no duplicate pairs


def test_build_graph_adjacency(scene, exact_factors):
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    for k, fn in enumerate(graph.factors):
        assert k in graph.variables[fn.i].factor_ids
        assert k in graph.variables[fn.j].factor_ids
    assert sum(len(v.factor_ids) for v in graph.variables) == 2 * len(graph.factors)


def test_build_graph_copies_initial_means(scene, exact_factors):
    _, _, F_true = scene
    F_init = [T.copy() for T in F_true]
    graph = G.build_graph(exact_factors, make_priors(F_true), F_init)
    F_init[1][0, 3] += 100.0
    np.testing.assert_array_equal(graph.variables[1].mean, F_true[1])


def test_build_graph_starts_with_zero_messages(scene, exact_factors):
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    for fn in graph.factors:
        for g in (fn.inbox_i, fn.inbox_j, fn.msg_to_i, fn.msg_to_j):
            assert g.eta.shape == (6,) and g.Lam.shape == (6, 6)
            assert not g.eta.any() and not g.Lam.any()


# ====================================================================== 6. linearize   (-k linearize)

def test_linearize_shapes_and_symmetry(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), perturb(F_true))
    G.linearize(graph)
    for fn in graph.factors:
        assert fn.linear.eta.shape == (12,) and fn.linear.Lam.shape == (12, 12)
        np.testing.assert_allclose(fn.linear.Lam, fn.linear.Lam.T, rtol=1e-9, atol=1e-6)
        assert np.linalg.eigvalsh(fn.linear.Lam).min() > -1e-6 * np.abs(fn.linear.Lam).max()


def test_linearize_at_truth_has_zero_eta(scene, exact_factors):
    """Exact data at the true frames: every residual is 0, so every eta = -J^T W r0 is 0."""
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    for fn in graph.factors:
        np.testing.assert_allclose(fn.linear.eta, 0.0, atol=1e-6)
    for v in graph.variables:
        np.testing.assert_allclose(v.prior.eta, 0.0, atol=1e-9)


def test_linearize_sums_observations_of_the_pair(scene, noisy_factors):
    _, _, F_true = scene
    F0 = perturb(F_true)
    graph = G.build_graph(noisy_factors, make_priors(F_true), F0)
    G.linearize(graph)
    fn = graph.factors[1]
    eta = sum(f.linearize(F0[fn.i], F0[fn.j])[0] for f in fn.observations)
    Lam = sum(f.linearize(F0[fn.i], F0[fn.j])[1] for f in fn.observations)
    np.testing.assert_allclose(fn.linear.eta, eta, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fn.linear.Lam, Lam, rtol=1e-9, atol=1e-9)


def test_linearize_resets_messages_and_beliefs(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    graph.factors[0].msg_to_i = random_gaussian(6)
    graph.factors[0].inbox_j = random_gaussian(6, 1)
    graph.variables[2].belief = random_gaussian(6, 2)
    G.linearize(graph)
    for fn in graph.factors:
        for g in (fn.inbox_i, fn.inbox_j, fn.msg_to_i, fn.msg_to_j):
            assert not g.eta.any() and not g.Lam.any()
    for v in graph.variables:
        np.testing.assert_array_equal(v.belief.eta, v.prior.eta)
        np.testing.assert_array_equal(v.belief.Lam, v.prior.Lam)
        assert v.belief is not v.prior                      # a copy: changing one must not change the other


def test_linearize_sums_several_priors_on_one_variable(scene, exact_factors):
    _, _, F_true = scene
    priors = make_priors(F_true) + [PriorFactor(0, F_true[0].copy(), np.full(6, 1e-3))]
    graph = G.build_graph(exact_factors, priors, F_true)
    G.linearize(graph)
    np.testing.assert_allclose(graph.variables[0].prior.Lam, 2e6 * np.eye(6))


def test_linearize_twice_gives_same_prior(scene, exact_factors):
    """Priors must be recomputed from scratch, not accumulated across calls."""
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    G.linearize(graph)
    np.testing.assert_allclose(graph.variables[0].prior.Lam, 1e6 * np.eye(6))


# ====================================================================== 7. joint_system   (-k joint_system)

def test_joint_system_shape(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    J = G.joint_system(graph)
    n = len(F_true)
    assert J.eta.shape == (6 * n,) and J.Lam.shape == (6 * n, 6 * n)


def test_joint_system_energy_equals_sum_of_factor_energies(scene, noisy_factors):
    """For any stacked step x: 1/2 x^T Lam x - eta^T x must equal the sum over all factors and priors."""
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), perturb(F_true))
    G.linearize(graph)
    J = G.joint_system(graph)
    x = np.random.default_rng(8).normal(size=J.eta.shape)

    def energy(g, v):
        return 0.5 * v @ g.Lam @ v - g.eta @ v

    expected = sum(energy(v.prior, x[block(k)]) for k, v in enumerate(graph.variables))
    for fn in graph.factors:
        xf = np.concatenate([x[block(fn.i)], x[block(fn.j)]])
        expected += energy(fn.linear, xf)
    assert energy(J, x) == pytest.approx(expected, rel=1e-9)


def test_joint_system_step_reduces_cost(scene, exact_factors):
    """One Gauss-Newton step (solve the joint system, apply it) must reduce the least-squares cost.

    (The frame error itself need not drop on the first step from 0.3 m / 3 deg off; the cost must.)
    """
    _, _, F_true = scene
    F0 = perturb(F_true)
    graph = G.build_graph(exact_factors, make_priors(F0), F0)
    G.linearize(graph)
    delta = G.joint_system(graph).mean()
    F1 = [F0[k] @ exp(delta[block(k)]) for k in range(len(F0))]

    def cost(F):
        return sum(float(((f.residual(F[f.i], F[f.j]) / f.sigma) ** 2).sum()) for f in exact_factors)

    assert cost(F1) < 0.5 * cost(F0)


# ====================================================================== 8. update_beliefs   (-k update_beliefs)

def test_update_beliefs_without_messages_equals_prior(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    G.update_beliefs(graph)
    for v in graph.variables:
        np.testing.assert_allclose(v.belief.eta, v.prior.eta)
        np.testing.assert_allclose(v.belief.Lam, v.prior.Lam)


def test_update_beliefs_adds_incoming_messages(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    fn = graph.factors[0]
    m_i, m_j = random_gaussian(6, 1), random_gaussian(6, 2)
    fn.msg_to_i, fn.msg_to_j = m_i, m_j
    G.update_beliefs(graph)
    i, j = fn.i, fn.j
    vi, vj = graph.variables[i], graph.variables[j]
    np.testing.assert_allclose(vi.belief.Lam, vi.prior.Lam + m_i.Lam)
    np.testing.assert_allclose(vj.belief.eta, vj.prior.eta + m_j.eta)
    other = next(k for k in range(len(graph.variables)) if k not in (i, j))
    np.testing.assert_allclose(graph.variables[other].belief.Lam, graph.variables[other].prior.Lam)


def test_update_beliefs_returns_mean_change(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), perturb(F_true))
    G.linearize(graph)
    G.update_beliefs(graph)
    graph.factors[0].msg_to_i = random_gaussian(6, 3)
    change = G.update_beliefs(graph)
    assert isinstance(change, float) and change > 0.0
    assert G.update_beliefs(graph) == 0.0               # nothing changed since the last call


# ====================================================================== 9. iterate   (-k iterate)

def test_iterate_single_factor_is_exact(scene, noisy_factors):
    """Only rover 0's observations of rover 1: one factor node, a tree. GBP gives the exact marginals
    (mean AND covariance) after a couple of iterations."""
    _, _, F_true = scene
    obs = [f for f in noisy_factors if (f.i, f.j) == (0, 1)]
    F0 = perturb(F_true[:2])
    graph = G.build_graph(obs, make_priors(F_true[:2]), F0)
    assert len(graph.factors) == 1
    G.linearize(graph)
    for _ in range(3):
        G.iterate(graph, damping=0.0)
    J = G.joint_system(graph)
    mu, S = J.mean(), J.cov()
    for k, v in enumerate(graph.variables):
        np.testing.assert_allclose(v.belief.mean(), mu[block(k)], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(v.belief.cov(), S[block(k), block(k)], rtol=1e-5, atol=1e-8)


def test_iterate_returns_float_and_settles(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), perturb(F_true))
    G.linearize(graph)
    first = G.iterate(graph)
    assert isinstance(first, float)
    for _ in range(300):
        last = G.iterate(graph)
    assert last < 1e-3 * first


def test_iterate_inbox_is_belief_minus_own_message(scene, noisy_factors):
    """The variable->factor message excludes what that factor itself said (no echo)."""
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), perturb(F_true))
    G.linearize(graph)
    for _ in range(5):
        G.iterate(graph)
    beliefs = [v.belief.copy() for v in graph.variables]
    old = [(fn.msg_to_i.copy(), fn.msg_to_j.copy()) for fn in graph.factors]
    G.iterate(graph)
    for fn, (to_i, to_j) in zip(graph.factors, old):
        np.testing.assert_allclose(fn.inbox_i.Lam, beliefs[fn.i].Lam - to_i.Lam, rtol=1e-9, atol=1e-6)
        np.testing.assert_allclose(fn.inbox_j.eta, beliefs[fn.j].eta - to_j.eta, rtol=1e-9, atol=1e-6)


def test_iterate_loopy_means_match_direct_solve(scene, noisy_factors):
    """3 rovers observing each other = a loop. Converged GBP means equal the joint solve."""
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), perturb(F_true))
    G.linearize(graph)
    n_iter = converge(graph)
    mu = G.joint_system(graph).mean()
    for k, v in enumerate(graph.variables):
        np.testing.assert_allclose(v.belief.mean(), mu[block(k)], atol=1e-6,
                                   err_msg=f"rover {k} after {n_iter} iterations")


def test_iterate_loopy_variances_are_overconfident(scene, noisy_factors):
    """Known GBP property: on loopy graphs the belief covariance is smaller than the true marginal.

    Not a bug to fix; it is the effect you will measure with NEES in the evaluation.
    """
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), perturb(F_true))
    G.linearize(graph)
    converge(graph)
    S = G.joint_system(graph).cov()
    for k, v in enumerate(graph.variables[1:], start=1):
        assert np.trace(v.belief.cov()) < np.trace(S[block(k), block(k)])


# ====================================================================== 10. update_means   (-k update_means)

def test_update_means_applies_belief_mean(scene, exact_factors):
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    delta = np.array([0.01, -0.02, 0.03, 0.1, 0.2, -0.3])
    graph.variables[2].belief = G.Gaussian(delta.copy(), np.eye(6))    # mean = delta
    step = G.update_means(graph)
    np.testing.assert_allclose(graph.variables[2].mean, F_true[2] @ exp(delta), atol=1e-12)
    assert step == pytest.approx(0.3)


def test_update_means_is_zero_at_truth(scene, exact_factors):
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    converge(graph)
    assert G.update_means(graph) < 1e-6


# ====================================================================== 11. run_gbp   (-k run_gbp)

def test_run_gbp_truth_is_fixed_point(scene, exact_factors):
    _, _, F_true = scene
    graph = G.build_graph(exact_factors, make_priors(F_true), F_true)
    F = G.run_gbp(graph)
    for trans, rot in frame_errors(F, F_true):
        assert trans < 1e-6 and rot < 1e-4


def test_run_gbp_recovers_truth_from_perturbed_start(scene, exact_factors):
    _, _, F_true = scene
    F0 = perturb(F_true)
    graph = G.build_graph(exact_factors, make_priors(F0), F0)    # weak priors sit at the (wrong) start
    F = G.run_gbp(graph)
    for trans, rot in frame_errors(F, F_true):
        assert trans < 1e-4 and rot < 1e-2


def test_run_gbp_matches_reference(scene, noisy_factors):
    """Same factors, same priors, same start: GBP must land where the centralized solver lands."""
    from gbp.reference import solve_reference   # imported here: a broken reference.py only fails this test

    _, _, F_true = scene
    F0 = perturb(F_true)
    priors = make_priors(F0)
    F_ref = solve_reference(noisy_factors, priors, F0)
    F_gbp = G.run_gbp(G.build_graph(noisy_factors, priors, F0))
    for trans, rot in frame_errors(F_gbp, F_ref):
        assert trans < 1e-4 and rot < 1e-2


def test_run_gbp_records_history(scene, noisy_factors):
    _, _, F_true = scene
    F0 = perturb(F_true)
    history = []
    F = G.run_gbp(G.build_graph(noisy_factors, make_priors(F0), F0), history=history)
    assert 1 <= len(history) <= 20
    assert all(len(h) == len(F0) and h[0].shape == (4, 4) for h in history)
    for a, b in zip(history[-1], F):
        np.testing.assert_allclose(a, b)
    first = sum(t for t, _ in frame_errors(history[0], F))
    assert first > sum(t for t, _ in frame_errors(history[-1], F))


def test_run_gbp_returns_copies(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), F_true)
    F = G.run_gbp(graph)
    F[1][0, 3] += 100.0
    assert graph.variables[1].mean[0, 3] != F[1][0, 3]


# ====================================================================== 12. Comm   (-k comm)

def test_comm_no_drops_equals_no_comm(scene, noisy_factors):
    _, _, F_true = scene
    F0 = perturb(F_true)
    F_a = G.run_gbp(G.build_graph(noisy_factors, make_priors(F0), F0))
    F_b = G.run_gbp(G.build_graph(noisy_factors, make_priors(F0), F0), comm=G.Comm(drop_prob=0.0))
    for a, b in zip(F_a, F_b):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_comm_counts_messages_per_directed_pair(scene, noisy_factors):
    """Per factor node (i, j), owned by observer i: j -> i (j's belief for the inbox) and i -> j (msg_to_j)."""
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    comm = G.Comm(drop_prob=0.0)
    G.iterate(graph, comm=comm)
    n = len(F_true)
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            expected = sum(1 for fn in graph.factors if (fn.i, fn.j) == (b, a)) \
                     + sum(1 for fn in graph.factors if (fn.i, fn.j) == (a, b))
            assert comm.sent.get((a, b), 0) == expected, f"pair {a}->{b}"
    assert comm.dropped == 0


def test_comm_no_message_to_owner_before_hearing_from_target(scene, noisy_factors):
    _, _, F_true = scene
    graph = G.build_graph(noisy_factors, make_priors(F_true), F_true)
    G.linearize(graph)
    G.iterate(graph, comm=G.Comm(drop_prob=1.0))
    for fn in graph.factors:
        assert not fn.inbox_j.Lam.any()
        assert not fn.msg_to_i.Lam.any() and not fn.msg_to_i.eta.any()


def test_comm_deliver_is_reproducible():
    a, b = G.Comm(drop_prob=0.5, seed=4), G.Comm(drop_prob=0.5, seed=4)
    assert [a.deliver(0, 1) for _ in range(50)] == [b.deliver(0, 1) for _ in range(50)]
    assert 0 < a.dropped < 50


def test_comm_dropped_messages_still_converge(scene, noisy_factors):
    """Lost messages: the receiver keeps the last one it got. Slower, but the same answer."""
    _, _, F_true = scene
    F0 = perturb(F_true)
    F_ok = G.run_gbp(G.build_graph(noisy_factors, make_priors(F0), F0))
    comm = G.Comm(drop_prob=0.5, seed=2)
    F_lossy = G.run_gbp(G.build_graph(noisy_factors, make_priors(F0), F0), comm=comm)
    assert comm.dropped > 0
    for trans, rot in frame_errors(F_lossy, F_ok):
        assert trans < 1e-4 and rot < 1e-2


def test_comm_all_dropped_keeps_rovers_at_their_start(scene, noisy_factors):
    """No message ever crosses: rovers 1, 2 learn nothing and stay where their weak prior holds them.

    Rule this checks: a factor node sends nothing to its owner i until it has heard from j at least
    once (inbox_j still all zero). In exact math that message would be zero anyway, but its rounding
    noise (~1e-10 x the factor's scale) outweighs the weak prior (precision 0.01) and makes the
    rovers wander off over the relinearizations.
    """
    _, _, F_true = scene
    F0 = perturb(F_true)
    F = G.run_gbp(G.build_graph(noisy_factors, make_priors(F0), F0), comm=G.Comm(drop_prob=1.0))
    for a, b in zip(F, F0):
        np.testing.assert_allclose(a, b, atol=1e-6)


# ====================================================================== 13. recorded run   (-k recorded, slow)

@pytest.mark.skipif(not (RUN_DIR / "observations.csv").is_file(), reason="recorded run not available")
def test_recorded_run_matches_reference():
    from gbp.data import load
    from gbp.factors import build_factors
    from gbp.init import initialize
    from gbp.reference import solve_reference

    data = load(RUN_DIR)                                       # default noise, zero drift
    F_init = initialize(build_factors(data), len(data.streams))
    keep = [k for k, T in enumerate(F_init) if T is not None]
    assert keep == list(range(len(keep))), "test assumes connected rovers are 0..m-1"
    factors = [f for f in build_factors(data) if f.i in keep and f.j in keep]
    F0 = [F_init[k] for k in keep]
    priors = make_priors(F0)
    F_ref = solve_reference(factors, priors, F0)
    F_gbp = G.run_gbp(G.build_graph(factors, priors, F0))
    for j, (trans, rot) in enumerate(frame_errors(F_gbp, F_ref), start=1):
        assert trans < 1e-3, f"rover {j}: {trans * 1000:.2f} mm from the reference"
        assert rot < 0.05, f"rover {j}: {rot:.3f} deg from the reference"
