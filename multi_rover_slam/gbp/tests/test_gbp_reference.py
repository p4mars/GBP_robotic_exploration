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


# ====================================================================== Phase C1: Gauss-Newton reference (Step 6)
#   python3 -m pytest gbp/tests/test_gbp_reference.py -q -k gauss_newton

from dataclasses import replace  # noqa: E402

from scipy.optimize import least_squares  # noqa: E402

from gbp import poses as P  # noqa: E402
from gbp.lie import inv, log  # noqa: E402
from gbp.reference import gauss_newton_reference, joint_system  # noqa: E402
from test_gbp_poses import (DRIFT, build, chain_graph, joint_information, small_shared_frame_scene,  # noqa: E402
                            worst_pose_error, wrong_frames_graph)


def noisy_graph(seed=7, drift=DRIFT):
    """small_shared_frame_scene with noisy sightings (2 px, 5 cm) and frames off as Phase A leaves them,
    so the optimum is not the truth and the residuals are not zero there."""
    gt, odom, F_true, observations = small_shared_frame_scene()
    rng = np.random.default_rng(seed)
    observations = [replace(o, z=o.z + rng.normal(0.0, o.sigma)) for o in observations]
    F_wrong = [F_true[0]] + [Fi @ exp(np.r_[rng.normal(0, 0.01, 3), rng.normal(0, 0.05, 3)])
               for Fi in F_true[1:]]
    return gt, build(odom, observations, F_wrong, drift)


def whitened_residuals(graph, means):
    """All residuals of the graph at `means`, each divided by its standard deviation (independent of linearize)."""
    r = []
    for fn in graph.factors:
        Xa, Xb = means[fn.a], means[fn.b]
        for f, swapped in fn.measurements:
            if fn.kind == "obs":
                res = f.residual(Xb, Xa) if swapped else f.residual(Xa, Xb)
                r.append(res / f.sigma)
            else:
                L = np.linalg.cholesky(np.linalg.inv(f.cov))           # W = L Lᵀ, so |Lᵀ r|² = rᵀ W r
                r.append(L.T @ f.residual(Xa, Xb))
    for p in graph.priors:
        r.append(log(inv(p.mean) @ means[p.var]) / p.sigma)
    return np.concatenate(r)


def test_gauss_newton_joint_system_matches_independent_assembly():
    _, graph = wrong_frames_graph()
    P.linearize(graph)
    joint = joint_system(graph)
    eta, Lam = joint_information(graph)
    np.testing.assert_allclose(joint.eta, eta, atol=1e-9)
    np.testing.assert_allclose(joint.Lam, Lam, rtol=1e-12, atol=1e-6)
    np.testing.assert_array_equal(joint.Lam, joint.Lam.T)


def test_gauss_newton_leaves_input_graph_untouched():
    _, graph = wrong_frames_graph()
    P.linearize(graph)
    before_means = [v.mean.copy() for v in graph.variables]
    before_msgs = [fn.msg_to_a.eta.copy() for fn in graph.factors]
    gauss_newton_reference(graph)
    for v, m in zip(graph.variables, before_means):
        np.testing.assert_array_equal(v.mean, m)
    for fn, m in zip(graph.factors, before_msgs):
        np.testing.assert_array_equal(fn.msg_to_a.eta, m)


def test_gauss_newton_reaches_truth_with_exact_data():
    gt, graph = wrong_frames_graph()
    assert worst_pose_error(gt, graph) > 0.01
    steps = []
    means, cov = gauss_newton_reference(graph, steps=steps)
    assert len(means) == len(graph.variables)
    assert cov.shape == (len(graph.variables), 6, 6)
    assert steps[-1] < 1e-10 and len(steps) < 20
    assert max(np.abs(log(inv(gt[v.rover][v.frame]) @ m)).max() for v, m in zip(graph.variables, means)) < 1e-6
    for c in cov:
        np.testing.assert_allclose(c, c.T)
        assert np.linalg.eigvalsh(c).min() > 0


def test_gauss_newton_matches_scipy_on_noisy_data():
    """Independent check: scipy least squares on the whitened residuals (no linearize, no joint system).
    PriorFactor uses J ≈ I, so the two optima differ by a negligible amount from the weak priors."""
    _, graph = noisy_graph()
    means, _ = gauss_newton_reference(graph)

    x0 = [v.mean.copy() for v in graph.variables]
    n = len(x0)

    def residuals(x):
        return whitened_residuals(graph, [x0[v] @ exp(x[6 * v:6 * v + 6]) for v in range(n)])

    sol = least_squares(residuals, np.zeros(6 * n), method="trf", x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    ref = [x0[v] @ exp(sol.x[6 * v:6 * v + 6]) for v in range(n)]
    worst = max(np.abs(log(inv(r) @ m)).max() for r, m in zip(ref, means))
    assert worst < 1e-5, worst
    # and Gauss-Newton is at least as good in the true cost
    assert np.sum(whitened_residuals(graph, means) ** 2) <= np.sum(residuals(sol.x) ** 2) * (1 + 1e-9)


def test_gauss_newton_equals_converged_gbp():
    """At convergence GBP returns the centralized optimum (loopy graph: means exact)."""
    _, graph = noisy_graph()
    means_ref, _ = gauss_newton_reference(graph)
    means_gbp = P.run_gbp(graph)
    worst = max(np.abs(log(inv(r) @ m)).max() for r, m in zip(means_ref, means_gbp))
    assert worst < 1e-6, worst


def test_gauss_newton_marginals_on_chain_equal_gbp_beliefs():
    """A single odometry chain is a tree: GBP's belief covariances are exact, so they must equal the
    reference marginals (both relinearized at the same, converged means)."""
    _, graph = chain_graph()
    means_ref, cov_ref = gauss_newton_reference(graph)
    P.run_gbp(graph)
    for v, m in zip(graph.variables, means_ref):
        np.testing.assert_allclose(np.abs(log(inv(m) @ v.mean)).max(), 0.0, atol=1e-9)
    P.linearize(graph)                                        # beliefs at the final means
    for _ in range(5000):
        if P.iterate(graph) < 1e-14:
            break
    for v, c in zip(graph.variables, cov_ref):
        np.testing.assert_allclose(v.belief.cov(), c, rtol=1e-6, atol=1e-12)   # entries ~1e-7


def test_gauss_newton_rejects_missing_gauge():
    _, graph = wrong_frames_graph()
    graph.priors = []                                         # nothing fixes the shared frame
    with pytest.raises(np.linalg.LinAlgError, match="not positive definite"):
        gauss_newton_reference(graph)


def test_gauss_newton_sparse_system_equals_dense():
    from gbp.reference import joint_system_sparse
    _, graph = wrong_frames_graph()
    P.linearize(graph)
    dense = joint_system(graph)
    eta, Lam = joint_system_sparse(graph)
    np.testing.assert_allclose(eta, dense.eta, atol=1e-12)
    np.testing.assert_allclose(Lam.toarray(), dense.Lam, rtol=1e-12, atol=1e-9)


def test_gauss_newton_marginals_equal_dense_inverse():
    """marginal_covariances (chunked sparse solves) = diagonal blocks of the dense inverse, also with a chunk
    size that does not divide the number of variables."""
    from gbp.reference import _factor, joint_system_sparse, marginal_covariances
    _, graph = noisy_graph()
    P.linearize(graph)
    _, Lam = joint_system_sparse(graph)
    inv_dense = np.linalg.inv(Lam.toarray())
    n = len(graph.variables)
    cov = marginal_covariances(_factor(Lam), n, chunk=5)
    for v in range(n):
        np.testing.assert_allclose(cov[v], inv_dense[6 * v:6 * v + 6, 6 * v:6 * v + 6], rtol=1e-6, atol=1e-14)


# ================================================================ N4: bias unknowns
#   python3 -m pytest gbp/tests/test_gbp_reference.py -q -k bias

def test_bias_reference_estimates_bias():
    """With a different yaw bias per rover, the reference recovers each bias within 3 σ, reports positive
    variances, and its pose NEES is far below the bias-ignoring graph's (the bias uncertainty now reaches
    the poses)."""
    from gbp.consistency import pose_consistency, summarize_consistency
    from gbp.reference import gauss_newton_reference
    from test_gbp_poses import BIAS_DEG, BIAS_DRIFT, biased_scene, build, small_shared_frame_scene
    from cslam_bridge.odometry import drifted_odometry

    gt, graph, truth = biased_scene()
    out = {}
    X, cov = gauss_newton_reference(graph, biases_out=out)
    assert out["mean"].shape == out["var"].shape == (len(BIAS_DEG),)
    assert np.all(out["var"] > 0)
    assert np.all(np.abs(out["mean"] - truth) < 3 * np.sqrt(out["var"])), (out, truth)

    X_true = np.array([gt[v.rover][v.frame] for v in graph.variables])
    nees_var = summarize_consistency([], [], pose_consistency(graph, X_true, {"r": (np.array(X), cov)}),
                                     ["r"])["poses"]["r"]["nees_mean"]
    gt2, _, F, observations = small_shared_frame_scene(n_rovers=len(BIAS_DEG))
    odom = [drifted_odometry(g, yaw_bias_deg_per_m=bd, seed=20 + i, **BIAS_DRIFT)
            for i, (g, bd) in enumerate(zip(gt2, BIAS_DEG))]
    ignore = build(odom, observations, F, BIAS_DRIFT, bias_mode="ignore")
    X2, cov2 = gauss_newton_reference(ignore)
    nees_ignore = summarize_consistency([], [], pose_consistency(ignore, X_true, {"r": (np.array(X2), cov2)}),
                                        ["r"])["poses"]["r"]["nees_mean"]
    assert nees_var < 0.5 * nees_ignore, (nees_var, nees_ignore)
