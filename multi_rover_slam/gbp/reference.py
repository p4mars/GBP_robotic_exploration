"""
Reference the answer GBP has to reproduce:
a standard least-squares fit over all factors at once, run on one machine.

Phase A: solve_reference, scipy least squares over the rover frames F_i.
Phase C1: gauss_newton_reference, dense Gauss-Newton over every pose variable of a PoseGraph.
    scipy with a finite-difference Jacobian over ~570 x 6 unknowns is far too slow. The joint information
    matrix is assembled sparse and factored with SuperLU (a dense 3402² Cholesky takes ~4.5 s per step
    on the reference BLAS this machine's numpy uses; the sparse one takes milliseconds). At every linearization point the joint
    solve is exactly what converged GBP must return, and its inverse gives the exact marginals for NEES.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.optimize import least_squares

from .factors import ObservationFactor, PriorFactor
from .gbp import Gaussian
from .lie import exp, inv, log
from .poses import PoseGraph, linearize


def solve_reference(
    factors,
    priors,
    F0: list[np.ndarray],
) -> list[np.ndarray]:

    n = len(F0)

    def residuals(x):
        """
        Stacks all residuals into one long vector.
        """
        F = [F0[k] @ exp(x[6 * k: 6 * k + 6]) for k in range(n)]
        r = [f.residual(F[f.i], F[f.j]) / f.sigma for f in factors]   # observations
        r += [log(inv(p.mean) @ F[p.var]) / p.sigma for p in priors]  # priors
        return np.concatenate(r)

    # SciPy finds the frames that make all the errors as small as possible together
    sol = least_squares(
        residuals,
        np.zeros(6 * n),
        method="trf",
        x_scale="jac"
        )

    return [
        F0[k] @ exp(sol.x[6 * k: 6 * k + 6])
        for k in range(n)
        ]


# ====================================================================== Phase C1 (Step 6)

def joint_system(
    graph: PoseGraph            # linearized (poses.linearize): priors and PairFactor.linear filled
    ) -> Gaussian:              # (6N,), (6N,6N) over all tangent steps δ_0 … δ_{N-1}
    """
    One information-form Gaussian over every pose variable at once.
    Variable v owns rows 6v … 6v+5: its prior goes on the diagonal block, each node's 12-D Gaussian
    is scattered into the (a, b) rows and columns. Messages and beliefs are not used.
    """
    n = len(graph.variables)
    joint = Gaussian.zeros(6 * n)
    for v_id, v in enumerate(graph.variables):
        s = slice(6 * v_id, 6 * v_id + 6)
        joint.eta[s] += v.prior.eta
        joint.Lam[s, s] += v.prior.Lam
    for fn in graph.factors:
        idx = np.r_[6 * fn.a:6 * fn.a + 6, 6 * fn.b:6 * fn.b + 6]    # (12,) rows of δ_a, then δ_b
        joint.eta[idx] += fn.linear.eta
        joint.Lam[np.ix_(idx, idx)] += fn.linear.Lam
    joint.Lam = 0.5 * (joint.Lam + joint.Lam.T)
    return joint


def joint_system_sparse(
    graph: PoseGraph            # linearized
    ) -> tuple[np.ndarray, sp.csc_matrix]:      # eta (6N+B,), Lam (6N+B, 6N+B) sparse
    """
    joint_system as a sparse matrix: each variable touches only its prior, its two odometry nodes
    and a few sighting nodes, so Lam is >99 % zeros. Duplicate (row, col) entries are summed.

    With bias variables (N4) the B = len(graph.biases) bias unknowns follow the 6N pose unknowns:
    bias i is row 6N + i; a biased odometry node scatters its 13-D Gaussian into (δ_a, δ_b, δβ_c).
    """
    n = len(graph.variables)
    size = 6 * n + len(graph.biases)
    eta = np.zeros(size)
    rows, cols, vals = [], [], []

    def scatter(idx: np.ndarray, L: np.ndarray) -> None:
        r, c = np.meshgrid(idx, idx, indexing="ij")
        rows.append(r.ravel())
        cols.append(c.ravel())
        vals.append(L.ravel())

    for v_id, v in enumerate(graph.variables):
        idx = np.arange(6 * v_id, 6 * v_id + 6)
        eta[idx] += v.prior.eta
        scatter(idx, v.prior.Lam)
    for fn in graph.factors:
        idx = np.r_[6 * fn.a:6 * fn.a + 6, 6 * fn.b:6 * fn.b + 6]
        if fn.c is not None:
            idx = np.r_[idx, 6 * n + fn.c]
        eta[idx] += fn.linear.eta
        scatter(idx, fn.linear.Lam)
    for i, bv in enumerate(graph.biases):
        idx = np.array([6 * n + i])
        eta[idx] += bv.prior.eta
        scatter(idx, bv.prior.Lam)
    Lam = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(size, size)).tocsc()
    return eta, 0.5 * (Lam + Lam.T).tocsc()


PIVOT_RTOL = 1e-13   # a pivot below this fraction of the largest one counts as "unconstrained"


def _factor(Lam: sp.csc_matrix):
    """
    Sparse factorization of the joint precision, with a positive-definiteness check.

    SuperLU in symmetric mode with diagonal pivoting only (diag_pivot_thresh=0) factors an SPD matrix
    like a Cholesky/LDLᵀ: it is positive definite exactly when every pivot (diagonal of U) is > 0.
    A missing gauge shows up as a pivot at round-off level (or a singular-matrix error).
    """
    msg = ("joint information matrix is not positive definite: some pose direction is unconstrained "
           "(missing gauge prior, or a rover connected by neither odometry nor sightings)")
    try:
        lu = splu(Lam, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    except RuntimeError as e:                    # "Factor is exactly singular"
        raise np.linalg.LinAlgError(msg) from e
    pivots = lu.U.diagonal()
    if not np.all(pivots > PIVOT_RTOL * np.abs(pivots).max()):
        raise np.linalg.LinAlgError(msg)
    return lu


def marginal_covariances(
    lu,                         # from _factor
    n: int,                     # number of variables
    chunk: int = 256,           # variables per solve, bounds memory to 6N x 6·chunk
    ) -> np.ndarray:            # (n,6,6) diagonal blocks of Lam⁻¹
    """Only the 6x6 diagonal blocks of the pose variables in the inverse, solved block-column by
    block-column. The system may be larger than 6n (bias unknowns after the poses)."""
    size = lu.shape[0]
    out = np.empty((n, 6, 6))
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        E = np.zeros((size, 6 * (stop - start)))
        E[np.arange(6 * start, 6 * stop), np.arange(6 * (stop - start))] = 1.0
        X = lu.solve(E)
        for v in range(start, stop):
            c = 6 * (v - start)
            out[v] = X[6 * v:6 * v + 6, c:c + 6]
    return 0.5 * (out + out.transpose(0, 2, 1))


def bias_variances(
    lu,                         # from _factor, over the full system
    n_pose_vars: int,           # V
    n_biases: int               # B
    ) -> np.ndarray:            # (B,) marginal variances of the bias unknowns [(rad/m)²]
    """Diagonal entries 6V+i of the inverse joint precision: one solve with the unit columns of the biases."""
    if n_biases == 0:
        return np.zeros(0)
    rows = 6 * n_pose_vars + np.arange(n_biases)
    E = np.zeros((lu.shape[0], n_biases))
    E[rows, np.arange(n_biases)] = 1.0
    X = lu.solve(E)
    return X[rows, np.arange(n_biases)].copy()


def gauss_newton_reference(
    graph: PoseGraph,
    iters: int = 20,            # max Gauss-Newton steps
    tol: float = 1e-8,          # stop when max |δ| < tol (finite-difference Jacobians leave a ~1e-9 floor)
    eps: float = 1e-6,          # finite-difference step for the factor Jacobians (as in linearize)
    steps: list | None = None,  # appended per GN step: max |δ| (float)
    biases_out: dict | None = None,     # filled with "mean" (B,) [rad/m] and "var" (B,) with bias variables
    ) -> tuple[list[np.ndarray], np.ndarray]:   # means [(4,4)] in variable order, (N,6,6) marginal covariances
    """
    Centralized solution of the C1 pose graph: Gauss-Newton on the (sparse) joint system.

    Works on a deep copy, so the input graph (its means, beliefs and messages) is left untouched.
    The covariances are the exact marginals at the returned means, in each variable's tangent space
    ([rot, trans], right perturbation x̄ @ exp(δ)), i.e. what GBP's belief covariances approximate.
    Raises np.linalg.LinAlgError if the joint precision is not positive definite.

    With bias variables (bias_mode "variable", N4) the biases are unknowns too; their estimates and
    marginal variances go to biases_out. The pose covariances then include the bias uncertainty.
    """
    g = copy.deepcopy(graph)
    for _ in range(iters):
        linearize(g, eps)
        eta, Lam = joint_system_sparse(g)
        delta = _factor(Lam).solve(eta)
        for v_id, v in enumerate(g.variables):
            v.mean = v.mean @ exp(delta[6 * v_id:6 * v_id + 6])
        for i, bv in enumerate(g.biases):
            bv.mean += float(delta[6 * len(g.variables) + i])
        step = float(np.abs(delta).max())
        if steps is not None:
            steps.append(step)
        if step < tol:
            break
    else:
        warnings.warn(f"gauss_newton_reference: not converged after {iters} steps (last max |δ| {step:.3g})")

    # marginals at the solution: relinearize there, keep the diagonal blocks of the inverse precision
    linearize(g, eps)
    _, Lam = joint_system_sparse(g)
    lu = _factor(Lam)
    cov = marginal_covariances(lu, len(g.variables))
    if biases_out is not None:
        biases_out["mean"] = np.array([bv.mean for bv in g.biases])
        biases_out["var"] = bias_variances(lu, len(g.variables), len(g.biases))
    return [v.mean.copy() for v in g.variables], cov
