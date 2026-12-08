"""N5: GBP's own overconfidence, a covariance pass after convergence.

Loopy GBP between rovers gets the means right but counts information that travels around loops of
sighting nodes several times, so its covariances are too small. N5 keeps the means of the converged
GBP run and recomputes only the covariances in a second inner loop (the covariance pass) where each
rover discounts the information it receives from other rovers:

    alpha   Λ = Λ_own + α Λ_foreign                        (one global α)
    degree  α_r = 1 / number of rovers rover r has sighting links with (no parameter)
    ci      Λ = ω Λ_own + (1 − ω) Λ_foreign, ω per rover and round (covariance intersection)

The pass starts from the converged messages and linearization (no relinearization), runs
poses.local_round with the method until the beliefs stop changing and returns the belief covariances.
It works on a copy: the converged graph is not changed. The shift of the pass's own belief means is
returned as the accuracy cost a single-pass variant (scaled messages for the means too) would pay.

State files (tools/gbp_phase_c.py --save-state) hold the converged graph plus everything needed to score
covariances without rerunning GBP; tools/gbp_n5.py sweeps methods over a saved state.
"""

from __future__ import annotations

import copy
import pickle
from pathlib import Path

import numpy as np

from .poses import COV_METHODS, PoseGraph, is_informative, local_round

STATE_VERSION = 1


def covariance_pass(
    graph: PoseGraph,           # converged GBP graph (schedule "local"); not modified
    method: str,                # "alpha" | "degree" | "ci" | "none"
    alpha: float = 1.0,         # weight for method "alpha"
    inner: int = 2000,          # max rounds
    tol: float = 1e-8,          # stop when the largest belief-mean change is below tol
    ) -> dict:
    """
    Run the covariance pass on a copy of the converged graph.

    Returns dict with
        cov       (V,6,6) belief covariances of the poses after the pass
        bias_var  (B,) belief variances of the bias variables (empty without biases)
        shift_trans_m, shift_rot_deg   (V,) norm of the change of each pose's belief mean
        rounds    rounds used; converged: whether change < tol was reached
        weights   per rover weight of cross-rover information at the end (graph.cross_weight)
    """
    if method not in COV_METHODS:
        raise ValueError(f"method must be one of {COV_METHODS}, got {method!r}")
    g = copy.deepcopy(graph)
    before = np.array([v.belief.mean() for v in g.variables])
    change, rounds = np.inf, 0
    for rounds in range(1, inner + 1):
        change = local_round(g, 0.0, None, cov_method=method, alpha=alpha)
        if change < tol:
            break
    bad = [v_id for v_id, v in enumerate(g.variables) if not is_informative(v.belief)]
    if bad:
        raise RuntimeError(f"covariance pass ({method}, alpha={alpha}): beliefs not informative: {bad[:10]}")
    after = np.array([v.belief.mean() for v in g.variables])
    d = after - before
    return {
        "cov": np.array([v.belief.cov() for v in g.variables]),
        "bias_var": np.array([float(bv.belief.cov()[0, 0]) for bv in g.biases]),
        "shift_rot_deg": np.degrees(np.linalg.norm(d[:, :3], axis=1)),
        "shift_trans_m": np.linalg.norm(d[:, 3:], axis=1),
        "rounds": rounds,
        "converged": bool(change < tol),
        "weights": list(g.cross_weight) if g.cross_weight is not None else [1.0] * len(g.chains),
    }


def save_state(path: Path, **state) -> None:
    """Pickle a converged state (graph, X_gbp, X_true, X_ref, cov_ref, ... as given)."""
    state = {"version": STATE_VERSION, **state}
    with open(path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_state(path: Path) -> dict:
    """Inverse of save_state. Only load state files you wrote yourself (pickle)."""
    with open(path, "rb") as f:
        state = pickle.load(f)
    if state.get("version") != STATE_VERSION:
        raise ValueError(f"{path}: state version {state.get('version')}, expected {STATE_VERSION}")
    return state
