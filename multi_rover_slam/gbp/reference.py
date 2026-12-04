"""
Reference the answer GBP has to reproduce: 
a standard least-squares fit over all factors at once, run on one machine.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .factors import ObservationFactor, PriorFactor
from .lie import exp, inv, log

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