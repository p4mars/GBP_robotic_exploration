from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .factors import ObservationFactor, PriorFactor
from .lie import exp


FIRST = slice(0, 6)     # delta_i in a 12-vector
SECOND = slice(6, 12)   # delta_j inside a 12-vector

@dataclass
class Gaussian:
    eta: np.ndarray     # (d,) Lam @ mean, "where, weighted by how sure"
    Lam: np.ndarray     # (d,d) precision = inverse covariance, "how sure"

    @staticmethod
    def zeros(
        dim: int
        ) -> Gaussian:
        """
        No information at all
        """
        return Gaussian(
            eta = np.zeros(dim),
            Lam = np.zeros((dim, dim))
        )

    def __add__(
        self,
        other: Gaussian
        ) -> Gaussian:
        """
        product of the two densities
        """
        return Gaussian(
            eta = self.eta + other.eta,
            Lam = self.Lam + other.Lam
        )

    def __sub__(
        self,
        other: Gaussian
        ) -> Gaussian:
        """
        division of the two densities
        """
        return Gaussian(
            eta = self.eta - other.eta,
            Lam = self.Lam - other.Lam
        )

    def mean(self) -> np.ndarray:   # (d,)
        """
        solve for Lam @ x = eta
        """
        return np.linalg.solve(self.Lam, self.eta)

    def cov(self) -> np.ndarray:    # (d,d)
        """
        Lam = std^-1
        """
        return np.linalg.inv(self.Lam)

    def copy(self) -> Gaussian:
        """
        copy of gaussian
        """
        return Gaussian(
            eta = self.eta.copy(),
            Lam = self.Lam.copy()
        )


def marginalize(
    g: Gaussian,        # Gaussian(12) over (δ_i, δ_j)
    keep: slice         # FIRST or SECOND
    ) -> Gaussian:
    """
    A factor between rovers i and j holds a 12-dim Gaussian. 
    Rover i can only receive a 6-dim message about itself
    """
    a = keep
    b = SECOND if keep == FIRST else FIRST

    Lam_aa = g.Lam[a, a]   # (6,6)
    Lam_ab = g.Lam[a, b]   # (6,6)
    Lam_ba = g.Lam[b, a]   # (6,6)
    Lam_bb = g.Lam[b, b]   # (6,6)

    eta_a = g.eta[a]       # (6,)
    eta_b = g.eta[b]       # (6,)


    # Inverse of the "dropped" block Λ_bb (6×6), needed by the Schur complement
    Lam_bb_inv = np.linalg.pinv(    # inverts only the directions that carry information.
        Lam_bb,                     # (6, 6) precision of the variable being integrated out
        rcond=1e-12,                # directions with eigenvalue < 1e-12 × the largest one are dropped
        hermitian=True              # symmetry: lets np use the faster eigendecomposition
    )

    # marginalized gaussian
    eta_marg = eta_a  - Lam_ab @ Lam_bb_inv @ eta_b    # (6,)
    Lam_marg = Lam_aa - Lam_ab @ Lam_bb_inv @ Lam_ba   # (6, 6)

    return Gaussian(
        Lam=Lam_marg,
        eta=eta_marg
    )

def damp(
    new: Gaussian,
    old: Gaussian,
    beta: float         # damping factor, b=0: no damping
    ) -> Gaussian:
    """
    messages change more slowly, which helps when GBP oscillates (noisy real data, bad initialization). 
    On the synthetic scene damping only slowed convergence down
    """
    return Gaussian(
        eta = (1 - beta) * new.eta + beta * old.eta,
        Lam = (1 - beta) * new.Lam + beta * old.Lam
    )