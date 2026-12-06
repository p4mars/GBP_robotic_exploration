""" Measurement model and factors
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .lie import exp, inv, log


def predict(
    F_i: np.ndarray,    # (4,4) odom frame of rover i (GBP's current guess)
    F_j: np.ndarray,    # (4,4) odom frame of rover j (GBP's current guess)
    c_i: np.ndarray,    # (4,4) camera j -> odom frame i
    c_j: np.ndarray,    # (4,4) camera j -> odom frame j
    o_j: np.ndarray,    # (3,) target point in camera j's frame [m]
    K: np.ndarray       # (3,3) intrinsics of rover i's camera
    ) -> np.ndarray:    # (3,) predicted [u px, v px, range m]
    """
    Predict where rover i's camera should see rover j's target point
    F_x @ c_x is camera i's pose in the shared frame x
    """
    # position of the target point on rover j, measured from rover i's camera 
    o_j_rotatable = np.append(o_j, 1.0)         # [x, y, z, 1] for 4×4 compatibility
    shared_coordinates_trafo = inv(F_i @ c_i)   # inverse maps shared → camera i
    p = (
        shared_coordinates_trafo @ F_j @ c_j @ o_j_rotatable # [m]
    )[:3] # ROS oprical frame [right, down, ahead] (trailing 1 dropped)
    range_m = np.linalg.norm(p)

    # the pixel where that point should appear
    depth = p[2]
    uv = (K @ p)[:2] / depth

    # return laid out like a row of observations.csv
    return np.array([uv[0], uv[1], range_m])


@dataclass
class ObservationFactor:
    """
    Between two VariableNodes, sends messages.
    Each factor links some variables and says how well a given guess for them fits 
    what was measured
    = how two rovers sit relative to each other ("i saw j at (u, v, range)")
    """
    i: int              # observing rover id
    j: int              # observed rover id
    c_i: np.ndarray     # (4,4) rover i pose in local odometry frame
    c_j: np.ndarray     # (4,4) rover j pose in local odometry frame
    o_j: np.ndarray     # (3,) observation of the target point
    K: np.ndarray       # (3,3) intrinsics of rover i's camera
    z: np.ndarray       # (3,) measurement: [u (px), v (px), range (m)] (+ noise)
    sigma: np.ndarray   # (3,) std dev [px, px, m]

    def residual(
        self,
        F_i: np.ndarray,
        F_j: np.ndarray
        ) -> np.ndarray:
        """ compute residual """
        residual = predict(F_i, F_j, self.c_i, self.c_j, self.o_j, self.K) - self.z
        return residual

    def jacobian(
        self,
        F_i: np.ndarray,
        F_j: np.ndarray,
        eps: float
        ) -> np.ndarray:
        """
        Jacobian of the stacked 12-vector (δ_i, δ_j)
        """
        J = np.zeros((3, 12))
        for k in range(12):
            d = np.zeros(12); d[k] = eps
            r_plus = self.residual(F_i @ exp(d[:6]), F_j @ exp(d[6:]))
            r_minus = self.residual(F_i @ exp(-d[:6]), F_j @ exp(-d[6:]))
            J[:, k] = (r_plus - r_minus) / (2 * eps)
        return J

    def linearize(
        self,
        F_i: np.ndarray,
        F_j: np.ndarray,
        eps: float = 1e-6
        ) -> tuple[np.ndarray, np.ndarray]: # [eta, lambda]
        """
        Information form (eta, Lam)
        """
        r0 = self.residual(F_i, F_j) # residual: (3,): predicted minus measured (u, v, range)
        W = np.diag(1.0 / self.sigma**2)
        J =  self.jacobian(F_i, F_j, eps)

        return (
            -J.T @ W @ r0,  # (12,) eta      (PriorFactor: (6,))
            J.T @ W @ J     # (12,12) Lam    (PriorFactor: (6,6))
        )


@dataclass
class PriorFactor:
    """
    = where one rover's frame should be ("F_0 ≈ I")
    Is not a node, added directly into VariableNode.prior
    """
    var: int            # Which rover's frame F_var it applies to
    mean: np.ndarray    # (4,4) pose that the prior pulls F towards (rover 0: identity)
    sigma: np.ndarray   # (6,) how tihjtly it pulls: [rot ×3 (rad), trans ×3 (m)]

    def linearize(
        self,
        F: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:  # [eta, lambda]

        r0 = log(inv(self.mean) @ F) # residual
        W = np.diag(1.0 / self.sigma**2)
        J = np.eye(6)   # approximation J≈I for small errors

        return (
            -J.T @ W @ r0,  # (12,) eta      (PriorFactor: (6,))
            J.T @ W @ J     # (12,12) Lam    (PriorFactor: (6,6))
            )

def build_factors(
    data # RunData (no type-hint to avoid circular dependency)
    ) -> list[ObservationFactor]:
    """
    One ObservationFactor per observation in a RunData (from gbp.data.load)
    """
    return [
        ObservationFactor(
            i=o.observer,
            j=o.target,
            c_i=data.odom[o.observer][o.frame],
            c_j=data.odom[o.target][o.frame],
            o_j=data.offsets[o.target],
            K=data.streams[o.observer].K,
            z=o.z,
            sigma=o.sigma,
        )
        for o in data.observations
    ]