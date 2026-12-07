""" Measurement model and factors
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .lie import adjoint, exp, inv, log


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
        ) -> tuple[np.ndarray, np.ndarray]: # [eta, Lam]
        """
        Information form (eta, Lam)
        """
        r0 = self.residual(F_i, F_j) # residual: (3,): predicted minus measured (u, v, range)
        W = np.diag(1.0 / self.sigma**2)
        J =  self.jacobian(F_i, F_j, eps)

        return (
            -J.T @ W @ r0,  # (12,) eta
            J.T @ W @ J     # (12,12) Lam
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
        ) -> tuple[np.ndarray, np.ndarray]:  # [eta, Lam]

        r0 = log(inv(self.mean) @ F) # residual
        W = np.diag(1.0 / self.sigma**2)
        J = np.eye(6)   # approximation J≈I for small errors

        return (
            -J.T @ W @ r0,  # (6,) eta
            J.T @ W @ J     # (6,6) Lam
            )


@dataclass
class OdometryFactor:
    """
    Between two consecutive keyframe poses of one rover: "x_b sits where the odometry says,
    relative to x_a".

    Measurement z = inv(odom[f_a]) @ odom[f_b]; residual r = log(inv(z) @ inv(X_a) @ X_b), zero
    when X_b = X_a @ z. Same interface as ObservationFactor (residual, jacobian, linearize over
    the 12-vector (delta_a, delta_b)), so a pair factor node can hold either kind.
    It constrains only the relative pose: its information matrix has rank 6 of 12.
    Stays on the rover; its messages never cross the radio link.
    """
    z: np.ndarray       # (4,4) measured relative motion from keyframe a to keyframe b
    cov: np.ndarray     # (6,6) covariance of z, [rot, trans] order (from odometry_covariance)

    def residual(
        self,
        X_a: np.ndarray,
        X_b: np.ndarray
        ) -> np.ndarray:
        """
        Disagreement between the motion the current guesses claim and the measured motion.

        X_a:    (4,4) current guess of the earlier keyframe pose (shared frame)
        X_b:    (4,4) current guess of the later keyframe pose
        return: (6,) log(inv(z) @ inv(X_a) @ X_b), [rot, trans], in the frame of X_b; 0 when consistent
        """
        E = inv(self.z) @ inv(X_a) @ X_b
        return log(E)

    def jacobian(
        self,
        X_a: np.ndarray,
        X_b: np.ndarray,
        eps: float
        ) -> np.ndarray:
        """
        Numeric Jacobian of the residual w.r.t. the stacked 12-vector (delta_a, delta_b),
        central differences with right perturbations X @ exp(delta).

        At the truth (X_b = X_a @ z) it equals [-adjoint(inv(z)), I].

        X_a, X_b: (4,4) linearization point
        eps:      finite-difference step
        return:   (6,12) columns 0-5: delta_a, columns 6-11: delta_b
        """
        J = np.zeros((6, 12))
        for k in range(0, 12):
            d = np.zeros((12)); d[k] = eps
            r_plus  = self.residual(X_a @ exp(d[:6]),  X_b @ exp(d[6:]))
            r_minus = self.residual(X_a @ exp(-d[:6]), X_b @ exp(-d[6:]))
            J[:, k] = (r_plus - r_minus) / (2 * eps)
        return J

    def linearize(
        self,
        X_a: np.ndarray,
        X_b: np.ndarray,
        eps: float = 1e-6
        ) -> tuple[np.ndarray, np.ndarray]: # [eta, Lam]
        """
        Information form of the factor at (X_a, X_b), over (delta_a, delta_b).

        W = inv(cov) (full 6x6), J = jacobian, r0 = residual:
            eta = -J^T W r0     (12,)
            Lam =  J^T W J      (12,12), symmetric, rank 6

        X_a, X_b: (4,4) linearization point
        eps:      finite-difference step for the Jacobian
        return:   (eta, Lam)
        """
        r0 = self.residual(X_a, X_b)          # (6,)
        W  = np.linalg.inv(self.cov)          # (6,6), full matrix, not a diagonal (lie.inv is for poses)
        J  = self.jacobian(X_a, X_b, eps)     # (6,12)
        return (
            -J.T @ W @ r0,  # eta (12,)
            J.T @ W @ J     # Lam (12,12)
            )

def odometry_covariance(
    steps: np.ndarray,
    trans_sigma: float,
    yaw_sigma_deg_per_m: float,
    yaw_bias_deg_per_m: float = 0.0,
    bias_mode: str = "ignore",
    floor: tuple[float, float] = (1e-4, 1e-3),
) -> np.ndarray:
    """
    Covariance of the relative motion z = S_1 S_2 ... S_m between two keyframes, from the drift
    model of cslam_bridge.odometry.drifted_odometry.

    Per frame step of length d, drifted_odometry adds
      - yaw noise about the camera's vertical axis (optical y): std deg2rad(yaw_sigma_deg_per_m * d),
      - translation noise per axis in the previous camera frame: std trans_sigma * d,
      - a yaw bias: deg2rad(yaw_bias_deg_per_m * d), the same sign in every step.
    Each step's noise is written as a right perturbation S_s exp(xi_s) and carried to the segment
    end with adjoint(inv(P_s)), P_s = S_{s+1} ... S_m (first-order propagation):
        cov = sum_s A_s Q_s A_s^T            random noise, adds in squares
        b   = sum_s A_s g_s theta_bias_s     bias, adds linearly

    steps:               (m,4,4) frame steps inv(odom[f]) @ odom[f+1] between the two keyframes
    trans_sigma:         translation noise per metre driven, per axis
    yaw_sigma_deg_per_m: random heading noise [deg per metre], drawn per frame step
    yaw_bias_deg_per_m:  systematic heading drift [deg per metre]
    bias_mode:           "ignore": bias left out (too confident in yaw when the bias is nonzero);
                         "inflate": adds outer(b, b), honest per factor but independent across
                         factors although the real bias is shared by all segments of a rover
    floor:               (rad, m) std devs added to the diagonal so the result is invertible;
                         needed when trans_sigma = 0 (yaw-only noise is singular)
    return:              (6,6) symmetric covariance of z, [rot, trans] order
    """
    e_y = np.array([0.0, 1.0, 0.0])     # camera vertical axis (optical y), the drift rotates about it
    cov = np.zeros((6, 6))              # random noise, adds in squares
    b = np.zeros(6)                     # bias error, adds linearly
    P = np.eye(4)                       # product of the steps after the current one (none after the last)

    for S in steps[::-1]:               # last step first, so P grows by one multiplication per step
        A = adjoint(inv(P))             # carries this step's noise to the segment end
        R = S[:3, :3]
        d = float(np.linalg.norm(S[:3, 3]))                 # step length [m]
        g = np.concatenate([R.T @ e_y, np.zeros(3)])        # yaw axis as right perturbation of this step

        sig_th = np.deg2rad(yaw_sigma_deg_per_m * d)        # yaw std of this step [rad]
        sig_n = trans_sigma * d                             # translation std per axis [m]
        Q = np.zeros((6, 6))
        Q[:3, :3] = sig_th**2 * np.outer(g[:3], g[:3])
        Q[3:, 3:] = sig_n**2 * np.eye(3)

        cov += A @ Q @ A.T
        b += A @ g * np.deg2rad(yaw_bias_deg_per_m * d)
        P = S @ P                       # now the product from this step on

    if bias_mode == "inflate":
        cov += np.outer(b, b)
    elif bias_mode != "ignore":
        raise ValueError(f"bias_mode must be 'ignore' or 'inflate', got {bias_mode!r}")

    cov += np.diag([floor[0]**2] * 3 + [floor[1]**2] * 3)
    return 0.5 * (cov + cov.T)


def odometry_bias_direction(
    steps: np.ndarray,          # (m,4,4) frame steps between two keyframes (poses.segment_steps)
) -> np.ndarray:                # (6,) b, [rot, trans]
    """
    How a yaw bias of 1 rad per metre changes the segment's relative motion, to first order:
    z(beta) ≈ z(0) @ exp(beta * b).

    Same propagation as odometry_covariance (yaw about the camera's optical y, carried to the segment
    end by adjoint(inv(P_s))), but deterministic: each step contributes its length d_s, not a variance.
    The translation part is the lever arm of early heading errors.

    steps:  (m,4,4) inv(odom[f]) @ odom[f+1] for f = f_a .. f_b-1
    return: (6,) b in the segment-end tangent, [rot, trans]
    """
    e_y = np.array([0.0, 1.0, 0.0])     # camera vertical axis (optical y), the drift rotates about it
    b = np.zeros(6)
    P = np.eye(4)                       # product of the steps after the current one
    for S in steps[::-1]:
        A = adjoint(inv(P))
        d = float(np.linalg.norm(S[:3, 3]))
        g = np.concatenate([S[:3, :3].T @ e_y, np.zeros(3)])
        b += A @ g * d
        P = S @ P
    return b


@dataclass
class BiasedOdometryFactor:
    """
    Odometry between two consecutive keyframe poses of one rover, with the rover's yaw bias beta as a
    third unknown: "x_b sits where the bias-corrected odometry says, relative to x_a".

    The drift model gives z ≈ z_true @ exp(beta * b + random part), so the bias-free motion is
    z @ exp(-beta * b) and the residual is r = log(exp(beta * b) @ inv(z) @ inv(X_a) @ X_b), zero when
    X_b = X_a @ z @ exp(-beta * b). cov holds only the random part (odometry_covariance with
    bias_mode="ignore"): the bias is no longer noise but a variable shared by all segments of the rover.
    Linearized over the 13-vector (delta_a, delta_b, delta_beta). Stays on the rover.
    """
    z: np.ndarray       # (4,4) measured relative motion from keyframe a to keyframe b
    cov: np.ndarray     # (6,6) covariance of the random part of z, [rot, trans]
    b: np.ndarray       # (6,) odometry_bias_direction of the segment (per rad/m of bias)

    def residual(
        self,
        X_a: np.ndarray,
        X_b: np.ndarray,
        beta: float = 0.0
        ) -> np.ndarray:
        """
        X_a, X_b: (4,4) current guesses of the two keyframe poses (shared frame)
        beta:     current guess of the rover's yaw bias [rad/m]
        return:   (6,) log(exp(beta * b) @ inv(z) @ inv(X_a) @ X_b), [rot, trans]
        """
        return log(exp(beta * self.b) @ inv(self.z) @ inv(X_a) @ X_b)

    def jacobian(
        self,
        X_a: np.ndarray,
        X_b: np.ndarray,
        beta: float,
        eps: float
        ) -> np.ndarray:
        """
        Numeric Jacobian of the residual w.r.t. the 13-vector (delta_a, delta_b, delta_beta), central
        differences: right perturbations X @ exp(delta) for the poses, beta ± eps for the bias.
        Columns 0-5: delta_a, 6-11: delta_b, 12: delta_beta. Near the truth column 12 ≈ b.

        return: (6,13)
        """
        J = np.zeros((6, 13))
        for k in range(13):
            d = np.zeros(13); d[k] = eps
            r_plus = self.residual(X_a @ exp(d[:6]), X_b @ exp(d[6:12]), beta + d[12])
            r_minus = self.residual(X_a @ exp(-d[:6]), X_b @ exp(-d[6:12]), beta - d[12])
            J[:, k] = (r_plus - r_minus) / (2 * eps)
        return J

    def linearize(
        self,
        X_a: np.ndarray,
        X_b: np.ndarray,
        beta: float,
        eps: float = 1e-6
        ) -> tuple[np.ndarray, np.ndarray]:
        """
        Information form at (X_a, X_b, beta), over (delta_a, delta_b, delta_beta):
            eta = -J^T W r0   (13,)
            Lam =  J^T W J    (13,13), symmetric, rank 6
        with W = inv(cov), J = jacobian, r0 = residual.
        """
        r0 = self.residual(X_a, X_b, beta)
        W = np.linalg.inv(self.cov)
        J = self.jacobian(X_a, X_b, beta, eps)
        return -J.T @ W @ r0, J.T @ W @ J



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