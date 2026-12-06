""" Lie algebra.
Why poses need special handling: a rover pose (rotation + position) 
isn't an ordinary vector.

You can't just add two poses or average them, because rotations wrap around:
350° + 20° is 10°, not 370°, and a rotation matrix stops being a valid 
rotation once you add numbers to its entries. 

Mathematically, poses form a curved space called SE(3), and rotations alone 
form SO(3). Both are Lie groups. 
"""

import numpy as np
from scipy.spatial.transform import Rotation

def exp(delta: np.ndarray) -> np.ndarray:
    """
    Turns a small 6-vector into a pose change (a 4x4 matrix). 
    Used as F_new = F @ exp(delta)
    """
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix()
    T[:3, 3] = delta[3:]
    return T

def log(T: np.ndarray) -> np.ndarray:
    """
    Inverse to exp. It turns a pose difference back into a 6-vector, 
    e.g. to measure how far apart two poses are
    """
    return np.concatenate([
        Rotation.from_matrix(T[:3, :3]).as_rotvec(),
        T[:3, 3]
        ])

def inv(T: np.ndarray) -> np.ndarray:
    """
    Inverse of a rigid transform
    """
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti

def hat(w: np.ndarray) -> np.ndarray:
    """
    Skew-symmetric matrix of a 3-vector: hat(w) @ b == np.cross(w, b).

    w:      (3,) any 3-vector
    return: (3,3) [[0, -w2, w1], [w2, 0, -w0], [-w1, w0, 0]]
    """
    skew = [
        [ 0,    -w[2],  w[1]],
        [ w[2], 0,      -w[0]],
        [-w[1], w[0],   0 ]
    ]
    return np.array(skew)


def adjoint(T: np.ndarray) -> np.ndarray:
    """
    Adjoint of a rigid transform for 6-vectors ordered [rot, trans] (same order as exp / log).

    Moves a small perturbation from one side of T to the other:
        T @ exp(xi) == exp(adjoint(T) @ xi) @ T          (first order)
        exp(xi) @ T == T @ exp(adjoint(inv(T)) @ xi)
    Layout: [[R, 0], [hat(t) @ R, R]]. Correct to first order for our exp, which is not the exact
    SE(3) exponential but agrees with it to first order.

    T:      (4,4) rigid transform
    return: (6,6)
    """
    R = T[:3, :3]
    t = T[:3, 3]
    Ad_T = [
        [ R,          np.zeros((3, 3)) ],
        [ hat(t) @ R, R                ]
    ]
    return np.block(Ad_T)   # assembles the 3x3 blocks into one (6,6); np.array would give (2,2,3,3)