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

    