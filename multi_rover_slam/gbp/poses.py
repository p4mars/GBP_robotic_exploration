""" GBP over one pose variable per keyframe (Phase C1).

Step 1: the keyframe grid. Keyframes are exactly the frames read_observations keeps
(frame % keyframe_step == 0), so every sighting links two existing pose variables.

Step 3: sightings on poses. A sighting at frame f links x_{i,k} and x_{j,k} (k = keyframe of f).
With c_i = c_j = I, ObservationFactor's prediction inv(F_i @ c_i) @ F_j @ c_j @ o_j becomes
inv(x_i) @ x_j @ o_j, the sighting between two camera poses. All sightings between the same two
variables (i saw j and j saw i in the same frame) are grouped into one factor node, ordered so the
lower rover's variable comes first; sightings made by the higher rover are flagged as swapped.

Step 4: graph structures and build. One PoseVariable per (rover, keyframe), one PairFactor node per
odometry segment (inside a rover) and per sighting group (between two rovers), a tight prior on rover 0's
first pose (it defines the shared frame) and a weak one on every other rover's first pose. linearize()
turns every node into a 12-D information-form Gaussian at the current means.

Step 5: GBP by synchronous flooding (iterate). Step 8 (C1b): the sweep schedule (sweep_round): per
rover a forward and a backward pass along the odometry chain, then one exchange over the sightings.
Same fixed point, but information crosses a whole chain per round instead of one hop per iteration.
run_gbp(schedule="flood" | "sweep") picks one.

N4 (bias_mode "variable"): one scalar yaw-bias variable per rover (PoseGraph.biases, BiasVariable), shared
by all its odometry segments. Odometry nodes then link (x_a, x_b, beta_i) with a 13-D Gaussian; the generic
node_message handles that layout. The "local" schedule (local_round) solves each rover's chain + bias
exactly and passes GBP messages only between rovers; "sweep" also supports biases (update_biases, damped)
but diverges on the recorded runs, because the bias-chain loops are strongly coupled.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .data import Observation, keyframe_step
from .factors import (
    BiasedOdometryFactor, ObservationFactor, OdometryFactor, PriorFactor, odometry_bias_direction,
    odometry_covariance,
)
from .gbp import Comm, Gaussian, damp, factor_message
from .lie import exp, inv


def keyframe_grid(
    n_frames: int,                  # frames per rover in the run (same for all rovers)
    step: int,                      # from keyframe_step
    include_last: bool = False      # also make the run's last frame a keyframe
    ) -> np.ndarray:                # (K,) int frame indices 0, step, 2·step, ...
    """
    Frame indices that become pose variables. Strictly increasing, starts at 0, all < n_frames.
    With include_last, n_frames - 1 is appended if it is not on the grid already; that keyframe gets
    odometry factors only (no sighting lands on it).
    """
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    frames = np.arange(0, n_frames, step)
    if include_last and frames[-1] != n_frames - 1:
        frames = np.append(frames, n_frames - 1)
    return frames


def keyframe_index(
    frames: np.ndarray,             # (K,) from keyframe_grid
    frame: int                      # a frame index, e.g. Observation.frame
    ) -> int:                       # k with frames[k] == frame
    """
    Exact lookup frame -> keyframe index. Raises ValueError for a frame that is not a keyframe:
    in C1 that can only be a bug (step or fps mismatch), so it must not be rounded silently.
    """
    k = int(np.searchsorted(frames, frame))     # first position with frames[k] >= frame
    if k == len(frames) or frames[k] != frame:
        raise ValueError(f"frame {frame} is not a keyframe")
    return k


def last_keyframe_index(
    frames: np.ndarray,             # (K,) from keyframe_grid
    query: np.ndarray               # (M,) frame indices, usually np.arange(n_frames)
    ) -> np.ndarray:                # (M,) int, keyframe index per query frame
    """
    For each query frame f: k of the last keyframe with frames[k] <= f.
    side="right" maps a frame that is exactly a keyframe to that keyframe (not the one before).
    frames[0] == 0, so every query >= 0 gets k >= 0; frames after the last keyframe get K-1.
    Used to rebuild full trajectories: est[f] = x[k] @ inv(odom[frames[k]]) @ odom[f].
    """
    return np.searchsorted(frames, query, side="right") - 1


# ====================================================================== Step 3: sightings on poses

SWAP = np.r_[6:12, 0:6]     # (δ_first, δ_second) -> (δ_second, δ_first) in a 12-vector

A_IDX = np.arange(0, 6)     # δ_a inside a node's Gaussian
B_IDX = np.arange(6, 12)    # δ_b
C_IDX = np.array([12])      # δβ (only on biased odometry nodes, N4)

# Damping of the bias messages (odometry node -> bias). The bias is a star over its rover's whole chain,
# which makes short, strongly coupled loops; undamped, those messages oscillate and diverge (synthetic
# scene: diverges at 0.3, converges at 0.5 in ~160 rounds). Only these messages are damped.
BIAS_DAMPING = 0.7

VarKey = tuple[int, int]    # (rover, k): one pose variable


@dataclass
class PoseSighting:
    """One sighting, attached to pose variables instead of rover frames."""
    frame: int                  # frame index in the run (a keyframe)
    k: int                      # keyframe index of that frame, the same for observer and target
    factor: ObservationFactor   # c_i = c_j = I, so it is evaluated on (x_{i,k}, x_{j,k})

    @property
    def observer_key(self) -> VarKey:
        return (self.factor.i, self.k)

    @property
    def target_key(self) -> VarKey:
        return (self.factor.j, self.k)


def swap_blocks(
    eta: np.ndarray,            # (12,) over (δ_first, δ_second)
    Lam: np.ndarray             # (12,12)
    ) -> tuple[np.ndarray, np.ndarray]:     # same Gaussian over (δ_second, δ_first)
    """
    Reorder a 12-D information-form Gaussian so its two 6-blocks change places.
    It is the same density, only the order of the unknowns changes: swapping twice gives it back.
    """
    return eta[SWAP], Lam[np.ix_(SWAP, SWAP)]


def build_pose_sightings(
    observations: list[Observation],    # from gbp.data.read_observations (RunData.observations)
    offsets: list[np.ndarray],          # per rover (3,): target point o_j in camera j (RunData.offsets)
    intrinsics: list[np.ndarray],       # per rover (3,3): K of rover i's camera (streams[i].K)
    frames: np.ndarray                  # (K,) from keyframe_grid
    ) -> list[PoseSighting]:
    """
    One PoseSighting per observation, with identity camera offsets.
    Raises ValueError (from keyframe_index) if a sighting is not on the keyframe grid.
    """
    I = np.eye(4)
    sightings = []
    for o in observations:
        if o.observer == o.target:
            raise ValueError(f"rover {o.observer} cannot sight itself (frame {o.frame})")
        factor = ObservationFactor(
            i=o.observer,
            j=o.target,
            c_i=I.copy(),
            c_j=I.copy(),
            o_j=offsets[o.target],
            K=intrinsics[o.observer],
            z=o.z,
            sigma=o.sigma,
        )
        sightings.append(PoseSighting(frame=o.frame, k=keyframe_index(frames, o.frame), factor=factor))
    return sightings


def group_sightings(
    sightings: list[PoseSighting]
    ) -> dict[tuple[VarKey, VarKey], list[tuple[ObservationFactor, bool]]]:
    """
    One entry per unordered variable pair: (key_a, key_b) -> [(factor, swapped), ...].
    key_a is the lower rover's variable. swapped is True when the observer is the higher rover,
    i.e. the factor's own order (observer, target) is (b, a). Insertion order follows the input.
    """
    groups: dict[tuple[VarKey, VarKey], list[tuple[ObservationFactor, bool]]] = defaultdict(list)
    for s in sightings:
        obs_key, tgt_key = s.observer_key, s.target_key
        swapped = obs_key[0] > tgt_key[0]
        key = (tgt_key, obs_key) if swapped else (obs_key, tgt_key)
        groups[key].append((s.factor, swapped))
    return dict(groups)


def linearize_oriented(
    measurements: list[tuple[ObservationFactor | OdometryFactor, bool]],  # a group, or [(odometry, False)]
    X_a: np.ndarray,            # (4,4) current mean of the first variable (lower rover)
    X_b: np.ndarray,            # (4,4) current mean of the second variable
    eps: float = 1e-6
    ) -> tuple[np.ndarray, np.ndarray]:     # (12,), (12,12) over (δ_a, δ_b)
    """
    Sum of the information-form Gaussians of all measurements of one node, in the node's order.
    A swapped sighting is linearized in its own order (observer = b first), then swapped back.
    Works for any measurement with linearize(X_first, X_second, eps), so odometry factors too.
    """
    eta = np.zeros(12)
    Lam = np.zeros((12, 12))
    for f, swapped in measurements:
        if swapped:
            e, L = swap_blocks(*f.linearize(X_b, X_a, eps))
        else:
            e, L = f.linearize(X_a, X_b, eps)
        eta += e
        Lam += L
    return eta, 0.5 * (Lam + Lam.T)


# ====================================================================== Step 4: graph structures and build

@dataclass
class PoseVariable:
    """x_{rover,k}: rover's camera pose at keyframe k, in the shared frame (rover 0's odom frame)."""
    rover: int
    k: int                      # keyframe index within the rover
    frame: int                  # frame index in the run, keyframes[k]
    mean: np.ndarray            # (4,4) x̄, current linearization point
    prior: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    belief: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    factor_ids: list[int] = field(default_factory=list)     # indices into PoseGraph.factors


@dataclass
class PairFactor:
    """
    One factor node between two pose variables, holding all measurements that link them.

    kind "odom": one OdometryFactor between x_{i,k} and x_{i,k+1}; stays on rover i.
    kind "obs":  the sightings of one unordered variable pair; a = lower rover, which owns the node,
                 so msg_to_b and inbox_b are the ones that cross the radio link.
    kind "odom" with c set (bias_mode "variable", N4): one BiasedOdometryFactor over (x_a, x_b, beta_c);
                 linear is then 13-D (A_IDX, B_IDX, C_IDX) and inbox_c / msg_to_c are 1-D.
    """
    a: int                      # variable index, first 6 of the 12-vector
    b: int                      # variable index, last 6
    kind: str                   # "odom" or "obs"
    measurements: list          # [(measurement, swapped)], measurement.linearize(X_first, X_second)
    linear: Gaussian = field(default_factory=lambda: Gaussian.zeros(12))   # over (δ_a, δ_b)
    inbox_a: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    inbox_b: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    msg_to_a: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    msg_to_b: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    c: int | None = None        # bias variable index (graph.biases) on biased odometry nodes, else None
    inbox_c: Gaussian = field(default_factory=lambda: Gaussian.zeros(1))
    msg_to_c: Gaussian = field(default_factory=lambda: Gaussian.zeros(1))


@dataclass
class BiasVariable:
    """
    beta_i: rover i's yaw bias [rad per metre driven], shared by all its odometry segments (N4).
    A scalar, so its tangent is the plain difference: beta = mean + δβ. Its Gaussians are 1-D.
    """
    rover: int
    mean: float                 # β̄, current linearization point [rad/m]
    prior_mean: float           # μ_β of the prior [rad/m]
    prior_sigma: float          # σ_β of the prior [rad/m]
    prior: Gaussian = field(default_factory=lambda: Gaussian.zeros(1))
    belief: Gaussian = field(default_factory=lambda: Gaussian.zeros(1))
    factor_ids: list[int] = field(default_factory=list)     # the rover's odometry nodes (graph.chains[rover])


@dataclass
class PoseGraph:
    variables: list[PoseVariable]
    factors: list[PairFactor]
    priors: list[PriorFactor]               # PriorFactor.var is a variable index here
    index: dict[VarKey, int]                # (rover, k) -> variable index
    chains: list[list[int]]                 # per rover: odometry factor ids, k = 0 .. K-2 in order
    keyframes: np.ndarray                   # (K,) frame index of each keyframe, shared by all rovers
    biases: list[BiasVariable] = field(default_factory=list)   # one per rover with bias_mode "variable"
    # N5 covariance pass: per rover, the weight its belief gives to messages from cross-rover nodes
    # (alpha / degree / CI, set by local_solve). None = plain GBP, every message counted once.
    cross_weight: list[float] | None = None


def segment_steps(
    odom: np.ndarray,           # (N,4,4) one rover's odometry
    f_a: int,                   # frame of the earlier keyframe
    f_b: int                    # frame of the later keyframe, f_b > f_a
    ) -> np.ndarray:            # (f_b - f_a, 4, 4) frame steps inv(odom[f]) @ odom[f+1]
    """The frame-to-frame steps between two keyframes, the input of odometry_covariance."""
    return np.array([inv(odom[f]) @ odom[f + 1] for f in range(f_a, f_b)])


def build_pose_graph_from(
    odom: list[np.ndarray],                 # per rover (N,4,4), camera pose in its own odom frame
    observations: list[Observation],        # sightings, all on the keyframe grid
    offsets: list[np.ndarray],              # per rover (3,), target point o_j in camera j
    intrinsics: list[np.ndarray],           # per rover (3,3), K of rover i's camera
    keyframes: np.ndarray,                  # (K,) from keyframe_grid
    F: list[np.ndarray],                    # per rover (4,4): odom_i -> shared frame (Phase A result)
    drift: dict,                            # trans_sigma, yaw_bias_deg_per_m, yaw_sigma_deg_per_m (missing = 0)
    *,
    bias_mode: str = "ignore",
    odom_floor: tuple[float, float] = (1e-4, 1e-3),
    prior_sigma: float = 1e-4,
    weak_prior_sigma: float = 10.0,
    bias_prior_sigma: float = float(np.deg2rad(0.5)),
    ) -> PoseGraph:
    """
    The C1 pose graph from plain arrays (build_pose_graph unpacks a RunData into this).

    Order: variables rover by rover, k ascending; factors: all odometry factors rover by rover,
    then the sighting nodes in group_sightings order. All Gaussians start at zero; call linearize().

    bias_mode "ignore" / "inflate": see odometry_covariance. "variable" (N4): one BiasVariable per rover
    (prior N(0, bias_prior_sigma²), rad/m) and every odometry node becomes (x_a, x_b, beta_i) with a
    BiasedOdometryFactor whose covariance is the random part only.
    """
    variable = bias_mode == "variable"
    n_rovers = len(odom)
    if len(F) != n_rovers:
        raise ValueError(f"{len(F)} frames F for {n_rovers} rovers")
    unplaced = [i for i, Fi in enumerate(F) if Fi is None]
    if unplaced:
        raise ValueError(f"rovers {unplaced} have no frame F (not connected to rover 0 in Phase A)")
    keyframes = np.asarray(keyframes)
    if len(keyframes) < 1 or keyframes[0] != 0 or np.any(np.diff(keyframes) <= 0):
        raise ValueError("keyframes must start at 0 and be strictly increasing")
    for i, o in enumerate(odom):
        if keyframes[-1] >= len(o):
            raise ValueError(f"rover {i}: keyframe {keyframes[-1]} beyond its {len(o)} odometry frames")

    # 1. variables, initialized from the Phase A frames: x̄ = F_i @ odom_i[f_k]
    variables: list[PoseVariable] = []
    index: dict[VarKey, int] = {}
    for i in range(n_rovers):
        for k, f in enumerate(keyframes):
            index[i, k] = len(variables)
            variables.append(PoseVariable(rover=i, k=k, frame=int(f), mean=F[i] @ odom[i][f]))

    factors: list[PairFactor] = []

    def add_factor(fn: PairFactor) -> int:
        fid = len(factors)
        factors.append(fn)
        variables[fn.a].factor_ids.append(fid)
        variables[fn.b].factor_ids.append(fid)
        return fid

    # 2. odometry factors along each rover's chain
    biases = [BiasVariable(rover=i, mean=0.0, prior_mean=0.0, prior_sigma=float(bias_prior_sigma))
              for i in range(n_rovers)] if variable else []
    chains: list[list[int]] = []
    for i in range(n_rovers):
        chain = []
        for k in range(len(keyframes) - 1):
            f_a, f_b = int(keyframes[k]), int(keyframes[k + 1])
            steps = segment_steps(odom[i], f_a, f_b)
            cov = odometry_covariance(
                steps,
                trans_sigma=drift.get("trans_sigma", 0.0),
                yaw_sigma_deg_per_m=drift.get("yaw_sigma_deg_per_m", 0.0),
                yaw_bias_deg_per_m=drift.get("yaw_bias_deg_per_m", 0.0),
                bias_mode="ignore" if variable else bias_mode,
                floor=odom_floor,
            )
            z = inv(odom[i][f_a]) @ odom[i][f_b]
            if variable:
                factor = BiasedOdometryFactor(z=z, cov=cov, b=odometry_bias_direction(steps))
                fid = add_factor(PairFactor(index[i, k], index[i, k + 1], "odom", [(factor, False)], c=i))
                biases[i].factor_ids.append(fid)
            else:
                factor = OdometryFactor(z=z, cov=cov)
                fid = add_factor(PairFactor(index[i, k], index[i, k + 1], "odom", [(factor, False)]))
            chain.append(fid)
        chains.append(chain)

    # 3. sighting nodes, one per unordered variable pair
    sightings = build_pose_sightings(observations, offsets, intrinsics, keyframes)
    for (key_a, key_b), measurements in group_sightings(sightings).items():
        if key_a not in index or key_b not in index:
            raise ValueError(f"sighting between {key_a} and {key_b}: rover id out of range")
        add_factor(PairFactor(index[key_a], index[key_b], "obs", measurements))

    # 4. gauge: tight prior x_{0,0} = I (odom_0[0] = I, so the shared frame is rover 0's odom frame);
    #    weak priors on the other first poses only keep their beliefs invertible early on
    priors = [PriorFactor(index[0, 0], np.eye(4), np.full(6, prior_sigma))]
    priors += [PriorFactor(index[i, 0], variables[index[i, 0]].mean.copy(), np.full(6, weak_prior_sigma))
               for i in range(1, n_rovers)]

    return PoseGraph(variables=variables, factors=factors, priors=priors, index=index,
                     chains=chains, keyframes=keyframes, biases=biases)


def build_pose_graph(
    data,                                    # RunData from gbp.data.load
    keyframes: np.ndarray,                   # (K,) from keyframe_grid
    F: list[np.ndarray],                     # per rover frame from Phase A's run_gbp
    drift: dict,                             # the drift kwargs data was loaded with
    **kwargs,                                # bias_mode, odom_floor, prior_sigma, weak_prior_sigma
    ) -> PoseGraph:
    """build_pose_graph_from with everything taken from a RunData."""
    return build_pose_graph_from(
        odom=data.odom,
        observations=data.observations,
        offsets=data.offsets,
        intrinsics=[s.K for s in data.streams],
        keyframes=keyframes,
        F=F,
        drift=drift,
        **kwargs,
    )


def linearize(
    graph: PoseGraph,
    eps: float = 1e-6
    ) -> None:
    """
    Linearize every prior and factor node at the current means (one Gauss-Newton step).
    Fills PoseVariable.prior / belief, BiasVariable.prior / belief and PairFactor.linear (12-D, or 13-D
    for biased odometry nodes), and resets all messages to zero,
    because messages computed around old means mean nothing at new ones.
    """
    V = graph.variables
    for v in V:
        v.prior = Gaussian.zeros(6)
    for p in graph.priors:
        eta, Lam = p.linearize(V[p.var].mean)
        V[p.var].prior = V[p.var].prior + Gaussian(eta, Lam)
    for v in V:
        v.belief = v.prior.copy()                   # no messages yet: belief = prior
    for bv in graph.biases:                         # prior ½ w (β̄ + δβ − μ)² as a Gaussian over δβ
        w = 1.0 / bv.prior_sigma ** 2
        bv.prior = Gaussian(np.array([w * (bv.prior_mean - bv.mean)]), np.array([[w]]))
        bv.belief = bv.prior.copy()

    for fn in graph.factors:
        if fn.c is None:
            eta, Lam = linearize_oriented(fn.measurements, V[fn.a].mean, V[fn.b].mean, eps)
        else:                                       # biased odometry: never swapped, 13-D
            (f, _), = fn.measurements
            eta, Lam = f.linearize(V[fn.a].mean, V[fn.b].mean, graph.biases[fn.c].mean, eps)
            Lam = 0.5 * (Lam + Lam.T)
        fn.linear = Gaussian(eta, Lam)
        fn.inbox_c = Gaussian.zeros(1)
        fn.msg_to_c = Gaussian.zeros(1)
        fn.inbox_a = Gaussian.zeros(6)
        fn.inbox_b = Gaussian.zeros(6)
        fn.msg_to_a = Gaussian.zeros(6)
        fn.msg_to_b = Gaussian.zeros(6)


# ====================================================================== Step 5: GBP on the pose graph

def is_informative(
    g: Gaussian                 # a 6-D belief (or message)
    ) -> bool:
    """
    True if g's precision is positive definite, so g.mean() and g.cov() are safe.
    Cholesky succeeds exactly for symmetric positive definite matrices, so zero, rank-deficient and
    slightly indefinite (round-off) precisions are all rejected. matrix_rank would accept round-off
    noise as "rank 6", because its tolerance is relative to the largest singular value.
    """
    try:
        np.linalg.cholesky(g.Lam)
    except np.linalg.LinAlgError:
        return False
    return True


def crosses_link(
    graph: PoseGraph,
    fn: PairFactor
    ) -> bool:
    """
    True if the node's two variables belong to different rovers, so its messages use the radio.
    Decided by rover, not by fn.kind: in C2, intra-robot loop closures are non-odometry nodes on one rover.
    """
    return graph.variables[fn.a].rover != graph.variables[fn.b].rover


def message_to(
    fn: PairFactor,
    v_id: int                   # variable index, fn.a or fn.b
    ) -> Gaussian:              # the 6-D message this node currently sends to v_id
    """
    msg_to_a or msg_to_b, whichever goes to v_id. Raises if v_id is not one of the node's variables.
    """
    if v_id == fn.a:
        return fn.msg_to_a
    if v_id == fn.b:
        return fn.msg_to_b
    raise ValueError(f"variable {v_id} is not connected to this node (a={fn.a}, b={fn.b})")


def node_message(
    linear: Gaussian,                               # the node's own Gaussian, 12-D or 13-D
    incoming: list[tuple[np.ndarray, Gaussian]],    # (index block, variable-to-node message) to add first
    keep: np.ndarray                                # index block of the receiving variable
    ) -> Gaussian:                                  # len(keep)-D message
    """
    Factor-to-variable message for a node with any number of variables: add what the other variables
    told the node (each into its block), then integrate everything except `keep` out (Schur complement,
    pseudo-inverse of the dropped block as in gbp.gbp.marginalize). For a 12-D node with one incoming
    block this is exactly gbp.gbp.factor_message.
    """
    g = linear.copy()
    for idx, msg in incoming:
        g.eta[idx] += msg.eta
        g.Lam[np.ix_(idx, idx)] += msg.Lam
    drop = np.setdiff1d(np.arange(len(g.eta)), keep)
    L_kk = g.Lam[np.ix_(keep, keep)]
    L_kd = g.Lam[np.ix_(keep, drop)]
    L_dd_inv = np.linalg.pinv(g.Lam[np.ix_(drop, drop)], rcond=1e-12, hermitian=True)
    eta = g.eta[keep] - L_kd @ L_dd_inv @ g.eta[drop]
    Lam = L_kk - L_kd @ L_dd_inv @ L_kd.T
    return Gaussian(eta, 0.5 * (Lam + Lam.T))


def _nodes(graph: PoseGraph, factor_ids) -> list[PairFactor]:
    """graph.factors, or only the nodes with the given indices."""
    return graph.factors if factor_ids is None else [graph.factors[fid] for fid in factor_ids]


def _weighted(g: Gaussian, w: float) -> Gaussian:
    """w · g in information form (eta and Lam scaled together: same mean, covariance / w)."""
    return g if w == 1.0 else Gaussian(w * g.eta, w * g.Lam)


def send_variable_messages(
    graph: PoseGraph,
    comm: Comm | None = None,
    factor_ids=None             # iterable of node indices; None = every node (flooding)
    ) -> None:
    """
    Every node (or every node in factor_ids) receives, from each of its two variables,
    "my belief minus what you told me".
    """
    V = graph.variables
    w = graph.cross_weight
    for fn in _nodes(graph, factor_ids):
        rover_a, rover_b = V[fn.a].rover, V[fn.b].rover
        crossing = crosses_link(graph, fn)
        # N5: a belief that weighted this node's message by w must subtract the weighted message
        w_a, w_b = (w[rover_a], w[rover_b]) if (w is not None and crossing) else (1.0, 1.0)
        fn.inbox_a = V[fn.a].belief - _weighted(fn.msg_to_a, w_a)      # always local (a owns the node)
        if not crossing  or  comm is None  or  comm.deliver(src=rover_b, dst=rover_a):
            fn.inbox_b = V[fn.b].belief - _weighted(fn.msg_to_b, w_b)  # b → a over the link
                                                        # dropped: inbox_b keeps its old value 
                                                        # (a stale message, GBP tolerates that)

def send_factor_messages(
    graph: PoseGraph,
    damping: float = 0.0,
    comm: Comm | None = None,
    factor_ids=None             # iterable of node indices; None = every node (flooding)
    ) -> None:
    """
    Every node (or every node in factor_ids) sends each of its variables a 6-D message: its own 12-D
    Gaussian plus what the other variable told it, with the other variable integrated out.
    """
    V = graph.variables
    for fn in _nodes(graph, factor_ids):
        rover_a, rover_b = V[fn.a].rover, V[fn.b].rover

        # to a: needs b's information; computed on rover a, stays there
        if fn.inbox_b.Lam.any():
            new = factor_message(fn.linear, incoming=fn.inbox_b, to_first=True) # Gaussian
            fn.msg_to_a = damp(new, old=fn.msg_to_a, beta=damping)

        # to b: needs a's information; computed on rover a, sent a → b
        if fn.inbox_a.Lam.any():
            if not crosses_link(graph, fn)  or  comm is None  or  comm.deliver(src=rover_a, dst=rover_b):
                new = factor_message(fn.linear, incoming=fn.inbox_a, to_first=False) # Gaussian
                fn.msg_to_b = damp(new, old=fn.msg_to_b, beta=damping)


def update_beliefs(
    graph: PoseGraph
    ) -> float:
    """
    belief_v = prior_v + Σ messages to v. Returns the largest change of a belief mean, or inf while
    any belief is not yet informative (the inner loop must not stop then).
    """
    largest = 0.0
    for v_id, v in enumerate(graph.variables):
        new = v.prior.copy()
        for fid in v.factor_ids:
            new = new + message_to(graph.factors[fid], v_id)

        if not is_informative(new):
            largest = np.inf                                # keep iterating, information hasn't arrived
        elif not is_informative(v.belief):
            largest = np.inf                                # first informative belief: no old mean to compare
        else:
            largest = max(largest, float(np.abs(new.mean() - v.belief.mean()).max()))

        v.belief = new
    return largest

    
def iterate(
    graph: PoseGraph,
    damping: float = 0.0,
    comm: Comm | None = None
    ) -> float:
    """
    Same three lines as Phase A: send_variable_messages, send_factor_messages, return update_beliefs.
    One call = one synchronous flooding iteration over the whole graph.
    """
    send_variable_messages(graph, comm)
    send_factor_messages(graph, damping, comm)
    return update_beliefs(graph)

def update_means(
    graph: PoseGraph
    ) -> float:
    """
    Gauss-Newton step: x̄_v ← x̄_v @ exp(δ_v) with δ_v = belief_v.mean(); bias means β̄ ← β̄ + δβ.
    Returns max |δ| over poses and biases.
    """
    bad = [(v.rover, v.k) for v in graph.variables if not is_informative(v.belief)]
    bad += [("bias", bv.rover) for bv in graph.biases if not is_informative(bv.belief)]
    if bad: 
        raise RuntimeError(f"beliefs not informative after the inner loop: {bad[:10]} ...")
    largest = 0.0
    for v in graph.variables:
        d = v.belief.mean()
        v.mean = v.mean @ exp(d)          # right perturbation, as in every factor's jacobian
        largest = max(largest, float(np.abs(d).max()))
    for bv in graph.biases:               # a scalar: plain addition
        d = float(bv.belief.mean()[0])
        bv.mean += d
        largest = max(largest, abs(d))
    return largest

# ====================================================================== Step 8 (C1b): sweep schedule

def _belief_means(graph: PoseGraph) -> list[np.ndarray | None]:
    """Current belief mean of every variable, None where the belief is not informative yet."""
    return [v.belief.mean() if is_informative(v.belief) else None for v in graph.variables]


def _set_message(graph: PoseGraph, fn: PairFactor, to_b: bool, new: Gaussian) -> None:
    """Replace one factor-to-variable message and update that variable's belief incrementally
    (belief += new - old), so the next node of the sweep already sees it."""
    v = graph.variables[fn.b if to_b else fn.a]
    old = fn.msg_to_b if to_b else fn.msg_to_a
    v.belief = v.belief + new - old
    if to_b:
        fn.msg_to_b = new
    else:
        fn.msg_to_a = new


def sweep_chain(
    graph: PoseGraph,
    chain: list[int],           # one rover's odometry node ids, k = 0 .. K-2 (graph.chains[i])
    backward: bool,             # False: x_0 -> x_{K-1}; True: x_{K-1} -> x_0
    damping: float = 0.0,
    ) -> None:
    """
    One pass along a rover's odometry chain. Forward, node (k, k+1) takes x_k's current belief (minus
    its own earlier message), sends to x_{k+1} and updates x_{k+1}'s belief at once, so information
    travels the whole chain in one pass instead of one hop per flooding iteration. Odometry nodes stay
    on their rover: no Comm. Biased odometry nodes (N4) also take the bias variable's current belief
    (minus their own earlier message) and integrate it out.
    """
    nodes = [graph.factors[fid] for fid in (reversed(chain) if backward else chain)]
    V = graph.variables
    for fn in nodes:
        if fn.c is not None:            # biased odometry: β's current belief minus this node's message
            fn.inbox_c = graph.biases[fn.c].belief - fn.msg_to_c
        if not backward:
            fn.inbox_a = V[fn.a].belief - fn.msg_to_a
            if fn.inbox_a.Lam.any():
                if fn.c is None:
                    new = factor_message(fn.linear, incoming=fn.inbox_a, to_first=False)
                else:
                    new = node_message(fn.linear, [(A_IDX, fn.inbox_a), (C_IDX, fn.inbox_c)], keep=B_IDX)
                _set_message(graph, fn, to_b=True, new=damp(new, old=fn.msg_to_b, beta=damping))
        else:
            fn.inbox_b = V[fn.b].belief - fn.msg_to_b
            if fn.inbox_b.Lam.any():
                if fn.c is None:
                    new = factor_message(fn.linear, incoming=fn.inbox_b, to_first=True)
                else:
                    new = node_message(fn.linear, [(B_IDX, fn.inbox_b), (C_IDX, fn.inbox_c)], keep=A_IDX)
                _set_message(graph, fn, to_b=False, new=damp(new, old=fn.msg_to_a, beta=damping))


def update_biases(
    graph: PoseGraph,
    rover: int,
    damping: float = BIAS_DAMPING
    ) -> None:
    """
    Every odometry node of the rover sends its bias variable a 1-D message (its 13-D Gaussian plus what
    both poses told it, poses integrated out); the bias belief becomes prior + the sum of these messages.
    The messages are damped (BIAS_DAMPING): the bias-chain loops diverge without it.
    Stays on the rover: no Comm. No-op if the graph has no bias variables.
    """
    if not graph.biases:
        return
    V = graph.variables
    bv = graph.biases[rover]
    belief = bv.prior.copy()
    for fid in bv.factor_ids:
        fn = graph.factors[fid]
        fn.inbox_a = V[fn.a].belief - fn.msg_to_a
        fn.inbox_b = V[fn.b].belief - fn.msg_to_b
        if fn.inbox_a.Lam.any() and fn.inbox_b.Lam.any():
            new = node_message(fn.linear, [(A_IDX, fn.inbox_a), (B_IDX, fn.inbox_b)], keep=C_IDX)
            fn.msg_to_c = damp(new, old=fn.msg_to_c, beta=damping)
        belief = belief + fn.msg_to_c
    bv.belief = belief


def _bias_belief(graph: PoseGraph, bv: BiasVariable) -> Gaussian:
    """prior + Σ messages of the bias variable's odometry nodes."""
    belief = bv.prior.copy()
    for fid in bv.factor_ids:
        belief = belief + graph.factors[fid].msg_to_c
    return belief


def sweep_round(
    graph: PoseGraph,
    damping: float = 0.0,
    comm: Comm | None = None,
    bias_damping: float = BIAS_DAMPING
    ) -> float:
    """
    One round of the C1b schedule: on every rover a forward and a backward sweep along its odometry
    chain (exact on the chain, a tree), then one flooding exchange over all other nodes (sightings,
    through Comm). With bias variables (N4), each rover's bias collects its odometry messages right after
    the rover's two sweeps (update_biases). Afterwards every belief (poses and biases) is recomputed from
    prior + messages (no drift from the incremental updates).

    Returns the largest change of a belief mean over the round, or inf while any belief is not yet
    informative (same contract as update_beliefs, so run_gbp can use either).
    """
    before = _belief_means(graph)
    before_bias = [float(bv.belief.mean()[0]) if is_informative(bv.belief) else None for bv in graph.biases]
    for rover, chain in enumerate(graph.chains):
        sweep_chain(graph, chain, backward=False, damping=damping)
        sweep_chain(graph, chain, backward=True, damping=damping)
        update_biases(graph, rover, max(damping, bias_damping))

    in_chain = {fid for chain in graph.chains for fid in chain}
    others = [fid for fid in range(len(graph.factors)) if fid not in in_chain]
    send_variable_messages(graph, comm, others)
    send_factor_messages(graph, damping, comm, others)

    largest = 0.0
    for v_id, v in enumerate(graph.variables):
        new = v.prior.copy()
        for fid in v.factor_ids:
            new = new + message_to(graph.factors[fid], v_id)
        v.belief = new
        if not is_informative(new) or before[v_id] is None:
            largest = np.inf
        else:
            largest = max(largest, float(np.abs(new.mean() - before[v_id]).max()))
    for bv, old in zip(graph.biases, before_bias):
        bv.belief = _bias_belief(graph, bv)
        if not is_informative(bv.belief) or old is None:
            largest = np.inf
        else:
            largest = max(largest, abs(float(bv.belief.mean()[0]) - old))
    return largest


# ====================================================================== N4: exact local solve per rover

def local_solve(
    graph: PoseGraph,
    rover: int,
    alpha: float = 1.0,         # N5: weight of the information from cross-rover nodes (1 = plain GBP)
    ci: bool = False            # N5: covariance intersection between own and cross-rover information
    ) -> None:
    """
    Exact inference inside one rover: its pose priors, the messages its poses currently receive from
    nodes outside its odometry chain (sightings), its odometry nodes and (with bias variables) its bias
    prior, solved jointly. Sets every pose belief of the rover (and its bias belief) to the exact local
    marginal.

    This is the rover as one cluster of a cluster graph: inside it inference is exact, between rovers
    messages still pass over the sighting nodes. On a plain chain it gives the same beliefs as a forward +
    backward sweep; with a bias variable the chain and the bias form loops that loopy GBP handles badly
    (the damped bias star diverges on the recorded runs), and the local solve removes them.
    Odometry-node messages are not used or updated; beliefs are no longer prior + Σ messages.

    N5 (covariance pass): the rover's information is split into own (priors, chain, bias prior, intra-rover
    nodes) and foreign (messages from cross-rover nodes). The solve uses
        alpha:  Λ = Λ_own + α Λ_foreign
        ci:     Λ = ω Λ_own + (1 − ω) Λ_foreign, ω ∈ (0, 1] maximizing log det Λ (covariance intersection)
    (η alike) and records the weight of the foreign messages in graph.cross_weight[rover], so that
    send_variable_messages subtracts each message with the weight it entered the belief with. With
    alpha = 1 and ci = False, graph.cross_weight is left untouched (plain GBP).
    """
    chain = graph.chains[rover]
    chain_set = set(chain)
    var_ids = [graph.index[rover, k] for k in range(len(graph.keyframes))]
    local = {v_id: n for n, v_id in enumerate(var_ids)}
    n_pose = 6 * len(var_ids)
    has_bias = bool(graph.biases)
    size = n_pose + (1 if has_bias else 0)
    eta, Lam = np.zeros(size), np.zeros((size, size))              # own
    eta_f, Lam_f = np.zeros(size), np.zeros((size, size))          # foreign (cross-rover nodes)

    for v_id in var_ids:
        s_ = slice(6 * local[v_id], 6 * local[v_id] + 6)
        g = graph.variables[v_id].prior
        gf = Gaussian.zeros(6)
        for fid in graph.variables[v_id].factor_ids:
            if fid in chain_set:
                continue
            fn = graph.factors[fid]
            if crosses_link(graph, fn):
                gf = gf + message_to(fn, v_id)
            else:
                g = g + message_to(fn, v_id)
        eta[s_] += g.eta
        Lam[s_, s_] += g.Lam
        eta_f[s_] += gf.eta
        Lam_f[s_, s_] += gf.Lam
    for fid in chain:
        fn = graph.factors[fid]
        idx = np.r_[6 * local[fn.a]:6 * local[fn.a] + 6, 6 * local[fn.b]:6 * local[fn.b] + 6]
        if fn.c is not None:
            idx = np.r_[idx, n_pose]
        eta[idx] += fn.linear.eta
        Lam[np.ix_(idx, idx)] += fn.linear.Lam
    if has_bias:
        bv = graph.biases[rover]
        eta[n_pose] += bv.prior.eta[0]
        Lam[n_pose, n_pose] += bv.prior.Lam[0, 0]

    w_own, w_for = 1.0, float(alpha)
    if ci:
        w_own = ci_weight(Lam, Lam_f)
        w_for = 1.0 - w_own
    if ci or alpha != 1.0:
        if graph.cross_weight is None:
            graph.cross_weight = [1.0] * len(graph.chains)
        graph.cross_weight[rover] = w_for
    eta = w_own * eta + w_for * eta_f
    Lam = w_own * Lam + w_for * Lam_f

    cov = np.linalg.inv(0.5 * (Lam + Lam.T))
    mu = cov @ eta
    for v_id in var_ids:
        s_ = slice(6 * local[v_id], 6 * local[v_id] + 6)
        L = np.linalg.inv(cov[s_, s_])
        L = 0.5 * (L + L.T)
        graph.variables[v_id].belief = Gaussian(L @ mu[s_], L)
    if has_bias:
        w = 1.0 / cov[n_pose, n_pose]
        graph.biases[rover].belief = Gaussian(np.array([w * mu[n_pose]]), np.array([[w]]))


def ci_weight(
    Lam_own: np.ndarray,        # (n,n) own information, positive definite
    Lam_for: np.ndarray,        # (n,n) foreign information, positive semi-definite (may be 0)
    iters: int = 40,
    w_min: float = 1e-3
    ) -> float:                 # ω ∈ [w_min, 1]
    """
    Covariance-intersection weight: ω maximizing log det(ω Λ_own + (1 − ω) Λ_foreign) (= minimizing the
    determinant of the fused covariance). log det is concave in ω, so a golden-section search finds the
    maximum. ω = 1 (foreign information ignored) when there is none or it does not pay off.
    """
    if not Lam_for.any():
        return 1.0

    def f(w: float) -> float:
        sign, logdet = np.linalg.slogdet(w * Lam_own + (1.0 - w) * Lam_for)
        return logdet if sign > 0 else -np.inf

    g = 0.5 * (np.sqrt(5.0) - 1.0)
    lo, hi = w_min, 1.0
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in range(iters):
        if f1 < f2:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2)
        else:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1)
    best = 0.5 * (lo + hi)
    return 1.0 if f(1.0) >= f(best) else best


def rover_neighbours(graph: PoseGraph) -> list[set[int]]:
    """Per rover, the other rovers it shares at least one cross-rover node with."""
    out: list[set[int]] = [set() for _ in graph.chains]
    for fn in graph.factors:
        ra, rb = graph.variables[fn.a].rover, graph.variables[fn.b].rover
        if ra != rb:
            out[ra].add(rb)
            out[rb].add(ra)
    return out


COV_METHODS = ("none", "alpha", "degree", "ci")


def rover_alphas(
    graph: PoseGraph,
    cov_method: str = "none",
    alpha: float = 1.0
    ) -> list[float]:
    """Per rover weight of cross-rover information for local_solve: 1 ("none", "ci"), alpha ("alpha"),
    1 / number of neighbouring rovers ("degree"; decentralized, each rover knows its neighbours)."""
    if cov_method not in COV_METHODS:
        raise ValueError(f"cov_method must be one of {COV_METHODS}, got {cov_method!r}")
    if cov_method == "alpha":
        return [float(alpha)] * len(graph.chains)
    if cov_method == "degree":
        return [1.0 / max(1, len(n)) for n in rover_neighbours(graph)]
    return [1.0] * len(graph.chains)


def local_round(
    graph: PoseGraph,
    damping: float = 0.0,
    comm: Comm | None = None,
    cov_method: str = "none",   # N5: "none" | "alpha" | "degree" | "ci" (see local_solve)
    alpha: float = 1.0          # N5: the weight for cov_method "alpha"
    ) -> float:
    """
    One round of the "local" schedule: an exact local_solve on every rover (using the sighting messages
    of the previous round), then one exchange over all non-chain nodes (sightings, through Comm).
    Returns the largest change of a belief mean (poses and biases), inf while any belief is singular.
    cov_method other than "none" is the N5 covariance pass (gbp.n5.covariance_pass).
    """
    before = _belief_means(graph)
    before_bias = [float(bv.belief.mean()[0]) if is_informative(bv.belief) else None for bv in graph.biases]
    alphas = rover_alphas(graph, cov_method, alpha)
    for rover in range(len(graph.chains)):
        local_solve(graph, rover, alpha=alphas[rover], ci=(cov_method == "ci"))

    largest = 0.0
    for v, old in zip(graph.variables, before):
        if old is None or not is_informative(v.belief):
            largest = np.inf
        else:
            largest = max(largest, float(np.abs(v.belief.mean() - old).max()))
    for bv, old in zip(graph.biases, before_bias):
        if old is None:
            largest = np.inf
        else:
            largest = max(largest, abs(float(bv.belief.mean()[0]) - old))

    in_chain = {fid for chain in graph.chains for fid in chain}
    others = [fid for fid in range(len(graph.factors)) if fid not in in_chain]
    send_variable_messages(graph, comm, others)
    send_factor_messages(graph, damping, comm, others)
    return largest


SCHEDULES = {"flood": iterate, "sweep": sweep_round, "local": local_round}


def run_gbp(
    graph: PoseGraph,
    outer: int = 20,                    # max Gauss-Newton steps
    inner: int = 2000,                  # max flooding iterations per step
    tol: float = 1e-10,                 # inner loop stops when update_beliefs < tol
    damping: float = 0.0,
    step_tol: float = 1e-8,             # outer loop stops when update_means < step_tol
    comm: Comm | None = None,
    history: list | None = None,        # appended per GN step: [x̄_v (4,4) for every variable]
    iterations: list | None = None,     # appended per GN step: inner iterations (flood) or rounds (sweep)
    schedule: str = "flood",            # "flood": iterate(); "sweep": sweep_round() (C1b); "local": local_round() (N4)
    bias_damping: float = BIAS_DAMPING, # damping of the bias messages (sweep with bias variables only)
) -> list[np.ndarray]:                  # final x̄_v, in variable order, (4,4) each
    """
    Gauss-Newton around GBP: linearize, run the inner loop until the beliefs stop changing, move the
    means, repeat. schedule picks the inner step; all have the same fixed point for the means. Bias
    variables (N4) need "local" (exact per rover; "sweep" works on small graphs but its damped bias
    messages diverge on the recorded runs); their estimates stay in graph.biases (mean, belief).
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {sorted(SCHEDULES)}, got {schedule!r}")
    if graph.biases and schedule == "flood":
        raise ValueError("bias variables (bias_mode 'variable') need schedule 'local' (or 'sweep')")
    step_fn = SCHEDULES[schedule]
    if schedule == "sweep":
        def step_fn(g, d, c):
            return sweep_round(g, d, c, bias_damping)
    for _ in range(outer):
        linearize(graph)
        for n_iter in range(1, inner + 1):
            change = step_fn(graph, damping, comm)
            if change < tol:
                break
        else:
            print(f"run_gbp: inner loop ({schedule}) not converged after {inner} steps (last change {change:.3g})")
        if iterations is not None: iterations.append(n_iter)
        step = update_means(graph)
        if history is not None: history.append([v.mean.copy() for v in graph.variables])
        if step < step_tol: break
    return [v.mean.copy() for v in graph.variables]
