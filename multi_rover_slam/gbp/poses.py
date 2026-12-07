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
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .data import Observation, keyframe_step
from .factors import ObservationFactor, OdometryFactor, PriorFactor, odometry_covariance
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


@dataclass
class PoseGraph:
    variables: list[PoseVariable]
    factors: list[PairFactor]
    priors: list[PriorFactor]               # PriorFactor.var is a variable index here
    index: dict[VarKey, int]                # (rover, k) -> variable index
    chains: list[list[int]]                 # per rover: odometry factor ids, k = 0 .. K-2 in order
    keyframes: np.ndarray                   # (K,) frame index of each keyframe, shared by all rovers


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
    ) -> PoseGraph:
    """
    The C1 pose graph from plain arrays (build_pose_graph unpacks a RunData into this).

    Order: variables rover by rover, k ascending; factors: all odometry factors rover by rover,
    then the sighting nodes in group_sightings order. All Gaussians start at zero; call linearize().
    """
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
    chains: list[list[int]] = []
    for i in range(n_rovers):
        chain = []
        for k in range(len(keyframes) - 1):
            f_a, f_b = int(keyframes[k]), int(keyframes[k + 1])
            cov = odometry_covariance(
                segment_steps(odom[i], f_a, f_b),
                trans_sigma=drift.get("trans_sigma", 0.0),
                yaw_sigma_deg_per_m=drift.get("yaw_sigma_deg_per_m", 0.0),
                yaw_bias_deg_per_m=drift.get("yaw_bias_deg_per_m", 0.0),
                bias_mode=bias_mode,
                floor=odom_floor,
            )
            factor = OdometryFactor(z=inv(odom[i][f_a]) @ odom[i][f_b], cov=cov)
            chain.append(add_factor(PairFactor(index[i, k], index[i, k + 1], "odom", [(factor, False)])))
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
                     chains=chains, keyframes=keyframes)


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
    Fills PoseVariable.prior / belief and PairFactor.linear, and resets all messages to zero,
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

    for fn in graph.factors:
        eta, Lam = linearize_oriented(fn.measurements, V[fn.a].mean, V[fn.b].mean, eps)
        fn.linear = Gaussian(eta, Lam)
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


def _nodes(graph: PoseGraph, factor_ids) -> list[PairFactor]:
    """graph.factors, or only the nodes with the given indices."""
    return graph.factors if factor_ids is None else [graph.factors[fid] for fid in factor_ids]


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
    for fn in _nodes(graph, factor_ids):
        rover_a, rover_b = V[fn.a].rover, V[fn.b].rover
        fn.inbox_a = V[fn.a].belief - fn.msg_to_a       # always local (a owns the node)
        if not crosses_link(graph, fn)  or  comm is None  or  comm.deliver(src=rover_b, dst=rover_a):
            fn.inbox_b = V[fn.b].belief - fn.msg_to_b   # b → a over the link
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
    Gauss-Newton step: x̄_v ← x̄_v @ exp(δ_v) with δ_v = belief_v.mean().
    Returns max |δ|.
    """
    bad = [(v.rover, v.k) for v in graph.variables if not is_informative(v.belief)]
    if bad: 
        raise RuntimeError(f"beliefs not informative after the inner loop: {bad[:10]} ...")
    largest = 0.0
    for v in graph.variables:
        d = v.belief.mean()
        v.mean = v.mean @ exp(d)          # right perturbation, as in every factor's jacobian
        largest = max(largest, float(np.abs(d).max()))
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
    on their rover: no Comm.
    """
    nodes = [graph.factors[fid] for fid in (reversed(chain) if backward else chain)]
    V = graph.variables
    for fn in nodes:
        if not backward:
            fn.inbox_a = V[fn.a].belief - fn.msg_to_a
            if fn.inbox_a.Lam.any():
                new = factor_message(fn.linear, incoming=fn.inbox_a, to_first=False)
                _set_message(graph, fn, to_b=True, new=damp(new, old=fn.msg_to_b, beta=damping))
        else:
            fn.inbox_b = V[fn.b].belief - fn.msg_to_b
            if fn.inbox_b.Lam.any():
                new = factor_message(fn.linear, incoming=fn.inbox_b, to_first=True)
                _set_message(graph, fn, to_b=False, new=damp(new, old=fn.msg_to_a, beta=damping))


def sweep_round(
    graph: PoseGraph,
    damping: float = 0.0,
    comm: Comm | None = None
    ) -> float:
    """
    One round of the C1b schedule: on every rover a forward and a backward sweep along its odometry
    chain (exact on the chain, a tree), then one flooding exchange over all other nodes (sightings,
    through Comm). Afterwards every belief is recomputed from prior + messages (no drift from the
    incremental updates).

    Returns the largest change of a belief mean over the round, or inf while any belief is not yet
    informative (same contract as update_beliefs, so run_gbp can use either).
    """
    before = _belief_means(graph)
    for chain in graph.chains:
        sweep_chain(graph, chain, backward=False, damping=damping)
        sweep_chain(graph, chain, backward=True, damping=damping)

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
    return largest


SCHEDULES = {"flood": iterate, "sweep": sweep_round}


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
    schedule: str = "flood",            # "flood": iterate(); "sweep": sweep_round() (C1b)
) -> list[np.ndarray]:                  # final x̄_v, in variable order, (4,4) each
    """
    Gauss-Newton around GBP: linearize, run the inner loop until the beliefs stop changing, move the
    means, repeat. schedule picks the inner step; both have the same fixed point.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {sorted(SCHEDULES)}, got {schedule!r}")
    step_fn = SCHEDULES[schedule]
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
