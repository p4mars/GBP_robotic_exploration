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

    def mean(self) -> np.ndarray:   # (d,) μ
        """
        solve for Lam @ mu = eta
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


@dataclass
class VariableNode:
    mean: np.ndarray                                                      # (4,4) F̄_k
    prior: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    belief: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    factor_ids: list[int] = field(default_factory=list)                   # indices into GBPGraph.factors


@dataclass
class FactorNode:
    """
    Ownership: the node belongs to the observer i (it holds i's measurements); 
    msg_to_i and inbox_i stay on rover i, msg_to_j and inbox_j cross the radio link.
    """
    i: int # observer rover
    j: int # target rover
    observations: list[ObservationFactor]  # all obs of this (i, j) pair
    linear: Gaussian = field(default_factory=lambda: Gaussian.zeros(12)) # 12-D: over (δ_i, δ_j)
    inbox_i: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    inbox_j: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    msg_to_i: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))
    msg_to_j: Gaussian = field(default_factory=lambda: Gaussian.zeros(6))


@dataclass
class GBPGraph:
    variables: list[VariableNode]
    factors: list[FactorNode]
    priors: list[PriorFactor]


@dataclass
class Comm:
    drop_prob: float = 0.0
    seed: int = 0
    sent: dict = field(default_factory=lambda: defaultdict(int))
    dropped: int = 0

    def __post_init__(self) -> None:
        # depends on seed, so it can't be a field default
        self.rng = np.random.default_rng(self.seed)

    def deliver(
        self,
        src: int,   # sending rover
        dst: int    # receiving rover
    ) -> bool:
        """
        Simulated radio link: True if the message src -> dst arrives.
        Dropped messages are counted. Delivered ones are counted per directed pair.
        """
        if self.rng.random() < self.drop_prob:
            self.dropped += 1
            return False
        self.sent[(src, dst)] += 1
        return True

        
def build_graph(
    obs_factors: list[ObservationFactor],
    priors: list[PriorFactor],
    F_init: list[np.ndarray]
) -> GBPGraph:
    """
    - one VariableNode per rover (mean = copy of F_init[k])
    - one FactorNode per ordered (observer i, target j) pair holding all its observations,
      linked via factor_ids
    Gaussians start at zero and priors are stored unchanged.
    """

    # init VariableNodes
    variables = [
        VariableNode(
            mean=np.array(F, dtype=float, copy=True),
            # prior and belief initialized as Gaussian.zeros(6)
            # factor_ids initialized as empty list
            )
        for F in F_init
        ]
    
    by_pair: dict[
        tuple[int, int],
        list[ObservationFactor]
        ] = {}

    for f in obs_factors:
        by_pair.setdefault((f.i, f.j), []).append(f)

    # init FactorNodes
    factors = []
    for k, ((i, j), obs) in enumerate(by_pair.items()):
        factors.append(
            FactorNode(
                i,  # observing rover index
                j,  # target rover index
                obs # ObservationFactors hold all the measurements
            )
        )
        variables[i].factor_ids.append(k)
        variables[j].factor_ids.append(k)

    return GBPGraph(
        variables=variables,
        factors=factors,
        priors=priors
    )

def linearize(
    graph: GBPGraph
) -> None:
    """
    Linearize every prior and observation factor at the current means F̄_k (one Gauss-Newton step).
    Fills VariableNode.prior/belief and FactorNode.linear, and resets all messages to zero,
    because messages from an old linearization point mean nothing at the new one.
    """
    V = graph.variables                                         # list[VariableNode], one per rover

    # priors -> 6-D Gaussian on the rover's own tangent δ_k
    for rover in V:
        rover.prior = Gaussian.zeros(6)                         # forget the old linearization
    for p in graph.priors:                                      # p: PriorFactor
        eta, Lam = p.linearize(V[p.var].mean)                   # (6,), (6,6) at the current F̄_k
        V[p.var].prior = V[p.var].prior + Gaussian(eta, Lam)    # several priors on one rover simply add
    for rover in V:
        rover.belief = rover.prior.copy()                       # no messages yet: belief = prior

    # observation factors -> one 12-D Gaussian per pair node, over (δ_i, δ_j)
    for fn in graph.factors:                                    # fn: FactorNode
        fn.linear = Gaussian.zeros(12)
        for f in fn.observations:                               # f: ObservationFactor of this (i, j) pair
            eta, Lam = f.linearize(V[fn.i].mean, V[fn.j].mean)  # (12,), (12,12)
            fn.linear = fn.linear + Gaussian(eta, Lam)          # product of factors = sum in info form

        # reset messages: they were computed around the old means
        fn.inbox_i = Gaussian.zeros(6)
        fn.inbox_j = Gaussian.zeros(6)
        fn.msg_to_i = Gaussian.zeros(6)
        fn.msg_to_j = Gaussian.zeros(6)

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
        Lam=0.5 * (Lam_marg + Lam_marg.T),  # symmetry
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

def factor_message(
    linear: Gaussian,       # (12,12) the factor's own infortmation
    incoming: Gaussian,     # (6,6) what the other rover believes minus what this factor told it
    to_first: bool          # True: message to i, False: message to j
) -> Gaussian:              # message
    """
    Takes the observing rover's own information about (delta_i, delta_j), adds what the 
    other rover currently believes about itself, then integrates the other rover out
    """

    keep = FIRST if to_first else SECOND    # slice
    other = SECOND if to_first else FIRST   # slice

    g = linear.copy()
    g.eta[other] += incoming.eta
    g.Lam[other, other] += incoming.Lam

    return marginalize(
        g=g,
        keep=keep
    )

def joint_system(
    graph: GBPGraph
) -> Gaussian:
    """
    One big Gaussian over all 6n step numbers.
    Not used by gbp, ground truth for testing
    """
    # init empty Gaussian over all rovers
    joint_gaussian = Gaussian.zeros(6 * len(graph.variables))

    # add each rover's prior on its diagonal block
    for k, rover in enumerate(graph.variables):
        s = slice(6*k, 6*k + 6)
        joint_gaussian.eta[s] += rover.prior.eta
        joint_gaussian.Lam[s, s] += rover.prior.Lam
    
    # add summed relative measurements into the (i, j) rows/cols
    for factor_node in graph.factors:
        i, j = factor_node.i, factor_node.j   # observer, target
        idx = np.r_[6*i:6*i + 6, 6*j:6*j + 6] # (12,) int: rows of δ_i, then rows of δ_j in joint_gaussian
        joint_gaussian.eta[idx] += factor_node.linear.eta
        joint_gaussian.Lam[np.ix_(idx, idx)] += factor_node.linear.Lam # np.ix_() -> block from diagonals

    return joint_gaussian

def update_beliefs(
    graph: GBPGraph
) -> float: # the "change"
    """
    Each rover combines its prior with every message its factors sent it.
    gbp belief: belief_k.
 = prior_k + Σ msg_to_k
    """
    largest_change = 0.0
    for k, rover in enumerate(graph.variables):     # rover: VariableNode
        new_belief = rover.prior.copy()             # new_belief: Gaussian

        for fid in rover.factor_ids: 
            factor_node = graph.factors[fid]        # factor_node: FactorNode

            if factor_node.i == k:
                new_belief = new_belief + factor_node.msg_to_i
            
            if factor_node.j == k:
                new_belief = new_belief + factor_node.msg_to_j

        change = (                                  # belief.mean(): (6,) vector
            np.abs(new_belief.mean() - rover.belief.mean())
            ).max()
        largest_change = max(
            float(change),
            largest_change
            )
        
        rover.belief = new_belief

    return largest_change

def send_variable_messages(
    graph: GBPGraph,
    comm: Comm | None = None
) -> None:
    """
    Each rover tells each of its factors "my belief, minus what you told me". 
    Subtracting prevents a factor from hearing its own message echoed back and counting it twice.
    """
    for factor_node in graph.factors:
        i, j = factor_node.i, factor_node.j
        factor_node.inbox_i = graph.variables[i].belief - factor_node.msg_to_i

        if comm is None or comm.deliver(j, i):
            factor_node.inbox_j = graph.variables[j].belief - factor_node.msg_to_j

def send_factor_messages(
    graph: GBPGraph,
    damping: float = 0.0,
    comm: Comm | None = None
) -> None:
    """
    Each FactorNode sends Gaussian messages to k using factor_node.msg_to_{k}
    """
    for factor_node in graph.factors:           # FactorNode

        if factor_node.inbox_j.Lam.any():       # FactorNode
            message_gaussian = factor_message(  # Gaussian
                linear=factor_node.linear,      # Gaussian
                incoming=factor_node.inbox_j,   # Gaussian
                to_first=True
            )
            factor_node.msg_to_i = damp(
                new=message_gaussian,           # Gaussian
                old=factor_node.msg_to_i,       # Gaussian
                beta=damping                    # float
            )

        if comm is None or comm.deliver(factor_node.i, factor_node.j):
            message_gaussian = factor_message(  # Gaussian
                linear=factor_node.linear,      # Gaussian
                incoming=factor_node.inbox_i,   # Gaussian
                to_first=False
            )
            factor_node.msg_to_j = damp(
                new=message_gaussian,           # Gaussian
                old=factor_node.msg_to_j,       # Gaussian
                beta=damping                    # float
            )

def iterate(  
    graph: GBPGraph,
    damping: float = 0.0,
    comm: Comm | None = None
) -> float:
    send_variable_messages(graph, comm)
    send_factor_messages(graph, damping, comm)
    return update_beliefs(graph)

def update_means(
    graph:GBPGraph
) -> float:
    """
    Gauss-Newton step:
    Every rover moves its linearization point by the mean of its belief.
    """
    largest_change = 0.0
    for rover in graph.variables:
        d = rover.belief.mean()             # (6,) step delta_k
        new_mean = rover.mean @ exp(d)      # (4,4) right perturbation

        largest_change = max(
            float((np.abs(d)).max()),
            largest_change
            )
        
        rover.mean = new_mean

    return largest_change

def run_gbp(
    graph: GBPGraph,
    outer: int = 20,                # max Gauss-Newton steps
    inner: int = 2000,              # max GBP iterations per step
    tol: float = 1e-10,             # inner loop break
    damping: float = 0.0,           # for iterate()
    step_tol: float = 1e-8,         # outer loop break
    comm: Comm | None = None,       # Comm
    history: list | None = None     # [(d,), ...] means
) -> list[np.ndarray]:
    """
    """
    # history = []
    for _ in range(outer): # Gauss-Newton-step
        linearize(graph)
        
        for gbp_iteration in range(inner):
            largest_belief_change = iterate(
                graph=graph,
                damping=damping,
                comm=comm
            )

            if largest_belief_change < tol:
                break

        largest_mean_change = update_means(graph)

        if history is not None:
            history.append(
                [v.mean.copy() for v in graph.variables]   
            )

        if largest_mean_change < step_tol:
            break


    return [rover.mean.copy() for rover in graph.variables]