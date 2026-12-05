"""Triad census: how many groups of 3 nodes form each of the 16 possible patterns.

The 16 patterns use the "MAN" code of Holland and Leinhardt: the three digits are
the number of Mutual, Asymmetric (one-way) and Null pairs among the three nodes,
and a letter distinguishes patterns with the same digits. With nodes A, B, C:

    003  no links                     201  A<->B<->C
    012  A->B                         120D A<-B->C, A<->C
    102  A<->B                        120U A->B<-C, A<->C
    021D A<-B->C   (out-star)         120C A->B->C, A<->C
    021U A->B<-C   (in-star)          210  A->B<->C, A<->C
    021C A->B->C   (chain)            300  A<->B<->C, A<->C  (all mutual)
    111D A<->B<-C
    111U A<->B->C
    030T A->B<-C, A->C  (transitive triangle)
    030C A<-B<-C, A->C  (cycle)

(names and order as in the igraph documentation). The first three are not
connected; the other 13 are the 3-node motifs of the project.

Backends:
    "igraph"   : igraph's triad_census, fast (pip install python-igraph). Default.
    "networkx" : networkx's triadic_census, slow; an independent implementation,
                 used to cross-check igraph.
    "brute"    : looks at every group of 3 nodes; only for tiny graphs (tests).
"""
from itertools import combinations, permutations

import numpy as np

TRIAD_NAMES = ["003", "012", "102", "021D", "021U", "021C", "111D", "111U",
               "030T", "030C", "201", "120D", "120U", "120C", "210", "300"]
CONNECTED = TRIAD_NAMES[3:]              # the 13 connected patterns (motifs)
CONNECTED_TRIADS = CONNECTED             # same list, name used on branch Eddi-AlgA

# One-line description of each pattern (Eduardo's labels, branch Eddi-AlgA src/triads.py)
TRIAD_DESCRIPTIONS = {
    "003": "Three isolated nodes",
    "012": "One directed edge and an isolated node",
    "102": "One mutual pair and an isolated node",
    "021D": "Two edges from one node to the other two",
    "021U": "Two edges from two nodes to the same node",
    "021C": "Directed path of two edges",
    "111D": "Mutual pair with an edge into the pair from the third node",
    "111U": "Mutual pair with an edge from the pair to the third node",
    "030T": "Transitive tournament: A->B, B->C, A->C",
    "030C": "Directed 3-cycle: A->B->C->A",
    "201": "Two mutual pairs sharing a node",
    "120D": "Mutual pair with two edges from the third node into the pair",
    "120U": "Mutual pair with two edges from the pair to the third node",
    "120C": "Mutual pair and two edges forming a directed cycle",
    "210": "Two mutual pairs and one additional directed edge",
    "300": "Three mutual pairs",
}


# --------------------------------------------------------------------------
# Triad census
# --------------------------------------------------------------------------
def triad_census(n, arcs, backend="igraph"):
    """Counts of the 16 triad patterns, as an array in the order of TRIAD_NAMES.

    n    : number of nodes (nodes are 0..n-1; isolated nodes count too)
    arcs : array (m, 2) of arcs u -> v, without self-loops or duplicates
    """
    arcs = np.asarray(arcs)
    if backend == "igraph":
        import igraph as ig
        G = ig.Graph(n=n, edges=[tuple(e) for e in arcs.tolist()], directed=True)
        # igraph returns the 16 counts in the order of TRIAD_NAMES
        return np.array(list(G.triad_census()), dtype=np.int64)
    if backend == "networkx":
        import networkx as nx
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        G.add_edges_from(arcs.tolist())
        tc = nx.triadic_census(G)
        return np.array([tc[name] for name in TRIAD_NAMES], dtype=np.int64)
    if backend == "brute":
        return brute_force_census(n, arcs)
    raise ValueError(f"unknown backend {backend!r}")


def census_of_split(n, M, O, backend="igraph"):
    """Triad census of a graph given as mutual pairs M and one-way arcs O."""
    arcs = np.vstack([M, M[:, ::-1], O])
    return triad_census(n, arcs, backend)


# --------------------------------------------------------------------------
# Brute force (only for tiny graphs): the reference used in the tests
# --------------------------------------------------------------------------
# One example of each pattern on nodes A=0, B=1, C=2, written exactly as in the
# list at the top of this file.
_EXAMPLES = {
    "003": [],
    "012": [(0, 1)],
    "102": [(0, 1), (1, 0)],
    "021D": [(1, 0), (1, 2)],
    "021U": [(0, 1), (2, 1)],
    "021C": [(0, 1), (1, 2)],
    "111D": [(0, 1), (1, 0), (2, 1)],
    "111U": [(0, 1), (1, 0), (1, 2)],
    "030T": [(0, 1), (2, 1), (0, 2)],
    "030C": [(1, 0), (2, 1), (0, 2)],
    "201": [(0, 1), (1, 0), (1, 2), (2, 1)],
    "120D": [(1, 0), (1, 2), (0, 2), (2, 0)],
    "120U": [(0, 1), (2, 1), (0, 2), (2, 0)],
    "120C": [(0, 1), (1, 2), (0, 2), (2, 0)],
    "210": [(0, 1), (1, 2), (2, 1), (0, 2), (2, 0)],
    "300": [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)],
}
_PAIRS = [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)]   # the 6 possible arcs


def _canonical(arc_set):
    """A code that is the same for all relabellings of the same 3-node pattern."""
    codes = []
    for perm in permutations(range(3)):
        relabelled = {(perm[u], perm[v]) for (u, v) in arc_set}
        codes.append(sum(1 << i for i, p in enumerate(_PAIRS) if p in relabelled))
    return min(codes)


_NAME_OF_CODE = {_canonical(set(arcs)): name for name, arcs in _EXAMPLES.items()}
assert len(_NAME_OF_CODE) == 16, "the 16 examples must be different patterns"


def brute_force_census(n, arcs):
    """Look at every group of 3 nodes and classify it (O(n^3): tiny graphs only)."""
    arc_set = set(map(tuple, np.asarray(arcs).tolist()))
    index = {name: i for i, name in enumerate(TRIAD_NAMES)}
    counts = np.zeros(16, dtype=np.int64)
    for trio in combinations(range(n), 3):
        local = {(trio.index(u), trio.index(v)) for (u, v) in _possible_arcs(trio) if (u, v) in arc_set}
        counts[index[_NAME_OF_CODE[_canonical(local)]]] += 1
    return counts


def _possible_arcs(trio):
    a, b, c = trio
    return [(a, b), (b, a), (b, c), (c, b), (a, c), (c, a)]


# --------------------------------------------------------------------------
# z-scores
# --------------------------------------------------------------------------
def z_scores(real, random_counts):
    """z-score of each triad: (real - mean of random) / std of random.

    real          : array (16,) census of the real graph
    random_counts : array (P, 16) census of the P random graphs
    Triads whose count is the same in every random graph (std = 0) get NaN.
    """
    random_counts = np.asarray(random_counts, dtype=float)
    mean = random_counts.mean(axis=0)
    std = random_counts.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.asarray(real) - mean) / std
    z[std == 0] = np.nan
    return z, mean, std


def significance_profile(z, names=CONNECTED):
    """Significance profile of Milo et al. (2004): the z-scores of the connected
    triads divided by their Euclidean norm (removes the effect of network size)."""
    idx = [TRIAD_NAMES.index(t) for t in names]
    zc = np.nan_to_num(np.asarray(z)[idx])
    norm = np.sqrt(np.sum(zc ** 2))
    return zc / norm if norm > 0 else zc
