"""ESU and RAND-ESU: counting the 13 connected triads with igraph (RQ3).

Both use igraph's motifs_randesu (Wernicke 2006). ESU visits a search tree whose
leaves are the connected groups of 3 nodes, each found exactly once:
    level 1: the first node,   level 2: the second node,   level 3: the third node.

RAND-ESU visits the same tree, but cuts each branch at level d with probability
c_d, so every triad is reached with probability
    q = (1 - c1) * (1 - c2) * (1 - c3).
igraph returns the number of triads reached. We divide it by q, which gives an
unbiased estimate of the real count.

    G = igraph_graph(g.n, g.arcs)
    exact = count_esu(G)
    estimate = count_rand_esu(G, cut_prob=(0, 0, 0.9), seed=0)

Both return 16 numbers in the order of TRIAD_NAMES. The first three (003, 012,
102) are NaN: they are not connected, so ESU never sees them.
"""
import random
from functools import lru_cache

import igraph as ig
import numpy as np

from .triads import TRIAD_NAMES, triad_census


def igraph_graph(n, arcs):
    return ig.Graph(n=n, edges=np.asarray(arcs).tolist(), directed=True)


def count_esu(G):
    """Exact counts."""
    return _in_our_order(G.motifs_randesu(size=3))


def count_rand_esu(G, cut_prob, seed):
    """Estimated counts, already divided by q. Same seed -> same estimate."""
    random.seed(seed)                    # igraph takes its random numbers from this module
    reached = G.motifs_randesu(size=3, cut_prob=list(cut_prob))
    return _in_our_order(reached) / sampling_probability(cut_prob)


def sampling_probability(cut_prob):
    """q: the probability that RAND-ESU reaches a given triad."""
    if len(cut_prob) != 3 or not all(0 <= c < 1 for c in cut_prob):
        raise ValueError(f"cut_prob must be 3 numbers in [0, 1), not {cut_prob}")
    return float(np.prod([1 - c for c in cut_prob]))


@lru_cache(maxsize=1)
def igraph_class_names():
    """igraph numbers the 16 patterns in its own order. For each of its classes we
    build the 3-node graph and ask our triad census which pattern it is."""
    names = []
    for c in range(16):
        arcs = ig.Graph.Isoclass(3, c, directed=True).get_edgelist()
        names.append(TRIAD_NAMES[int(np.argmax(triad_census(3, arcs)))])
    assert sorted(names) == sorted(TRIAD_NAMES)
    return names


def _in_our_order(igraph_counts):
    count = dict(zip(igraph_class_names(), igraph_counts))
    return np.array([count[t] for t in TRIAD_NAMES], dtype=float)
