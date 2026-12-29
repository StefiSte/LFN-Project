"""A fast exact triad census: list only the triangles, count the rest with degrees.

igraph looks at every group of 3 connected nodes. In our networks most of them
are OPEN triads (3 nodes, only 2 pairs linked), and those can be counted without
looking at them one by one:

  1. A "wedge" is a node (the centre) with 2 of its neighbours. A node with d
     neighbours is the centre of d * (d - 1) / 2 wedges, so the total number of
     wedges only needs the degrees.
  2. A wedge is either an open triad, or a corner of a triangle.
  3. Every triangle has 3 corners, so it was counted 3 times as a wedge.

  => open triads = all wedges - corners of the triangles.

With directions the idea is the same, but every node has three degrees (mutual,
outgoing, incoming) and there are 6 kinds of wedge, one for each open triad.
The result is exact: same 16 numbers as igraph (checked in Tests/test_triads.py).

Cost: O(n + m * d), where d is the largest number of neighbours that come after
a node in the order by degree. d is small even in networks with big hubs: this
is the standard trick to list triangles, and it gives O(m^1.5) in the worst case.

Used through src/triads.py:  triad_census(n, arcs, backend="fast")
"""
from itertools import product

import numpy as np

from .triads import _NAME_OF_CODE, TRIAD_NAMES, _canonical

try:                                    # without numba the same code runs, but slowly
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda f: f

INDEX = {name: i for i, name in enumerate(TRIAD_NAMES)}

# How two linked nodes x, y are connected, seen from x.
OUT, IN, MUTUAL = 1, 2, 3               # x -> y,  y -> x,  x <-> y
REVERSED = {OUT: IN, IN: OUT, MUTUAL: MUTUAL}        # the same link seen from y

# Kind of open triad, from the two links of the centre of the wedge.
WEDGE_NAME = {
    (OUT, OUT): "021D", (IN, IN): "021U", (OUT, IN): "021C",
    (IN, MUTUAL): "111D", (OUT, MUTUAL): "111U", (MUTUAL, MUTUAL): "201",
}


def fast_census(n, M, O):
    """Counts of the 16 triads (order of TRIAD_NAMES) of the graph with mutual
    pairs M and one-way arcs O (arrays with 2 columns, as in DirectedGraph)."""
    M = np.asarray(M, dtype=np.int64).reshape(-1, 2)
    O = np.asarray(O, dtype=np.int64).reshape(-1, 2)
    count = {name: 0 for name in TRIAD_NAMES}

    # 1. all the wedges, from the three degrees of every node
    mutual = np.bincount(M.ravel(), minlength=n)
    out = np.bincount(O[:, 0], minlength=n)
    in_ = np.bincount(O[:, 1], minlength=n)
    count["021D"] = int(np.sum(out * (out - 1) // 2))         # A <- B -> C
    count["021U"] = int(np.sum(in_ * (in_ - 1) // 2))         # A -> B <- C
    count["021C"] = int(np.sum(in_ * out))                    # A -> B -> C
    count["111D"] = int(np.sum(mutual * in_))                 # A <-> B <- C
    count["111U"] = int(np.sum(mutual * out))                 # A <-> B -> C
    count["201"] = int(np.sum(mutual * (mutual - 1) // 2))    # A <-> B <-> C

    # 2. the triangles, grouped by the kinds of their three links; each triangle
    #    is added to its class, and its three corners are removed from the wedges
    triangles = _list_triangles(*_neighbour_lists(n, M, O, mutual + out + in_))
    for uv, uw, vw in product((OUT, IN, MUTUAL), repeat=3):
        t = int(triangles[uv, uw, vw])
        if t > 0:
            count[_triangle_name(uv, uw, vw)] += t
            count[_wedge_name(uv, uw)] -= t                          # corner u
            count[_wedge_name(REVERSED[uv], vw)] -= t                # corner v
            count[_wedge_name(REVERSED[uw], REVERSED[vw])] -= t      # corner w

    # 3. the three unconnected triads. A mutual pair is in n - 2 triads, one for
    #    each third node: those that are not 102 are connected triads, counted
    #    once for every mutual pair they contain (the first digit of their name).
    #    The same holds for 012, with the one-way arcs and the second digit.
    connected = TRIAD_NAMES[3:]
    count["102"] = len(M) * (n - 2) - sum(int(t[0]) * count[t] for t in connected)
    count["012"] = len(O) * (n - 2) - sum(int(t[1]) * count[t] for t in connected)
    count["003"] = n * (n - 1) * (n - 2) // 6 - sum(count.values())
    return np.array([count[name] for name in TRIAD_NAMES], dtype=np.int64)


def _wedge_name(link1, link2):
    return WEDGE_NAME[min(link1, link2), max(link1, link2)]


def _triangle_name(uv, uw, vw):
    """Name of the closed triad with these three links (nodes u=0, v=1, w=2)."""
    arcs = set()
    for x, y, link in ((0, 1, uv), (0, 2, uw), (1, 2, vw)):
        if link in (OUT, MUTUAL):
            arcs.add((x, y))
        if link in (IN, MUTUAL):
            arcs.add((y, x))
    return _NAME_OF_CODE[_canonical(arcs)]


def _neighbour_lists(n, M, O, degree):
    """For every node, the list of its neighbours that come AFTER it in the order
    by degree. This way every triangle is found once, from its first node, and
    the hubs (last in the order) have short lists.

    Returns start, neighbour, link: the neighbours of u are
    neighbour[start[u]:start[u + 1]], and link says how u is connected to them."""
    position = np.empty(n, dtype=np.int64)
    position[np.argsort(degree, kind="stable")] = np.arange(n)

    x = position[np.concatenate([M[:, 0], O[:, 0]])]
    y = position[np.concatenate([M[:, 1], O[:, 1]])]
    link = np.concatenate([np.full(len(M), MUTUAL), np.full(len(O), OUT)])
    swap = x > y                                   # the first node must come first
    x, y = np.where(swap, y, x), np.where(swap, x, y)
    link[swap & (link == OUT)] = IN                # ... so an arc x -> y becomes y <- x

    order = np.argsort(x, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(x, minlength=n))])
    return start, y[order], link[order]


@njit(cache=True)
def _list_triangles(start, neighbour, link):
    """triangles[uv, uw, vw] = number of triangles u, v, w with those three links."""
    n = len(start) - 1
    triangles = np.zeros((4, 4, 4), dtype=np.int64)
    link_to_u = np.zeros(n, dtype=np.int64)        # link between u and each node (0 = none)
    for u in range(n):
        for i in range(start[u], start[u + 1]):
            link_to_u[neighbour[i]] = link[i]
        for i in range(start[u], start[u + 1]):
            v = neighbour[i]
            for j in range(start[v], start[v + 1]):
                w = neighbour[j]
                if link_to_u[w] > 0:               # u-v, v-w and u-w are linked: a triangle
                    triangles[link[i], link_to_u[w], link[j]] += 1
        for i in range(start[u], start[u + 1]):    # clean up for the next u
            link_to_u[neighbour[i]] = 0
    return triangles
