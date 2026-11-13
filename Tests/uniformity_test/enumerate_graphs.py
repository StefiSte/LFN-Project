"""Brute-force enumeration of all small directed graphs with given constraints.

Only usable for tiny graphs (about 6-7 nodes): it is the ground truth the
samplers are compared against.
"""
from itertools import combinations


def degrees(edges, n):
    out, inn = [0] * n, [0] * n
    for u, v in edges:
        out[u] += 1
        inn[v] += 1
    return out, inn


def signature_B(edges, n):
    """Per node: (number of mutual partners, one-way out-degree, one-way in-degree)."""
    edges = set(edges)
    sig = [[0, 0, 0] for _ in range(n)]
    for u, v in edges:
        if (v, u) in edges:
            sig[u][0] += 1          # each mutual pair is seen once from each side
        else:
            sig[u][1] += 1
            sig[v][2] += 1
    return tuple(tuple(s) for s in sig)


def all_digraphs_with_degrees(n, outdeg, indeg):
    """All simple directed graphs (no self-loops) on nodes 0..n-1 with the
    given out- and in-degree of every node, as frozensets of edges."""
    result = []
    remaining_in = list(indeg)

    def rec(u, chosen):
        if u == n:
            if all(x == 0 for x in remaining_in):
                result.append(frozenset(chosen))
            return
        candidates = [v for v in range(n) if v != u and remaining_in[v] > 0]
        for targets in combinations(candidates, outdeg[u]):
            for v in targets:
                remaining_in[v] -= 1
            rec(u + 1, chosen + [(u, v) for v in targets])
            for v in targets:
                remaining_in[v] += 1

    rec(0, [])
    return result


def target_set(edges, n, model):
    """All graphs a correct sampler for `model` ('A' or 'B') must return,
    each with the same probability."""
    out, inn = degrees(edges, n)
    graphs = all_digraphs_with_degrees(n, out, inn)
    if model == "B":
        sig = signature_B(edges, n)
        graphs = [g for g in graphs if signature_B(g, n) == sig]
    return graphs
