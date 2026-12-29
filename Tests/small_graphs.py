"""Helper for the tests: list ALL the valid random graphs of a very small network.

It tries every possible graph, so it works only with about 6-7 nodes. The null
models must return each of these graphs with the same probability.
"""
from itertools import combinations


def all_valid_graphs(n, arcs, model):
    """All the graphs that null model A or B may return, starting from `arcs`.
    Each graph is a frozenset of arcs."""
    out_degree = [sum(u == x for u, _ in arcs) for x in range(n)]
    in_degree = [sum(v == x for _, v in arcs) for x in range(n)]
    graphs = _all_graphs_with_degrees(out_degree, in_degree)
    if model == "B":
        wanted = _mutual_degrees(n, arcs)
        graphs = [g for g in graphs if _mutual_degrees(n, g) == wanted]
    return graphs


def _mutual_degrees(n, arcs):
    """Number of mutual partners of every node. With the same in- and out-degrees,
    this also fixes the one-way degrees."""
    arcs = set(arcs)
    return [sum((x, y) in arcs and (y, x) in arcs for y in range(n)) for x in range(n)]


def _all_graphs_with_degrees(out_degree, in_degree):
    """Choose the targets of node 0 in every possible way, then those of node 1, ...
    `free` counts how many arcs each node can still receive."""
    n, free, graphs = len(out_degree), list(in_degree), []

    def choose_targets(u, chosen):
        if u == n:
            graphs.append(frozenset(chosen))
            return
        candidates = [v for v in range(n) if v != u and free[v] > 0]
        for targets in combinations(candidates, out_degree[u]):
            for v in targets:
                free[v] -= 1
            choose_targets(u + 1, chosen + [(u, v) for v in targets])
            for v in targets:
                free[v] += 1

    choose_targets(0, [])
    return graphs
