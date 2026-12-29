"""Tests for src/null_model_a.py (Eduardo's checks from branch Eddi-AlgA, in the
style of Tests/test_null_model_b.py).

  1. invariants  : on a random digraph (30 nodes, 120 arcs) 100*m steps keep every
                   node's in- and out-degree, with no self-loops or duplicates, and
                   the hash table always points to the right row; a broken graph
                   is caught by check_same_constraints_A.
  2. CollegeMsg  : the same constraints on the real network, and most arcs change.
  3. triangle    : a directed 3-cycle is reversed after 1 step and restored after 2.
  4. uniformity  : on a small digraph whose realizations (all digraphs with the
                   same degrees) are enumerated by brute force, many independent
                   runs return every realization equally often (chi-square, p > 0.01).
  5. numba       : the numba version gives exactly the same graph as the plain
                   Python version (skipped if numba is not installed).

Run from the Project folder:
    python3 Tests/test_null_model_a.py
"""
import itertools
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "Tests" / "uniformity_test"))

from src.preprocessing import DirectedGraph, load_processed, split_mutual_oneway  # noqa: E402
from src.null_model_a import (COUNTER_NAMES, HAVE_NUMBA, ChainA,                  # noqa: E402
                              arcs_from_split, check_same_constraints_A,
                              random_graph_A)
from enumerate_graphs import target_set                                           # noqa: E402
from uniformity_test import evaluate                                              # noqa: E402


def small_graph(name, n, edges):
    arcs = np.unique(np.array(edges, dtype=np.int64), axis=0)
    M, O = split_mutual_oneway(arcs, n)
    return DirectedGraph(name=name, n=n, arcs=arcs, M=M, O=O, node_labels=np.arange(n))


def random_digraph(n, m, seed):
    """Eduardo's test graph: m distinct arcs drawn at random among the n(n-1) possible."""
    possible = [(u, v) for u in range(n) for v in range(n) if u != v]
    return random.Random(seed).sample(possible, m)


def degrees(arcs, n):
    arcs = np.asarray(arcs)
    return np.bincount(arcs[:, 0], minlength=n), np.bincount(arcs[:, 1], minlength=n)


def test_invariants():
    n, m = 30, 120
    g = small_graph("random digraph", n, random_digraph(n, m, seed=42))
    chain = ChainA(g, seed=42)
    for _ in range(10):                          # 10 x 10*m = 100*m steps
        chain.run(10 * m)
        arcs = chain.arcs
        assert len(arcs) == m, "number of arcs changed"
        assert np.all(arcs[:, 0] != arcs[:, 1]), "self-loop"
        assert len({tuple(e) for e in arcs.tolist()}) == m, "duplicate arc"
        out_d, in_d = degrees(arcs, n)
        out_g, in_g = degrees(g.arcs, n)
        assert np.array_equal(out_d, out_g) and np.array_equal(in_d, in_g), "degrees changed"
        assert len(chain.pos) == m and all(
            chain.pos[u * n + v] == k for k, (u, v) in enumerate(arcs.tolist())), \
            "hash table out of sync with the arcs"
        check_same_constraints_A(g, chain.M, chain.O)
    st = chain.stats()
    assert sum(st[k] for k in COUNTER_NAMES) == 100 * m, "every step must be counted once"

    # check_same_constraints_A must catch a broken graph
    M, O = chain.split()
    bad_O = O.copy()
    bad_O[0, 1] = (bad_O[0, 1] + 1) % n          # one arc gets a different head
    try:
        check_same_constraints_A(g, M, bad_O)
    except AssertionError:
        pass
    else:
        raise AssertionError("check_same_constraints_A did not catch a changed degree")
    return f"OK (degrees, simple graph and hash table checked every 10*m steps; " \
           f"acceptance rate {st['acceptance rate']:.2f})"


def test_collegemsg():
    g = load_processed("CollegeMsg")
    M, O, stats = random_graph_A(g, 100_000, seed=123)
    check_same_constraints_A(g, M, O)
    changed = 1 - len(set(map(tuple, g.arcs.tolist())) &
                      set(map(tuple, arcs_from_split(M, O).tolist()))) / g.m
    assert changed > 0.5, "the graph barely changed"
    return (f"OK ({changed:.0%} of the arcs changed after 100,000 steps; "
            f"mutual pairs {len(g.M):,} -> {len(M):,})")


def test_triangle():
    cycle = [(0, 1), (1, 2), (2, 0)]
    reversed_cycle = {(1, 0), (2, 1), (0, 2)}
    g = small_graph("3-cycle", 3, cycle)
    chain = ChainA(g, seed=0)
    chain.run(1)
    assert set(map(tuple, chain.arcs.tolist())) == reversed_cycle, "not reversed after 1 step"
    assert chain.stats()["accepted triangle"] == 1
    chain.run(1)
    assert set(map(tuple, chain.arcs.tolist())) == set(cycle), "not restored after 2 steps"
    assert chain.stats()["accepted triangle"] == 2
    return "OK (reversed after 1 step, restored after 2)"


def test_uniformity(runs=5000, factor=100, alpha=0.01):
    # Eduardo's choice: the first random digraph with 4 nodes and 6 arcs that has
    # at least 4 realizations (it contains a directed 3-cycle)
    n, m = 4, 6
    for seed in itertools.count():
        edges = random_digraph(n, m, seed)
        allowed = set(target_set(edges, n, "A"))
        if len(allowed) >= 4:
            break
    g = small_graph("4 nodes", n, edges)
    counts = Counter()
    for s in np.random.SeedSequence(2026).spawn(runs):
        chain = ChainA(g, s).run(factor * m)
        counts[frozenset(map(tuple, chain.arcs.tolist()))] += 1
    res = evaluate(counts, allowed)
    ok = (res["never reached"] == 0 and res["outside allowed set"] == 0
          and res["p-value"] > alpha)
    msg = (f"{'OK' if ok else 'FAILED'} ({res['allowed graphs']} realizations, "
           f"{res['samples']} runs of {factor}*m steps, never reached = {res['never reached']}, "
           f"p-value = {res['p-value']:.3f})")
    assert ok, msg
    return msg


def test_numba_equals_python():
    if not HAVE_NUMBA:
        return "SKIPPED (numba not installed)"
    g = load_processed("CollegeMsg")
    M1, O1, s1 = random_graph_A(g, 300_000, seed=7, use_numba=True)
    M2, O2, s2 = random_graph_A(g, 300_000, seed=7, use_numba=False)
    same_counts = all(s1[k] == s2[k] for k in COUNTER_NAMES)
    assert np.array_equal(M1, M2) and np.array_equal(O1, O2) and same_counts, \
        "numba and Python versions differ"
    t = time.time()
    random_graph_A(g, 2_000_000, seed=8, use_numba=True)
    tn = time.time() - t
    t = time.time()
    random_graph_A(g, 200_000, seed=8, use_numba=False)
    tp = (time.time() - t) * 10
    return f"OK (identical results; 2M steps: numba {tn:.2f} s, Python ~{tp:.0f} s)"


def main():
    print(f"numba installed: {HAVE_NUMBA}")
    print("1. invariants, random digraph:", test_invariants())
    print("2. constraints on CollegeMsg: ", test_collegemsg())
    print("3. 3-cycle reversal:          ", test_triangle())
    t = time.time()
    print("4. uniformity, 4 nodes:       ", test_uniformity(), f"[{time.time() - t:.0f} s]")
    print("5. numba == Python:           ", test_numba_equals_python())


if __name__ == "__main__":
    main()
