"""Tests for src/null_model_b.py.

  1. constraints : a random graph of CollegeMsg keeps every node's mutual degree
                   and one-way in/out degrees, with no self-loops/duplicates.
  2. numba       : the numba version gives exactly the same graph as the plain
                   Python version (skipped if numba is not installed).
  3. uniformity  : on small graphs where all valid graphs can be listed, many
                   independent runs (fresh start, factor*m steps each) return
                   every valid graph equally often.

Note on the number of steps: on these tiny, dense graphs about half of the
proposed moves are rejected, so 100*m steps are not always enough to forget
the starting graph (we observed p-values of 0.01-0.03 in a few runs); with
1000*m steps the result was uniform for every seed we tried. This is why the
number of steps must be checked on the real networks too (experiment E2).

Run from the Project folder:
    python3 Tests/test_null_model_b.py           # 6-node uniformity test (~10 min in plain Python, seconds with numba)
    python3 Tests/test_null_model_b.py --full    # also the 7-node graph (use numba!)
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "Tests" / "uniformity_test"))

from src.preprocessing import DirectedGraph, load_processed, split_mutual_oneway  # noqa: E402
from src.null_model_b import (HAVE_NUMBA, arcs_from_split,                        # noqa: E402
                              check_same_constraints, random_graph_B)
from enumerate_graphs import target_set                                           # noqa: E402
from uniformity_test import evaluate                                              # noqa: E402

SMALL_GRAPHS = {
    "6 nodes, 2 mutual pairs": (6, [(0, 1), (1, 0), (2, 3), (3, 2), (0, 2), (2, 4),
                                    (4, 0), (1, 5), (5, 3), (3, 4)]),
    "7 nodes, 3 mutual pairs": (7, [(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4),
                                    (0, 2), (2, 4), (4, 6), (6, 0), (1, 3), (5, 6), (6, 1)]),
}


def small_graph(name, n, edges):
    arcs = np.unique(np.array(edges, dtype=np.int64), axis=0)
    M, O = split_mutual_oneway(arcs, n)
    return DirectedGraph(name=name, n=n, arcs=arcs, M=M, O=O, node_labels=np.arange(n))


def test_constraints():
    g = load_processed("CollegeMsg")
    M, O, stats = random_graph_B(g, 100_000, seed=123)
    check_same_constraints(g, M, O)
    changed = 1 - len(set(map(tuple, g.arcs.tolist())) &
                      set(map(tuple, arcs_from_split(M, O).tolist()))) / g.m
    assert changed > 0.5, "the graph barely changed"
    return f"OK ({changed:.0%} of the arcs changed after 100,000 steps)"


def test_numba_equals_python():
    if not HAVE_NUMBA:
        return "SKIPPED (numba not installed)"
    g = load_processed("CollegeMsg")
    M1, O1, s1 = random_graph_B(g, 300_000, seed=7, use_numba=True)
    M2, O2, s2 = random_graph_B(g, 300_000, seed=7, use_numba=False)
    assert np.array_equal(M1, M2) and np.array_equal(O1, O2) and s1 == s2, \
        "numba and Python versions differ"
    t = time.time()
    random_graph_B(g, 2_000_000, seed=8, use_numba=True)
    tn = time.time() - t
    t = time.time()
    random_graph_B(g, 200_000, seed=8, use_numba=False)
    tp = (time.time() - t) * 10
    return f"OK (identical results; 2M steps: numba {tn:.2f} s, Python ~{tp:.0f} s)"


def test_uniformity(name, n, edges, samples_per_graph, factor=1000, alpha=0.001):
    g = small_graph(name, n, edges)
    allowed = set(target_set(edges, n, "B"))
    n_steps = factor * g.m
    seeds = np.random.SeedSequence(2026).spawn(samples_per_graph * len(allowed))
    counts = Counter()
    for s in seeds:
        M, O, _ = random_graph_B(g, n_steps, s)
        counts[frozenset(map(tuple, arcs_from_split(M, O).tolist()))] += 1
    res = evaluate(counts, allowed)
    ok = (res["never reached"] == 0 and res["outside allowed set"] == 0
          and res["p-value"] > alpha)
    msg = (f"{'OK' if ok else 'FAILED'} ({res['allowed graphs']} valid graphs, "
           f"{res['samples']} runs, never reached = {res['never reached']}, "
           f"p-value = {res['p-value']:.3f})")
    assert ok, msg
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also test the 7-node graph")
    ap.add_argument("--samples", type=int, default=100, help="runs per valid graph")
    ap.add_argument("--factor", type=int, default=1000, help="steps per run = factor * m")
    args = ap.parse_args()

    print(f"numba installed: {HAVE_NUMBA}")
    print("1. constraints on CollegeMsg:", test_constraints())
    print("2. numba == Python:          ", test_numba_equals_python())
    for name, (n, edges) in SMALL_GRAPHS.items():
        if name.startswith("7") and not args.full:
            continue
        t = time.time()
        print(f"3. uniformity, {name}:", test_uniformity(name, n, edges, args.samples, args.factor),
              f"[{time.time() - t:.0f} s]")


if __name__ == "__main__":
    main()
