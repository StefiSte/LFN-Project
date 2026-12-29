"""Tests for src/motif_counting.py (ESU and RAND-ESU through igraph).

  1. mapping    : the igraph isoclass -> MAN mapping (built with igraph's triad
                  census) covers the 16 patterns once each, and agrees with the
                  brute-force classifier of src/triads.py.
  2. small      : on 100 random small graphs, ESU gives exactly the brute-force
                  census on the 13 connected triads, and NaN on 003, 012, 102.
  3. CollegeMsg : ESU gives exactly igraph's triad_census on the 13 connected
                  triads of CollegeMsg.
  4. RAND-ESU   : with cut_prob = (0, 0, 0) it equals ESU; the same seed gives the
                  same estimate; the mean of 20 runs with cut_prob = (0, 0, 0.5) is
                  within 3% of the exact count for every triad with >= 1000 copies.

Run from the Project folder:
    python3 Tests/test_motif_counting.py
"""
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.preprocessing import DirectedGraph, load_processed, split_mutual_oneway  # noqa: E402
from src.triads import CONNECTED, TRIAD_NAMES, triad_census                       # noqa: E402
from src.motif_counting import (count_triads_esu, count_triads_randesu,           # noqa: E402
                                isoclass_to_man)

IDX_CONNECTED = [TRIAD_NAMES.index(t) for t in CONNECTED]
IDX_UNCONNECTED = [TRIAD_NAMES.index(t) for t in TRIAD_NAMES if t not in CONNECTED]


def graph(n, arcs, name="test"):
    arcs = np.unique(np.asarray(arcs, dtype=np.int64).reshape(-1, 2), axis=0)
    M, O = split_mutual_oneway(arcs, n)
    return DirectedGraph(name=name, n=n, arcs=arcs, M=M, O=O, node_labels=np.arange(n))


def test_mapping():
    import igraph as ig
    names = isoclass_to_man()
    assert len(names) == 16 and sorted(names) == sorted(TRIAD_NAMES), "not a bijection"
    for c, name in enumerate(names):
        H = ig.Graph.Isoclass(3, c, directed=True)
        arcs = np.array(H.get_edgelist(), dtype=np.int64).reshape(-1, 2)
        brute = triad_census(3, arcs, "brute")
        assert TRIAD_NAMES[int(np.argmax(brute))] == name, f"isoclass {c}: brute force disagrees"
    return "OK (16 isoclasses -> 16 MAN names, igraph census == brute force)"


def test_small_random(n_graphs=100):
    rng = np.random.default_rng(0)
    for _ in range(n_graphs):
        n = int(rng.integers(3, 12))
        p = rng.random()
        arcs = [(u, v) for u in range(n) for v in range(n) if u != v and rng.random() < p]
        g = graph(n, arcs)
        esu = count_triads_esu(g)
        brute = triad_census(n, g.arcs, "brute")
        assert np.all(np.isnan(esu[IDX_UNCONNECTED])), "unconnected triads must be NaN"
        assert np.array_equal(esu[IDX_CONNECTED], brute[IDX_CONNECTED]), \
            f"ESU differs from brute force on a graph with n={n}"
    return f"OK ({n_graphs} random graphs, identical to brute force)"


def test_collegemsg():
    g = load_processed("CollegeMsg")
    esu = count_triads_esu(g)
    census = triad_census(g.n, g.arcs)
    assert np.all(np.isnan(esu[IDX_UNCONNECTED])), "unconnected triads must be NaN"
    assert np.array_equal(esu[IDX_CONNECTED], census[IDX_CONNECTED]), \
        "ESU differs from triad_census on CollegeMsg: " + ", ".join(
            f"{t} {e:.0f} vs {c}" for t, e, c in zip(CONNECTED, esu[IDX_CONNECTED],
                                                      census[IDX_CONNECTED]) if e != c)
    return "OK (ESU == triad_census on the 13 connected triads): " + ", ".join(
        f"{t} {int(esu[TRIAD_NAMES.index(t)]):,}" for t in ("030T", "030C", "300"))


def test_randesu(runs=20, tol=0.03):
    g = load_processed("CollegeMsg")
    exact = count_triads_esu(g)
    zero = count_triads_randesu(g, [0, 0, 0], seed=1)
    assert np.array_equal(zero[IDX_CONNECTED], exact[IDX_CONNECTED]), "cut_prob 0 must equal ESU"
    a = count_triads_randesu(g, [0, 0, 0.5], seed=5)
    b = count_triads_randesu(g, [0, 0, 0.5], seed=5)
    assert np.array_equal(a[IDX_CONNECTED], b[IDX_CONNECTED]), "same seed, different estimate"
    est = np.array([count_triads_randesu(g, [0, 0, 0.5], seed=s) for s in range(runs)])
    mean = est.mean(axis=0)
    big = [i for i in IDX_CONNECTED if exact[i] >= 1000]
    worst = max(abs(mean[i] - exact[i]) / exact[i] for i in big)
    assert worst < tol, f"mean of {runs} RAND-ESU runs is {worst:.1%} away from the exact count"
    return (f"OK (cut_prob 0 == ESU, reproducible; mean of {runs} runs with cut_prob "
            f"(0, 0, 0.5) within {worst:.2%} of exact)")


def main():
    try:
        import igraph  # noqa: F401
    except ImportError:
        print("igraph is not installed: pip install python-igraph")
        sys.exit(1)
    print("1. isoclass -> MAN mapping: ", test_mapping())
    print("2. small graphs, ESU:       ", test_small_random())
    print("3. CollegeMsg, ESU:         ", test_collegemsg())
    print("4. RAND-ESU:                ", test_randesu())


if __name__ == "__main__":
    main()
