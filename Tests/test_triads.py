"""Tests for src/triads.py: is igraph's triad census what we think it is?

  1. names      : a 3-node graph with exactly one pattern (e.g. a directed cycle)
                  must give count 1 for that pattern's name and 0 elsewhere,
                  for every one of the 16 patterns.
  2. small      : on 300 random small graphs, igraph gives exactly the same 16
                  counts as the brute-force count over every group of 3 nodes.
  3. CollegeMsg : igraph and networkx (two independent implementations) give
                  the same census on the real network (skipped without networkx).
  4. z-scores   : a quick check of the z-score and significance-profile functions.

Run from the Project folder:
    python3 Tests/test_triads.py
"""
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.preprocessing import load_processed                                    # noqa: E402
from src.triads import (TRIAD_NAMES, _EXAMPLES, significance_profile,          # noqa: E402
                        triad_census, z_scores)


def test_names(backend):
    for name, arcs in _EXAMPLES.items():
        a = np.array(arcs, dtype=np.int64).reshape(-1, 2)
        census = triad_census(3, a, backend)
        expected = np.zeros(16, dtype=np.int64)
        expected[TRIAD_NAMES.index(name)] = 1
        got = [TRIAD_NAMES[i] for i in np.flatnonzero(census)]
        assert np.array_equal(census, expected), f"pattern {name}: {backend} says {got}"
    return "OK (all 16 patterns have the expected name)"


def test_small_random(backend, n_graphs=300):
    rng = np.random.default_rng(0)
    for _ in range(n_graphs):
        n = int(rng.integers(3, 12))
        p = rng.random()
        arcs = [(u, v) for u in range(n) for v in range(n) if u != v and rng.random() < p]
        a = np.array(arcs, dtype=np.int64).reshape(-1, 2)
        b = triad_census(n, a, "brute")
        x = triad_census(n, a, backend)
        assert np.array_equal(b, x), f"{backend} differs from brute force on a graph with n={n}"
    return f"OK ({n_graphs} random graphs, identical to brute force)"


def test_collegemsg():
    try:
        import networkx  # noqa: F401
    except ImportError:
        return "SKIPPED (networkx not installed: pip install networkx)"
    g = load_processed("CollegeMsg")
    a = triad_census(g.n, g.arcs, "igraph")
    b = triad_census(g.n, g.arcs, "networkx")
    assert np.array_equal(a, b), "igraph and networkx differ on CollegeMsg"
    return "OK (igraph == networkx): " + ", ".join(
        f"{t} {c:,}" for t, c in zip(TRIAD_NAMES[8:10], a[8:10]))


def test_zscores():
    rng = np.random.default_rng(1)
    random_counts = rng.normal(100, 10, size=(1000, 16))
    real = np.full(16, 100.0)
    real[TRIAD_NAMES.index("030T")] = 150          # 5 std above the random mean
    random_counts[:, 0] = 7                         # std = 0 -> z undefined
    z, mean, std = z_scores(real, random_counts)
    assert abs(z[TRIAD_NAMES.index("030T")] - 5) < 0.5
    assert np.isnan(z[0])
    sp = significance_profile(z)
    assert abs(np.sum(sp ** 2) - 1) < 1e-9
    return "OK"


def main():
    try:
        import igraph  # noqa: F401
    except ImportError:
        print("igraph is not installed: pip install python-igraph")
        sys.exit(1)
    print("1. names, igraph:            ", test_names("igraph"))
    print("2. small graphs, igraph:     ", test_small_random("igraph"))
    print("3. CollegeMsg:               ", test_collegemsg())
    print("4. z-scores:                 ", test_zscores())


if __name__ == "__main__":
    main()
