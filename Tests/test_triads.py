"""Tests for the triad census (src/triads.py and src/fast_census.py) and the z-scores.

The project counts triads with our "fast" census. We check it against three
independent computations: a brute-force count over all the groups of 3 nodes,
igraph and NetworkX. All of them must give exactly the same 16 numbers.

    python3 -m pytest Tests/test_triads.py                   # quick tests
    python3 -m pytest Tests/test_triads.py --runslow         # also the two large networks (minutes)
"""
import numpy as np
import pytest

from src.datasets import DATASETS
from src.preprocessing import load_processed
from src.triads import _EXAMPLES, TRIAD_NAMES, significance_profile, triad_census, z_scores

LARGE = ("soc-Epinions1", "ego-Twitter")


def load_or_skip(name):
    try:
        return load_processed(name)
    except FileNotFoundError:
        pytest.skip(f"data/{name}.gz not found (python3 -m src.datasets)")


def random_arcs(rng):
    """A random directed graph with 3 to 12 nodes, from very sparse to very dense."""
    n = int(rng.integers(3, 13))
    linked = rng.random((n, n)) < rng.random()
    np.fill_diagonal(linked, False)
    return n, np.argwhere(linked)


@pytest.mark.parametrize("backend", ["fast", "igraph"])
@pytest.mark.parametrize("name", TRIAD_NAMES)
def test_every_pattern_has_the_right_name(name, backend):
    """A graph made of one pattern must give 1 for that pattern and 0 for the others."""
    expected = [int(t == name) for t in TRIAD_NAMES]
    assert triad_census(3, _EXAMPLES[name], backend).tolist() == expected


@pytest.mark.parametrize("backend", ["fast", "igraph"])
def test_same_as_brute_force_on_small_graphs(backend):
    rng = np.random.default_rng(0)
    for _ in range(300):
        n, arcs = random_arcs(rng)
        assert np.array_equal(triad_census(n, arcs, backend), triad_census(n, arcs, "brute"))


@pytest.mark.parametrize("name", [
    pytest.param(d, marks=pytest.mark.slow) if d in LARGE else d for d in DATASETS])
def test_fast_same_as_igraph_on_the_networks(name):
    g = load_or_skip(name)
    assert np.array_equal(triad_census(g.n, g.arcs, "fast"), triad_census(g.n, g.arcs, "igraph"))


def test_fast_same_as_networkx_on_collegemsg():
    pytest.importorskip("networkx")
    g = load_or_skip("CollegeMsg")
    assert np.array_equal(triad_census(g.n, g.arcs, "fast"), triad_census(g.n, g.arcs, "networkx"))


def test_z_scores_and_significance_profile():
    rng = np.random.default_rng(1)
    random_counts = rng.normal(100, 10, size=(1000, 16))
    random_counts[:, 0] = 7                        # std = 0: the z-score is undefined
    real = np.full(16, 100.0)
    real[TRIAD_NAMES.index("030T")] = 150          # 5 standard deviations above the mean
    z, _, _ = z_scores(real, random_counts)
    assert abs(z[TRIAD_NAMES.index("030T")] - 5) < 0.5
    assert np.isnan(z[0])
    assert abs(np.sum(significance_profile(z) ** 2) - 1) < 1e-9
