"""Tests for ESU and RAND-ESU (src/motif_counting.py)."""
import numpy as np
import pytest

from src.motif_counting import (count_esu, count_rand_esu, igraph_class_names, igraph_graph,
                                sampling_probability)
from src.preprocessing import load_processed
from src.triads import CONNECTED, TRIAD_NAMES, triad_census


@pytest.fixture(scope="module")
def collegemsg():
    try:
        g = load_processed("CollegeMsg")
    except FileNotFoundError:
        pytest.skip("data/CollegeMsg.gz not found (python3 -m src.datasets)")
    return g, igraph_graph(g.n, g.arcs)


def test_every_igraph_class_has_a_different_name():
    assert sorted(igraph_class_names()) == sorted(TRIAD_NAMES)


def test_esu_same_as_brute_force_on_small_graphs():
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = int(rng.integers(3, 12))
        linked = rng.random((n, n)) < rng.random()
        np.fill_diagonal(linked, False)
        arcs = np.argwhere(linked)
        esu = count_esu(igraph_graph(n, arcs))
        assert np.all(np.isnan(esu[:3]))                       # 003, 012, 102
        assert np.array_equal(esu[3:], triad_census(n, arcs, "brute")[3:])


def test_esu_same_as_triad_census_on_collegemsg(collegemsg):
    g, G = collegemsg
    assert np.array_equal(count_esu(G)[3:], triad_census(g.n, g.arcs)[3:])


def test_rand_esu_without_cuts_is_esu(collegemsg):
    _, G = collegemsg
    assert np.array_equal(count_rand_esu(G, (0, 0, 0), seed=0)[3:], count_esu(G)[3:])


def test_rand_esu_same_seed_same_estimate(collegemsg):
    _, G = collegemsg
    a, b, c = (count_rand_esu(G, (0, 0, 0.9), seed=s)[3:] for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("cut_prob", [(0, 0, 0.5), (0, 0.5, 0), (0.5, 0, 0), (0.2, 0.3, 0.4)])
def test_rand_esu_is_unbiased(collegemsg, cut_prob):
    """The mean of many estimates must be close to the exact count of every triad:
    within 4.5 standard errors. This also shows that igraph does not rescale."""
    _, G = collegemsg
    runs = np.array([count_rand_esu(G, cut_prob, seed=s)[3:] for s in range(200)])
    exact = count_esu(G)[3:]
    error = (runs.mean(axis=0) - exact) / (runs.std(axis=0, ddof=1) / np.sqrt(len(runs)))
    assert np.all(np.abs(error) < 4.5), dict(zip(CONNECTED, error.round(1)))


def test_sampling_probability():
    assert sampling_probability((0, 0.5, 0.8)) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        sampling_probability((0, 0, 1))
