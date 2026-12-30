"""Tests for the two null models (src/null_model_a.py and src/null_model_b.py).

  constraints : the random graphs keep what the model must keep;
  uniformity  : on small graphs, where all the valid graphs can be listed, the
                chains return each of them equally often (chi-square test);
  same result : compiled and plain Python, matrices and hash tables give exactly
                the same graph with the same seed.
"""
import weakref
from collections import Counter

import numpy as np
import pytest
from scipy.stats import chisquare
from small_graphs import all_valid_graphs

from src.null_model_a import (HAVE_NUMBA, ChainA, arcs_from_split, check_same_constraints_A,
                              random_graph_A)
from src.null_model_b import ChainB, check_same_constraints, random_graph_B
from src.preprocessing import DirectedGraph, load_processed, split_mutual_oneway

GENERATE = {"A": random_graph_A, "B": random_graph_B}
CHECK = {"A": check_same_constraints_A, "B": check_same_constraints}

CYCLE = [(0, 1), (1, 2), (2, 0)]
SIX_NODES = [(0, 1), (1, 0), (2, 3), (3, 2), (0, 2), (2, 4), (4, 0), (1, 5), (5, 3), (3, 4)]
SEVEN_NODES = [(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4),
               (0, 2), (2, 4), (4, 6), (6, 0), (1, 3), (5, 6), (6, 1)]


def graph(arcs):
    arcs = np.unique(np.array(arcs, dtype=np.int64), axis=0)
    n = int(arcs.max()) + 1
    M, O = split_mutual_oneway(arcs, n)
    return DirectedGraph(name="test", n=n, arcs=arcs, M=M, O=O, node_labels=np.arange(n))


def random_graph(rng):
    """A random graph with 4 to 11 nodes, from sparse to dense."""
    while True:
        n = int(rng.integers(4, 12))
        linked = rng.random((n, n)) < rng.uniform(0.1, 0.8)
        np.fill_diagonal(linked, False)
        if linked.sum() >= 2:
            return graph(np.argwhere(linked))


def as_set(M, O):
    return frozenset(map(tuple, arcs_from_split(M, O).tolist()))


@pytest.fixture(scope="module")
def collegemsg():
    try:
        return load_processed("CollegeMsg")
    except FileNotFoundError:
        pytest.skip("data/CollegeMsg.gz not found (python3 -m src.datasets)")


# --------------------------------------------------------------------------
# Constraints
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["A", "B"])
def test_constraints_on_small_graphs(model):
    rng = np.random.default_rng(0)
    for seed in range(100):
        g = random_graph(rng)
        M, O, stats = GENERATE[model](g, 1000, seed)
        CHECK[model](g, M, O)
        moves = sum(v for k, v in stats.items() if k.startswith(("accepted", "rejected", "no change")))
        assert moves == 1000                           # every step is counted once


@pytest.mark.parametrize("model", ["A", "B"])
def test_constraints_on_collegemsg(model, collegemsg):
    g = collegemsg
    M, O, _ = GENERATE[model](g, 100_000, seed=123)
    CHECK[model](g, M, O)
    kept = len(as_set(g.M, g.O) & as_set(M, O)) / g.m
    assert kept < 0.5, "the graph barely changed"


@pytest.mark.parametrize("model", ["A", "B"])
def test_the_check_finds_a_wrong_graph(model):
    g = graph(SIX_NODES)
    wrong = g.O.copy()
    wrong[0] = wrong[0][::-1]                          # one arc in the other direction
    with pytest.raises(AssertionError):
        CHECK[model](g, g.M, wrong)


@pytest.mark.parametrize("chain", [ChainA, ChainB])
def test_a_directed_triangle_is_reversed(chain):
    """Swaps alone cannot do it: the chains need the second kind of move.
    (On this graph every step reverses the triangle, so the chain alternates between
    two graphs. In the other graphs some moves are rejected, and this cannot happen.)"""
    c = chain(graph(CYCLE), seed=0).run(1)
    assert as_set(c.M, c.O) == {(v, u) for u, v in CYCLE}
    c.run(1)
    assert as_set(c.M, c.O) == set(CYCLE)


# --------------------------------------------------------------------------
# Uniformity
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model, arcs, n_valid", [
    ("A", SIX_NODES, 1519),
    ("B", SIX_NODES, 114),
    ("B", SEVEN_NODES, 1224),
])
def test_all_valid_graphs_are_equally_likely(model, arcs, n_valid):
    """100 independent runs for every valid graph, with 100 |E| steps each, as in the
    experiments. A correct chain fails this test once every 1000 seeds."""
    g = graph(arcs)
    valid = all_valid_graphs(g.n, arcs, model)
    assert len(valid) == n_valid
    count = Counter()
    for seed in np.random.SeedSequence(2026).spawn(100 * len(valid)):
        M, O, _ = GENERATE[model](g, 100 * g.m, seed)
        count[as_set(M, O)] += 1
    assert set(count) == set(valid)                    # all of them, and nothing else
    p_value = chisquare([count[v] for v in valid]).pvalue
    print(f"model {model}: {len(valid)} valid graphs, {count.total()} runs, p-value {p_value:.3f}")
    assert p_value > 0.001


# --------------------------------------------------------------------------
# Same seed, same graph
# --------------------------------------------------------------------------
@pytest.mark.skipif(not HAVE_NUMBA, reason="numba is not installed")
@pytest.mark.parametrize("model", ["A", "B"])
def test_numba_same_as_python(model, collegemsg):
    results = [GENERATE[model](collegemsg, 100_000, seed=7, use_numba=use) for use in (True, False)]
    assert as_set(*results[0][:2]) == as_set(*results[1][:2])


def test_model_b_matrices_same_as_hash_tables(collegemsg):
    rng = np.random.default_rng(1)
    graphs = [collegemsg] + [random_graph(rng) for _ in range(300)]
    for seed, g in enumerate(graphs):
        dense, tables = (ChainB(g, seed, storage=s).run(5000) for s in ("dense", "hash"))
        assert np.array_equal(dense.M, tables.M) and np.array_equal(dense.O, tables.O)
        assert np.array_equal(dense.counts, tables.counts)


def test_model_b_uses_hash_tables_for_large_graphs():
    assert ChainB(graph(SIX_NODES), seed=0).storage == "dense"
    assert ChainB(graph([(0, 1), (1, 2), (2, 15_000)]), seed=0).storage == "hash"


@pytest.mark.parametrize("chain", [ChainA, ChainB])
def test_a_finished_chain_leaves_the_memory(chain):
    """The tables of a chain can take hundreds of MB: they must not pile up."""
    c = chain(graph(SIX_NODES), seed=0).run(10)
    reference = weakref.ref(c)
    del c
    assert reference() is None
