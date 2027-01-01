"""Tests for experiments/collegemsg.py."""
import networkx as nx
import numpy as np
import pytest

from experiments.collegemsg import (same_degrees_swaps, starting_graph, without_hubs)
from src.preprocessing import DirectedGraph, split_mutual_oneway
from src.triads import TRIAD_NAMES, brute_force_census, census_of_split


def digraph(n, arcs, name="CollegeMsg"):
    arcs = np.unique(np.array(arcs, dtype=np.int64), axis=0)
    M, O = split_mutual_oneway(arcs, n)
    return DirectedGraph(name, n, arcs, M, O, np.arange(n))


def random_digraph(seed, n=20, arcs=90):
    rng = np.random.default_rng(seed)
    pairs = rng.integers(0, n, (arcs, 2))
    pairs[:20, 0] = 0                                    # node 0 is a hub
    return digraph(n, pairs[pairs[:, 0] != pairs[:, 1]])


def test_the_hub_is_removed_and_the_rest_stays():
    # node 0 is linked to everybody; 1 -> 2 -> 3 -> 1 is the only triangle without it
    star = [(0, v) for v in range(1, 10)]
    g = without_hubs(digraph(10, star + [(1, 2), (2, 3), (3, 1)]), 10)
    assert (g.n, g.m) == (3, 3)
    assert list(g.node_labels) == [1, 2, 3]              # nodes 4-9 have no arcs left
    assert census_of_split(g.n, g.M, g.O)[TRIAD_NAMES.index("030C")] == 1


@pytest.mark.parametrize("seed", range(20))
def test_counts_without_hubs_match_brute_force(seed):
    g = random_digraph(seed)
    degree = np.bincount(g.arcs.ravel(), minlength=g.n)
    hubs = np.argsort(-degree, kind="stable")[:4]        # 20% of 20 nodes
    kept = [tuple(a) for a in g.arcs if a[0] not in hubs and a[1] not in hubs]
    expected = brute_force_census(g.n, np.array(kept))

    h = without_hubs(g, 20)
    found = census_of_split(h.n, h.M, h.O)
    connected = [i for i, t in enumerate(TRIAD_NAMES) if t not in ("003", "012", "102")]
    assert np.array_equal(found[connected], expected[connected])


def test_control_is_a_different_graph_but_removes_the_same_nodes():
    g = random_digraph(1, n=40, arcs=300)
    real = starting_graph(g, 10, 0, 50, 0)
    control = starting_graph(g, 10, 1, 50, 0)
    again = starting_graph(g, 10, 1, 50, 0)
    assert np.array_equal(control.arcs, again.arcs)      # same seed, same graph
    assert not np.array_equal(real.arcs, control.arcs)
    degree = np.bincount(g.arcs.ravel(), minlength=g.n)
    hubs = set(np.argsort(-degree, kind="stable")[:4].tolist())
    assert not hubs & set(control.node_labels.tolist())


def test_swaps_keep_the_degrees():
    G = nx.gnm_random_graph(60, 200, seed=0)
    R = same_degrees_swaps(G, seed=1)
    assert dict(R.degree()) == dict(G.degree())
    assert set(R.edges()) != set(G.edges())
