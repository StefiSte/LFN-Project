import numpy as np
import pytest

from src.null_model_b import HAVE_NUMBA, ChainB, check_same_constraints
from src.preprocessing import DirectedGraph


def graph(n, mutual_pairs, one_way_arcs):
    mutual = np.asarray(mutual_pairs, dtype=np.int64).reshape(-1, 2)
    one_way = np.asarray(one_way_arcs, dtype=np.int64).reshape(-1, 2)
    arcs = np.vstack([mutual, mutual[:, ::-1], one_way])
    return DirectedGraph(
        name="storage-test",
        n=n,
        arcs=arcs,
        M=mutual,
        O=one_way,
        node_labels=np.arange(n),
    )


@pytest.mark.parametrize("use_numba", [False, True])
def test_dense_and_hash_storage_produce_identical_chains(use_numba):
    if use_numba and not HAVE_NUMBA:
        pytest.skip("numba is not installed")

    g = graph(
        6,
        [(0, 1), (2, 3)],
        [(0, 2), (2, 4), (4, 0), (1, 5), (5, 3), (3, 4)],
    )
    dense = ChainB(g, seed=7, storage="dense", use_numba=use_numba, batch_size=777)
    hashed = ChainB(g, seed=7, storage="hash", use_numba=use_numba, batch_size=777)

    dense.run(20_000)
    hashed.run(20_000)

    assert np.array_equal(dense.M, hashed.M)
    assert np.array_equal(dense.O, hashed.O)
    assert np.array_equal(dense.counts, hashed.counts)
    check_same_constraints(g, hashed.M, hashed.O)


def test_auto_storage_uses_hash_for_large_sparse_graphs():
    g = graph(15_001, [(0, 1)], [(2, 3), (3, 4), (4, 2)])
    chain = ChainB(g, seed=7, use_numba=HAVE_NUMBA)

    assert chain.storage == "hash"
    chain.run(1_000)
    check_same_constraints(g, chain.M, chain.O)
