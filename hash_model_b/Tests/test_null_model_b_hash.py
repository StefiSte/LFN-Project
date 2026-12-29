"""Tests for the hash-table version of null model B (storage="hash").

  1. dense == hash : on small random graphs and on CollegeMsg, email-Eu-core and
                     wiki-Vote, the hash version gives exactly the same random
                     graph and the same move counts as the dense (n x n) version.
                     Run both with numba and in plain Python.
  2. numba == Python (hash) : the compiled and plain loops give the same result.
  3. large graphs  : soc-Epinions1 and twitter_combined (too big for the dense
                     version): the constraints of model B hold, and we measure
                     the speed (us per step) and the time for one random graph.

Run from the Project folder:
    python3 Tests/test_null_model_b_hash.py            # ~1-2 min with numba
    python3 Tests/test_null_model_b_hash.py --steps 50000000   # longer benchmark
"""
import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.preprocessing import DirectedGraph, load_processed       # noqa: E402
from src.null_model_b import (HAVE_NUMBA, ChainB,                  # noqa: E402
                              check_same_constraints)


def random_small_graph(n, p_mutual, p_oneway, rng):
    """A small random graph where each pair is mutual, one-way or not linked."""
    M, O = [], []
    for u in range(n):
        for v in range(u + 1, n):
            r = rng.random()
            if r < p_mutual:
                M.append((u, v))
            elif r < p_mutual + p_oneway:
                O.append((u, v) if rng.random() < 0.5 else (v, u))
    M = np.array(M, dtype=np.int64).reshape(-1, 2)
    O = np.array(O, dtype=np.int64).reshape(-1, 2)
    arcs = np.unique(np.vstack([M, M[:, ::-1], O]), axis=0)
    return DirectedGraph(name="small", n=n, arcs=arcs, M=M, O=O, node_labels=np.arange(n))


def run(g, seed, n_steps, storage, use_numba, batch_size=1_000_000):
    """Run a chain in two pieces (to also test pausing/continuing) and return it."""
    chain = ChainB(g, seed, storage=storage, use_numba=use_numba, batch_size=batch_size)
    chain.run(n_steps // 2)
    chain.run(n_steps - n_steps // 2)
    check_same_constraints(g, chain.M, chain.O)
    return chain


def same_result(c1, c2):
    return (np.array_equal(c1.M, c2.M) and np.array_equal(c1.O, c2.O)
            and np.array_equal(c1.counts, c2.counts))


def test_dense_equals_hash(use_numba):
    # (a) many small dense graphs: here every kind of move happens often
    rng = np.random.default_rng(42)
    total = np.zeros(8, dtype=np.int64)
    for trial in range(300):
        n = int(rng.integers(4, 12))
        g = random_small_graph(n, rng.uniform(0, 0.4), rng.uniform(0, 0.6), rng)
        if g.m == 0:
            continue
        d = run(g, trial, 5000, "dense", use_numba, batch_size=777)
        h = run(g, trial, 5000, "hash", use_numba, batch_size=777)
        assert same_result(d, h), f"different result on small graph {trial}"
        total += d.counts
    assert np.all(total > 0), "some kind of move never happened in the test"
    # (b) the real small datasets
    for name in ["CollegeMsg", "email-Eu-core", "wiki-Vote"]:
        g = load_processed(name)
        n_steps = 10 * g.m if use_numba else 2 * g.m
        for seed in [0, 1]:
            d = run(g, seed, n_steps, "dense", use_numba)
            h = run(g, seed, n_steps, "hash", use_numba)
            assert same_result(d, h), f"different result on {name}, seed {seed}"
    return (f"OK (300 small graphs, {int(total[3]):,} triangle moves among them; "
            "CollegeMsg, email-Eu-core, wiki-Vote with 2 seeds each)")


def test_numba_equals_python_hash():
    if not HAVE_NUMBA:
        return "SKIPPED (numba not installed)"
    for name in ["CollegeMsg", "soc-Epinions1"]:
        g = load_processed(name)
        c1 = run(g, 7, 300_000, "hash", use_numba=True)
        c2 = run(g, 7, 300_000, "hash", use_numba=False)
        assert same_result(c1, c2), f"numba and Python differ on {name}"
    return "OK (CollegeMsg and soc-Epinions1, 300,000 steps)"


def peak_memory_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KB on Linux


def test_large_graph(name, n_steps):
    g = load_processed(name)
    use_numba = HAVE_NUMBA
    t = time.time()
    chain = ChainB(g, seed=0, use_numba=use_numba)        # storage="auto" -> hash
    t_build = time.time() - t
    assert chain.storage == "hash"
    if use_numba:
        chain.run(1000)                                   # compile before timing
    else:
        n_steps = min(n_steps, 1_000_000)
    t = time.time()
    chain.run(n_steps)
    t_run = time.time() - t
    check_same_constraints(g, chain.M, chain.O)
    us = t_run / n_steps * 1e6
    st = chain.stats()
    rejected = sum(st[k] for k in ["rejected self-loop", "rejected duplicate",
                                   "rejected merge rule", "rejected not a triangle"])
    return (f"OK (n = {g.n:,}, m = {g.m:,}; build {t_build:.1f} s; "
            f"{us:.3f} us/step with {'numba' if use_numba else 'plain Python'}; "
            f"one graph at 100*m steps ~ {us * 100 * g.m / 60e6:.1f} min; "
            f"rejected {rejected / st['steps']:.1%} of moves)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000_000,
                    help="steps for the speed test on the large graphs")
    args = ap.parse_args()

    print(f"numba installed: {HAVE_NUMBA}")
    if HAVE_NUMBA:
        print("1a. dense == hash (numba): ", test_dense_equals_hash(use_numba=True))
    print("1b. dense == hash (Python):", test_dense_equals_hash(use_numba=False))
    print("2.  numba == Python (hash):", test_numba_equals_python_hash())
    for name in ["soc-Epinions1", "twitter_combined"]:
        print(f"3.  {name}:", test_large_graph(name, args.steps))
    print(f"peak memory: {peak_memory_mb():.0f} MB")


if __name__ == "__main__":
    main()
