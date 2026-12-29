"""How many steps does a chain need to forget the real graph? (experiment E2)

For every network and null model we follow a few chains, all starting from the
real graph, and count the triads after 0.5, 1, 2, ..., 100 times |E| steps. At the
beginning the counts are those of the real graph; then they drift towards the
values of a random graph, and stay there. The number of steps used in
experiments/random_graphs.py (100 |E|) must be well past that point.

    python3 -m experiments.convergence                  # all the networks
    python3 -m experiments.convergence CollegeMsg

Writes results/convergence/<network>_<model>.csv, one row per chain and checkpoint.
Files that already exist are skipped: delete them to run again.

distance_from_random() summarises a file with one number per checkpoint; it needs
the counts of experiments/random_graphs.py. It is used by experiments/figures.py.
"""
import argparse
import multiprocessing
import time

import numpy as np

from src.datasets import DATASETS
from src.null_model_a import ChainA
from src.null_model_b import ChainB
from src.triads import CONNECTED, TRIAD_NAMES, census_of_split

from . import random_graphs
from .random_graphs import NULL_MODELS, RESULTS_DIR, _start_worker, read_rows, write_rows

CHAINS = {"A": ChainA, "B": ChainB}
CHECKPOINTS = [0.5, 1, 2, 5, 10, 20, 50, 100]          # multiples of |E|


def follow_chain(job):
    """One chain: its triad counts at every checkpoint. Runs in a worker process."""
    model, chain_number, seed = job
    g = random_graphs._graph
    key = (list(DATASETS).index(g.name), list(NULL_MODELS).index(model), 0, 2 + chain_number)
    chain = CHAINS[model](g, np.random.SeedSequence(seed, spawn_key=key))
    rows = []
    for k in CHECKPOINTS:
        chain.run(int(k * g.m) - chain.steps_done)     # continue the same chain
        counts = census_of_split(g.n, chain.M, chain.O)
        rows.append({"chain": chain_number, "steps": k, "mutual pairs": len(chain.M),
                     **dict(zip(TRIAD_NAMES, counts.tolist()))})
    return rows


def run(network, model, n_chains, seed, workers):
    path = RESULTS_DIR / "convergence" / f"{network}_{model}.csv"
    if path.exists():
        print(f"{network}, model {model}: already done")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(workers, n_chains), _start_worker, (network,)) as pool:
        chains = pool.map(follow_chain, [(model, c, seed) for c in range(n_chains)], chunksize=1)
    write_rows(path, [row for rows in chains for row in rows], "w")
    print(f"{network}, model {model}: finished in {(time.time() - start) / 60:.1f} min")


def distance_from_random(network, model):
    """How far the chains are from a random graph at every checkpoint.

    For each triad: |mean of the chains - mean of the random graphs| / std of the
    random graphs. We keep the largest of the 13 values. A chain that has forgotten
    the real graph gives about 1, because it is itself a random graph.
    Returns (steps, distances); the first value, at step 0, is the real graph."""
    rows = read_rows(RESULTS_DIR / "random_graphs" / f"{network}_{model}.csv")
    counts = np.array([[float(r[f"exact {t}"]) for t in CONNECTED] for r in rows])
    real, mean, std = counts[0], counts[1:].mean(axis=0), counts[1:].std(axis=0, ddof=1)

    steps, distances = [0.0], [np.max(np.abs(real - mean) / std)]
    chains = read_rows(RESULTS_DIR / "convergence" / f"{network}_{model}.csv")
    for k in CHECKPOINTS:
        at_k = np.mean([[float(r[t]) for t in CONNECTED] for r in chains if float(r["steps"]) == k],
                       axis=0)
        steps.append(k)
        distances.append(np.max(np.abs(at_k - mean) / std))
    return steps, distances


def main():
    ap = argparse.ArgumentParser(description="Convergence of the chains of null models A and B.")
    ap.add_argument("networks", nargs="*", help=f"default: all ({', '.join(DATASETS)})")
    ap.add_argument("--chains", type=int, default=5, help="chains per network and model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    unknown = set(args.networks) - set(DATASETS)
    if unknown:
        ap.error(f"unknown network: {', '.join(unknown)}")
    for network in args.networks or DATASETS:
        for model in CHAINS:
            run(network, model, args.chains, args.seed, args.workers)


if __name__ == "__main__":
    main()
