"""Generate the random graphs and count their triads (the long experiment).

For every network and null model (A, B) it repeats this for P random graphs, on
several cores:
  1. generate a random graph, with k * |E| steps from the real one and its own seed;
  2. check that it satisfies the constraints of the model;
  3. count its triads exactly;
  4. count them again with RAND-ESU, with each setting of CUT_PROBS (for RQ3);
  5. save everything as one row of results/random_graphs/<network>_<model>.csv.
The first row of every file is the real graph, counted in the same ways.

    python3 -m experiments.random_graphs                       # everything
    python3 -m experiments.random_graphs CollegeMsg wiki-Vote  # only some networks
    python3 -m experiments.random_graphs --graphs 10 --steps 20  # a quick trial

It can be stopped with Ctrl-C and started again with the same command: the rows
already saved are kept. The random graphs are not saved, because their seed is
enough to generate them again. The z-scores are computed from these files by
experiments/zscores.py.
"""
import argparse
import csv
import multiprocessing
import signal
import time

import numpy as np

from src.datasets import DATASETS
from src.motif_counting import count_rand_esu, igraph_graph
from src.null_model_a import check_same_constraints_A, random_graph_A
from src.null_model_b import check_same_constraints, random_graph_B
from src.preprocessing import PROJECT_DIR, load_processed
from src.triads import CONNECTED, TRIAD_NAMES, census_of_split

RESULTS_DIR = PROJECT_DIR / "results"
NULL_MODELS = {                          # function that generates, function that checks
    "A": (random_graph_A, check_same_constraints_A),
    "B": (random_graph_B, check_same_constraints),
}

# RAND-ESU settings (probabilities of cutting a branch at levels 1, 2, 3), both q = 0.1
CUT_PROBS = {"cut 0 0 0.9": (0, 0, 0.9), "cut 0 0.9 0": (0, 0.9, 0)}
METHODS = ["exact", *CUT_PROBS]


# --------------------------------------------------------------------------
# One graph -> one row
# --------------------------------------------------------------------------
def count_all(n, M, O, seed):
    """Counts of one graph with every method: {"exact 030T": ..., "cut 0 0 0.9 030T": ...}."""
    exact = census_of_split(n, M, O)
    row = {f"exact {t}": int(c) for t, c in zip(TRIAD_NAMES, exact)}
    G = igraph_graph(n, np.vstack([M, M[:, ::-1], O]))
    for method, cut_prob in CUT_PROBS.items():
        estimate = dict(zip(TRIAD_NAMES, count_rand_esu(G, cut_prob, seed)))
        row.update({f"{method} {t}": round(estimate[t], 1) for t in CONNECTED})
    return row


def seeds_of(network, model, graph, seed):
    """Two independent seeds, for the chain and for RAND-ESU. They depend only on
    the arguments, so each graph can be generated again without the others.
    The random graphs are number 1, 2, ..., P; number 0 is the real one."""
    key = (list(DATASETS).index(network), list(NULL_MODELS).index(model), graph)
    chain, rand_esu = np.random.SeedSequence(seed, spawn_key=key).spawn(2)
    return chain, int(rand_esu.generate_state(1)[0])


def real_row(g, model, steps, seed):
    _, rand_esu_seed = seeds_of(g.name, model, 0, seed)
    return {"graph": "real", "steps": steps, "seed": seed, "mutual pairs": len(g.M),
            **count_all(g.n, g.M, g.O, rand_esu_seed)}


def random_row(job):
    """Steps 1-4 for one random graph. Runs in a worker process."""
    model, graph, steps, seed = job
    g = _graph
    generate, check = NULL_MODELS[model]
    chain_seed, rand_esu_seed = seeds_of(g.name, model, graph, seed)
    start = time.perf_counter()
    M, O, stats = generate(g, int(steps * g.m), chain_seed)
    seconds = time.perf_counter() - start
    check(g, M, O)
    row = {"graph": graph, "steps": steps, "seed": seed, "mutual pairs": len(M),
           "seconds": round(seconds, 2)}
    row.update({k: round(v / stats["steps"], 5) for k, v in stats.items()      # what happened
                if k.startswith(("accepted", "rejected", "no change"))})       # to the moves
    row.update(count_all(g.n, M, O, rand_esu_seed))
    return row


def _start_worker(network):
    """Every worker loads the network once, and lets the main process handle Ctrl-C."""
    global _graph
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _graph = load_processed(network)


# --------------------------------------------------------------------------
# All the graphs of one network and one model
# --------------------------------------------------------------------------
def read_rows(path):
    """The rows of a results file. A row without its final newline was cut by a
    crash: it is ignored, and its graph is generated again."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    return list(csv.DictReader(line for line in lines if line.endswith("\n")))


def write_rows(path, rows, mode):
    """mode "w" writes a new file with its header, mode "a" adds rows at the end."""
    if mode == "a":
        with open(path, newline="") as f:
            header = next(csv.reader(f))
    else:                                # the random rows have all the columns
        header = list(dict.fromkeys(k for r in reversed(rows) for k in r))
    with open(path, mode, newline="") as f:
        writer = csv.DictWriter(f, header, restval="")
        if mode == "w":
            writer.writeheader()
        writer.writerows(rows)


def run(network, model, n_graphs, steps, seed, workers):
    path = RESULTS_DIR / "random_graphs" / f"{network}_{model}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_rows(path)
    if any(float(r["steps"]) != steps or int(r["seed"]) != seed for r in rows):
        raise SystemExit(f"{path.relative_to(PROJECT_DIR)} was made with other settings "
                         "(steps or seed): delete it or move it first")
    done = {r["graph"] for r in rows}
    jobs = [(model, i, steps, seed) for i in range(1, n_graphs + 1) if str(i) not in done]
    print(f"{network}, model {model}: {n_graphs - len(jobs)} of {n_graphs} graphs already done")
    if not jobs:
        return
    if rows:
        write_rows(path, rows, "w")      # without the row that was cut, if there is one

    start = time.time()
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(workers, len(jobs)), _start_worker, (network,)) as pool:
        for i, row in enumerate(pool.imap_unordered(random_row, jobs), start=1):
            if rows:
                write_rows(path, [row], "a")
            else:                        # first time: start the file with the real graph
                rows = [real_row(load_processed(network), model, steps, seed), row]
                write_rows(path, rows, "w")
            left = (time.time() - start) / i * (len(jobs) - i)
            print(f"  {i}/{len(jobs)} graphs, about {left / 60:.0f} min left   ", end="\r")
    print(f"  finished in {(time.time() - start) / 60:.1f} min" + " " * 30)


def main():
    ap = argparse.ArgumentParser(description="Random graphs of null models A and B, and their triads.")
    ap.add_argument("networks", nargs="*", help=f"default: all ({', '.join(DATASETS)})")
    ap.add_argument("--models", nargs="+", default=list(NULL_MODELS), choices=list(NULL_MODELS))
    ap.add_argument("--graphs", type=int, default=100, help="random graphs per network and model (P)")
    ap.add_argument("--steps", type=float, default=100, help="steps per graph, as a multiple of |E| (k)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5, help="graphs generated at the same time")
    args = ap.parse_args()
    unknown = set(args.networks) - set(DATASETS)
    if unknown:
        ap.error(f"unknown network: {', '.join(unknown)}")

    try:
        for network in args.networks or DATASETS:
            for model in args.models:
                run(network, model, args.graphs, args.steps, args.seed, args.workers)
    except KeyboardInterrupt:
        raise SystemExit("\nstopped: run the same command again to continue from here") from None


if __name__ == "__main__":
    main()
