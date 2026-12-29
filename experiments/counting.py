"""Exact vs approximate counting on the real networks: time and error (RQ3).

    python3 -m experiments.counting                     # run it alone: it measures times

For every network it times our fast census, igraph's triad census, ESU and RAND-ESU
with a few settings, and compares the RAND-ESU estimates with the exact counts.
Writes results/counting.csv, one row per run. The graph is built only once, and
building it is not included in the times.
"""
import argparse
import csv
import time

import numpy as np

from src.datasets import DATASETS
from src.motif_counting import count_esu, count_rand_esu, igraph_graph
from src.preprocessing import load_processed
from src.triads import CONNECTED, census_of_split

from .random_graphs import RESULTS_DIR

# Same q = 0.1 with the cut at each of the three levels, and a stronger cut (q = 0.01)
CUT_PROBS = [(0, 0, 0.9), (0, 0.9, 0), (0.9, 0, 0), (0, 0.9, 0.9)]
COLUMNS = ["network", "method", "run", "seconds", "mean error", "max error",
           *(f"error {t}" for t in CONNECTED)]


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return time.perf_counter() - start, result


def measure(network, exact_runs, runs):
    """All the rows of one network."""
    g = load_processed(network)
    G = igraph_graph(g.n, g.arcs)
    census_of_split(g.n, g.M, g.O)                     # numba compiles at the first call
    rows = []

    def add(method, run, seconds, counts, exact):
        error = np.abs(counts - exact) / exact         # relative error of the 13 triads
        rows.append({"network": network, "method": method, "run": run, "seconds": seconds,
                     "mean error": error.mean(), "max error": error.max(),
                     **{f"error {t}": e for t, e in zip(CONNECTED, error)}})

    exact = census_of_split(g.n, g.M, g.O)[3:].astype(float)
    for run in range(exact_runs):
        for method, function, args in (("fast census", census_of_split, (g.n, g.M, g.O)),
                                       ("igraph census", lambda: np.array(list(G.triad_census())), ()),
                                       ("ESU", count_esu, (G,))):
            seconds, counts = timed(function, *args)
            assert np.array_equal(counts[3:], exact), f"{method} is not exact on {network}"
            add(method, run, seconds, counts[3:], exact)
    for cut_prob in CUT_PROBS:
        for run in range(runs):
            seconds, estimate = timed(count_rand_esu, G, cut_prob, run)
            add("RAND-ESU " + " ".join(f"{c:g}" for c in cut_prob), run, seconds, estimate[3:], exact)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Time and error of ESU and RAND-ESU.")
    ap.add_argument("networks", nargs="*", help=f"default: all ({', '.join(DATASETS)})")
    ap.add_argument("--exact-runs", type=int, default=3, help="runs of every exact method")
    ap.add_argument("--runs", type=int, default=20, help="runs of every RAND-ESU setting")
    args = ap.parse_args()
    networks = args.networks or list(DATASETS)
    if set(networks) - set(DATASETS):
        ap.error(f"the networks are {', '.join(DATASETS)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "counting.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        for network in networks:
            rows = measure(network, args.exact_runs, args.runs)
            writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()}
                             for r in rows)
            f.flush()
            print(network)
            esu = np.mean([r["seconds"] for r in rows if r["method"] == "ESU"])
            for method in dict.fromkeys(r["method"] for r in rows):
                mine = [r for r in rows if r["method"] == method]
                seconds = np.mean([r["seconds"] for r in mine])
                print(f"  {method:20s}{seconds:9.3f} s  {esu / seconds:7.1f}x"
                      f"   error: mean {np.mean([r['mean error'] for r in mine]):.2%},"
                      f" max {np.max([r['max error'] for r in mine]):.2%}")
    print("saved results/counting.csv")


if __name__ == "__main__":
    main()
