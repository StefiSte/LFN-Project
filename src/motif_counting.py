"""Exact vs approximate counting of the 3-node motifs (RQ3): ESU and RAND-ESU.

Both use igraph's `motifs_randesu` (Wernicke 2006), which enumerates every
connected induced subgraph on 3 nodes and returns one count per igraph
"isoclass" (the 16 possible directed 3-node patterns):
  * ESU      : cut_prob = (0, 0, 0)  -> exact counts;
  * RAND-ESU : cut_prob = (c1, c2, c3): at level d of the search tree each branch
               is cut with probability c_d, so every subgraph is seen with
               probability q = (1 - c1)(1 - c2)(1 - c3). The counts are divided
               by q, so they estimate the true counts (unbiased on average).
               Marco's p_d (probability of KEEPING a branch, esu.py on branch
               bruno) is 1 - c_d: his p = (1, 1, 0.5) is cut_prob = (0, 0, 0.5).

The igraph isoclass numbers are NOT in the order of TRIAD_NAMES. The mapping
isoclass -> MAN name is built here in code: for each isoclass we build its
3-node graph with igraph and ask src/triads.py's triad_census which pattern it is.

Both functions return 16 values in the order of TRIAD_NAMES; the three
unconnected patterns (003, 012, 102) are not seen by ESU and are NaN.

Usage from the Project folder:
    python3 -m src.motif_counting CollegeMsg --method esu
    python3 -m src.motif_counting CollegeMsg --method randesu --cut-prob 0,0,0.5 --seed 0
    -> results/<name>/counting/<method>.json  (counts and running time)

Usage from Python:
    from src.preprocessing import load_processed
    from src.motif_counting import count_triads_esu, count_triads_randesu
    g = load_processed("CollegeMsg")
    exact = count_triads_esu(g)
    approx = count_triads_randesu(g, cut_prob=[0, 0, 0.5], seed=0)
"""
import argparse
import json
import random
import re
import time
from functools import lru_cache

import numpy as np

try:                                    # works both with "python3 -m src.motif_counting"
    from .preprocessing import load_processed, PROJECT_DIR
    from .triads import TRIAD_NAMES, triad_census
except ImportError:                     # ... and with "python3 motif_counting.py" from src/
    from preprocessing import load_processed, PROJECT_DIR
    from triads import TRIAD_NAMES, triad_census

MOTIF_SIZE = 3


@lru_cache(maxsize=1)
def isoclass_to_man():
    """Tuple of 16 names: isoclass_to_man()[c] = MAN name of igraph isoclass c.
    Built by running the triad census on the 3-node graph of every isoclass."""
    import igraph as ig
    names = []
    for c in range(16):
        H = ig.Graph.Isoclass(MOTIF_SIZE, c, directed=True)
        arcs = np.array(H.get_edgelist(), dtype=np.int64).reshape(-1, 2)
        census = triad_census(MOTIF_SIZE, arcs)
        found = np.flatnonzero(census)
        assert len(found) == 1 and census[found[0]] == 1, f"isoclass {c} is not one triad"
        names.append(TRIAD_NAMES[int(found[0])])
    assert sorted(names) == sorted(TRIAD_NAMES), "isoclasses do not cover the 16 triads"
    return tuple(names)


def _to_triad_order(by_isoclass):
    """Reorder igraph's per-isoclass counts into the order of TRIAD_NAMES."""
    out = np.full(16, np.nan)
    for c, name in enumerate(isoclass_to_man()):
        out[TRIAD_NAMES.index(name)] = by_isoclass[c]
    return out


def _motifs(g, cut_prob, seed=None):
    """igraph's motifs_randesu on graph g, with igraph's random generator seeded."""
    import igraph as ig
    G = ig.Graph(n=g.n, edges=np.asarray(g.arcs).tolist(), directed=True)
    if seed is not None:                 # igraph draws from Python's `random` module
        ig.set_random_number_generator(random.Random(seed))
    try:
        counts = G.motifs_randesu(size=MOTIF_SIZE, cut_prob=list(cut_prob))
    finally:
        if seed is not None:
            ig.set_random_number_generator(random)
    return np.array(counts, dtype=float)


def count_triads_esu(g):
    """Exact counts of the 13 connected triads with ESU.
    Returns 16 values in the order of TRIAD_NAMES (003, 012, 102 are NaN)."""
    return _to_triad_order(_motifs(g, [0.0] * MOTIF_SIZE))


def count_triads_randesu(g, cut_prob, seed):
    """RAND-ESU estimate of the counts of the 13 connected triads.

    cut_prob : 3 probabilities, one per level of the search tree, of cutting a branch
    seed     : seed of igraph's random generator (same seed -> same estimate)
    Returns 16 values in the order of TRIAD_NAMES (003, 012, 102 are NaN), already
    divided by the sampling probability q = prod(1 - cut_prob).
    """
    cut_prob = [float(c) for c in cut_prob]
    if len(cut_prob) != MOTIF_SIZE or not all(0 <= c < 1 for c in cut_prob):
        raise ValueError(f"cut_prob must be {MOTIF_SIZE} numbers in [0, 1)")
    q = float(np.prod([1 - c for c in cut_prob]))
    return _to_triad_order(_motifs(g, cut_prob, seed)) / q


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="RQ3: count the 3-node motifs with ESU or RAND-ESU.")
    ap.add_argument("name", help="processed dataset, e.g. CollegeMsg")
    ap.add_argument("--method", choices=["esu", "randesu"], default="esu")
    ap.add_argument("--cut-prob", default="0,0,0.5",
                    help="RAND-ESU only: comma-separated probabilities of cutting a "
                         "branch at levels 1, 2, 3")
    ap.add_argument("--seed", type=int, default=0, help="RAND-ESU only: seed")
    args = ap.parse_args()

    g = load_processed(args.name)
    isoclass_to_man()                    # build the mapping before starting the clock
    t0 = time.perf_counter()             # the time includes building the igraph graph
    if args.method == "esu":
        cut_prob, seed = [0.0] * MOTIF_SIZE, args.seed
        counts = count_triads_esu(g)
    else:
        cut_prob = [float(x) for x in args.cut_prob.split(",")]
        seed = args.seed
        counts = count_triads_randesu(g, cut_prob, seed)
    seconds = time.perf_counter() - t0

    result = {
        "dataset": args.name, "method": args.method, "cut_prob": cut_prob, "seed": seed,
        "sampling_probability": float(np.prod([1 - c for c in cut_prob])),
        "seconds": round(seconds, 4),
        "counts": {t: (None if np.isnan(c) else float(c)) for t, c in zip(TRIAD_NAMES, counts)},
        "counts_list": [None if np.isnan(c) else float(c) for c in counts],
        "P": 1,
        "factor": None,
        "model": "triad_counting",
    }
    out_dir = PROJECT_DIR / "results" / args.name / "counting"
    out_dir.mkdir(parents=True, exist_ok=True)
    legacy_out = out_dir / f"{args.method}.json"
    with open(legacy_out, "w") as f:
        json.dump(result, f, indent=2)
    if args.method == "esu":
        run_name = f"esu_s{seed}"
    else:
        cut_label = re.sub(r"[^0-9A-Za-z.-]+", "-", "-".join(f"{x:g}" for x in cut_prob))
        run_name = f"{args.method}_cp{cut_label}_s{seed}"
    out = out_dir / f"{run_name}.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"{args.name}: {args.method}"
          + (f", cut_prob = {cut_prob}, seed = {seed}" if args.method == "randesu" else "")
          + f"  ({seconds:.2f} s)")
    for t, c in zip(TRIAD_NAMES, counts):
        print(f"  {t:5s} {'not connected' if np.isnan(c) else f'{c:,.1f}'}")
    print(f"saved to {out.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
