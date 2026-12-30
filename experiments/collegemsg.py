"""Why is the profile of CollegeMsg the opposite of the others? (exploratory)

We looked at this after seeing the results, so it is not a test of a theory.

    python3 -m experiments.collegemsg

It has two parts.

1. Hubs. We remove from every network the 1%, 5% and 10% of nodes with the
   highest degree (in + out), and compare what is left with new random graphs of
   null model B. Is the profile of CollegeMsg due to a few very active users?
   Control: removing the hubs could create closed triads by itself. So we do the
   same to random graphs of CollegeMsg, where there is nothing to find: their
   closed triads must be about as many as in the random graphs.

2. Clustering. The paper that introduced CollegeMsg (Panzarasa, Opsahl and Carley,
   2009, p. 926) finds more clustering than in random networks with the same
   degrees; we find fewer closed triads. We compute their clustering coefficient
   again, on the undirected network and with NetworkX, so that nothing depends
   on our own null models and census.

Writes, in results/collegemsg/:
    counts/<case>.csv   the triads of every graph, one file per case. Files that
                        already exist are skipped: delete them to run again.
    hubs.csv            z-scores and closed triads of every case
    clustering.csv      the clustering coefficients
The rows of hubs.csv with 0% removed come from experiments/random_graphs.py.
"""
import argparse
import multiprocessing
import time

import networkx as nx
import numpy as np

from src.datasets import DATASETS
from src.null_model_b import arcs_from_split, check_same_constraints, random_graph_B
from src.preprocessing import DirectedGraph, clean_and_relabel, load_processed, split_mutual_oneway
from src.triads import CONNECTED, TRIAD_NAMES, census_of_split, z_scores

from . import random_graphs
from .random_graphs import RESULTS_DIR, _start_worker, read_rows, write_rows
from .zscores import save

OUT_DIR = RESULTS_DIR / "collegemsg"
PERCENTAGES = [1, 5, 10]                 # nodes removed, those with the highest degree
CONTROL = ("CollegeMsg", 5)              # the case repeated on random graphs
CLOSED = ["030T", "030C", "120D", "120U", "120C", "210", "300"]


# --------------------------------------------------------------------------
# Part 1: the network without its hubs
# --------------------------------------------------------------------------
def without_hubs(g, percent):
    """g without the `percent`% of nodes with the highest degree (in + out).
    Nodes left without arcs are dropped: they are in no connected triad."""
    degree = np.bincount(g.arcs.ravel(), minlength=g.n)
    is_hub = np.zeros(g.n, dtype=bool)
    is_hub[np.argsort(-degree, kind="stable")[:g.n * percent // 100]] = True
    kept = g.arcs[~is_hub[g.arcs[:, 0]] & ~is_hub[g.arcs[:, 1]]]
    arcs, labels = clean_and_relabel(kept)
    M, O = split_mutual_oneway(arcs, len(labels))
    return DirectedGraph(g.name, len(labels), arcs, M, O, labels)


def seed_of(network, percent, control, graph, seed):
    """Every random graph has its own seed, different from those of the other experiments."""
    key = (list(DATASETS).index(network), 2, percent, control, graph)
    return np.random.SeedSequence(seed, spawn_key=key)


def starting_graph(g, percent, control, steps, seed):
    """The network without hubs. With control = 1, 2, ... the network is first
    replaced by a random graph of model B (whose hubs are the same nodes)."""
    if control:
        M, O, _ = random_graph_B(g, int(steps * g.m), seed_of(g.name, percent, control, 0, seed))
        g = DirectedGraph(g.name, g.n, arcs_from_split(M, O), M, O, g.node_labels)
    return without_hubs(g, percent)


def count_one(job):
    """One row: graph 0 is the network without hubs, the others are random graphs."""
    percent, control, graph, steps, seed = job
    g = starting_graph(random_graphs._graph, percent, control, steps, seed)
    M, O = g.M, g.O
    if graph > 0:
        M, O, _ = random_graph_B(g, int(steps * g.m), seed_of(g.name, percent, control, graph, seed))
        check_same_constraints(g, M, O)
    return {"graph": graph or "real", "steps": steps, "seed": seed, "nodes": g.n, "arcs": g.m,
            **dict(zip(TRIAD_NAMES, census_of_split(g.n, M, O).tolist()))}


def counts_file(network, percent, control):
    name = f"{network}_without_{percent}" + (f"_control_{control}" if control else "")
    return OUT_DIR / "counts" / f"{name}.csv"


def run_cases(network, cases, n_graphs, steps, seed, workers):
    """Generate and count the graphs of the missing cases (percent, control) of one network."""
    for case in cases:
        rows = read_rows(counts_file(network, *case))
        if rows and (len(rows), float(rows[0]["steps"]), int(rows[0]["seed"])) != (n_graphs + 1, steps, seed):
            raise SystemExit(f"{counts_file(network, *case)} was made with other settings "
                             "(graphs, steps or seed): delete it or move it first")
    cases = [c for c in cases if not counts_file(network, *c).exists()]
    if not cases:
        print(f"{network}: already done")
        return
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, _start_worker, (network,)) as pool:
        for percent, control in cases:
            start = time.time()
            jobs = [(percent, control, i, steps, seed) for i in range(n_graphs + 1)]
            write_rows(counts_file(network, percent, control), pool.map(count_one, jobs, chunksize=1), "w")
            print(f"{network}, without {percent}%{f', control {control}' if control else ''}: "
                  f"finished in {(time.time() - start) / 60:.1f} min")


def summary(network, percent, control, rows, prefix=""):
    """One row of hubs.csv: closed triads, real / random, and the z-score of every triad."""
    counts = np.array([[float(r[prefix + t]) for t in TRIAD_NAMES] for r in rows])
    z, _, _ = z_scores(counts[0], counts[1:])
    closed = counts[:, [TRIAD_NAMES.index(t) for t in CLOSED]].sum(axis=1)
    z_closed, mean, _ = z_scores(closed[:1], closed[1:, None])
    g = load_processed(network)
    return {"network": network, "removed %": percent, "control": control or "",
            "nodes": rows[0].get("nodes", g.n), "arcs": rows[0].get("arcs", g.m), "graphs": len(rows) - 1,
            "closed": int(closed[0]), "closed random": float(mean[0]),
            "ratio": float(closed[0] / mean[0]), "z closed": float(z_closed[0]),
            **{f"z {t}": float(z[TRIAD_NAMES.index(t)]) for t in CONNECTED}}


def summarise(n_controls):
    """hubs.csv from the counts of all the cases that are ready."""
    rows = []
    for network in DATASETS:
        full = read_rows(RESULTS_DIR / "random_graphs" / f"{network}_B.csv")
        if full:
            rows.append(summary(network, 0, 0, full, prefix="exact "))
        cases = [(p, 0) for p in PERCENTAGES]
        if network == CONTROL[0]:
            cases += [(CONTROL[1], c) for c in range(1, n_controls + 1)]
        for percent, control in cases:
            counts = read_rows(counts_file(network, percent, control))
            if counts:
                rows.append(summary(network, percent, control, counts))
    save("collegemsg/hubs.csv", rows)
    return rows


def print_hubs(rows):
    """Closed triads of every case, and how similar its profile is to email-Eu-core."""
    def profile(r):                      # the correlation does not depend on the scale,
        return [r[f"z {t}"] for t in CONNECTED]          # so there is no need to normalise

    email = next((profile(r) for r in rows if r["network"] == "email-Eu-core" and r["removed %"] == 0), None)
    print(f"\n{'network':15s}{'removed':>8s}{'nodes':>8s}{'arcs':>11s}{'closed real/random':>20s}{'z':>9s}"
          f"{'corr. with email':>18s}")
    for r in rows:
        if not r["control"]:
            corr = "" if email is None else f"{np.corrcoef(profile(r), email)[0, 1]:.2f}"
            print(f"{r['network']:15s}{r['removed %']:>7d}%{int(r['nodes']):>8,}{int(r['arcs']):>11,}"
                  f"{r['ratio']:>20.2f}{r['z closed']:>9.1f}{corr:>18s}")
    ratios = [r["ratio"] for r in rows if r["control"]]
    if ratios:
        print(f"control, {len(ratios)} random graphs of {CONTROL[0]} without {CONTROL[1]}%: closed real/random "
              f"{min(ratios):.2f}-{max(ratios):.2f}, mean {np.mean(ratios):.2f}")


# --------------------------------------------------------------------------
# Part 2: the clustering coefficient of the original paper
# --------------------------------------------------------------------------
def same_ties(G, seed):
    """Random network with the same number of nodes and ties."""
    return nx.gnm_random_graph(G.number_of_nodes(), G.number_of_edges(), seed=seed)


def same_degrees_swaps(G, seed):
    """Random network where every node keeps its degree: 10 accepted swaps per tie."""
    R = G.copy()
    ties = G.number_of_edges()
    return nx.double_edge_swap(R, nswap=10 * ties, max_tries=1000 * ties, seed=seed)


def same_degrees_configuration(G, seed):
    """Configuration model. Self-loops and repeated ties are deleted, so the hubs
    lose a few ties."""
    R = nx.Graph(nx.configuration_model([d for _, d in G.degree()], seed=seed))
    R.remove_edges_from(list(nx.selfloop_edges(R)))
    return R


def clustering(seed, n_graphs=20):
    """clustering.csv: 3 * triangles / connected triples, as in the paper. NetworkX
    is slow (some seconds per graph) and the values change very little: 20 are enough."""
    G = nx.Graph()
    G.add_edges_from(load_processed("CollegeMsg").arcs.tolist())
    rows = [{"network": "real", "graphs": 1, "clustering": nx.transitivity(G), "std": 0.0, "paper": 0.0568}]
    for name, generate, paper in [("same number of ties", same_ties, 0.0077),
                                  ("same degrees, swaps", same_degrees_swaps, 0.0139),
                                  ("same degrees, configuration model", same_degrees_configuration, 0.0139)]:
        values = [nx.transitivity(generate(G, seed + i)) for i in range(n_graphs)]
        rows.append({"network": name, "graphs": n_graphs, "clustering": float(np.mean(values)),
                     "std": float(np.std(values, ddof=1)), "paper": paper})
    save("collegemsg/clustering.csv", rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Why is the profile of CollegeMsg the opposite of the others?")
    ap.add_argument("networks", nargs="*", help=f"for part 1; default: all ({', '.join(DATASETS)})")
    ap.add_argument("--graphs", type=int, default=100, help="random graphs per case")
    ap.add_argument("--steps", type=float, default=100, help="steps per graph, as a multiple of |E|")
    ap.add_argument("--controls", type=int, default=10, help="random graphs used as a control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    unknown = set(args.networks) - set(DATASETS)
    if unknown:
        ap.error(f"unknown network: {', '.join(unknown)}")
    (OUT_DIR / "counts").mkdir(parents=True, exist_ok=True)

    print("Clustering coefficient of CollegeMsg (undirected)")
    for r in clustering(args.seed):
        print(f"  {r['network']:35s}{r['clustering']:8.4f}   paper: {r['paper']}")

    for network in args.networks or DATASETS:
        cases = [(p, 0) for p in PERCENTAGES]
        if network == CONTROL[0]:
            cases += [(CONTROL[1], c) for c in range(1, args.controls + 1)]
        run_cases(network, cases, args.graphs, args.steps, args.seed, args.workers)
    print_hubs(summarise(args.controls))


if __name__ == "__main__":
    main()
