#!/usr/bin/env python3
"""ESU (exact) and RAND-ESU (approximate) on a SNAP dataset of your choice, from the terminal.

Merges into a single interactive script:
    scripts_ESU/esu_*.py   exact ESU in pure Python (+ check with igraph)
    rand_esu_snap.py       RAND-ESU with igraph (motifs_randesu)
    esu.py                 RAND-ESU in pure Python (used only if igraph is missing)
The algorithm logic and the output format are those of the original scripts
(now archived). In addition, RAND-ESU per-run and total times are printed.

Datasets (files in the "dataset" folder next to this script, .txt or .txt.gz):
    CollegeMsg      CollegeMsg.txt
    email-Eu-core   email-Eu-core.txt
    wiki-Vote       Wiki-Vote.txt
    soc-Epinions1   soc-Epinions1.txt
    ego-Twitter     twitter_combined.txt

Counted triads (INDUCED subgraphs on 3 nodes):
    030T  transitive   A->B, B->C, A->C
    030C  cycle        A->B, B->C, C->A
    300   all mutual   A<->B, B<->C, A<->C

USAGE:
    python esu_randesu.py
then answer the questions (dataset, algorithm, RAND-ESU probabilities and runs,
saving). If you choose to save, the results go to
    results/<dataset>_<algorithm>_<date-time>/
with results.txt (identical to the terminal output) and the CSV files.

DEPENDENCIES: Python >= 3.8. python-igraph (pip install python-igraph) for the
ESU check and for RAND-ESU; without igraph, RAND-ESU uses the pure Python version.
"""

import csv
import gzip
import os
import random
import statistics
import sys
import time
from datetime import datetime

try:
    import igraph as ig
except ImportError:
    ig = None

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(HERE, "dataset")
RESULTS_DIR = os.path.join(HERE, "results")

K = 3
TRIADS = ["030T", "030C", "300"]

DATASETS = {
    # name          SNAP file
    "CollegeMsg": "CollegeMsg.txt",
    "email-Eu-core": "email-Eu-core.txt",
    "wiki-Vote": "Wiki-Vote.txt",
    "soc-Epinions1": "soc-Epinions1.txt",
    "ego-Twitter": "twitter_combined.txt",
}
SNAP_PAGE = {
    "CollegeMsg": "https://snap.stanford.edu/data/CollegeMsg.html",
    "email-Eu-core": "https://snap.stanford.edu/data/email-Eu-core.html",
    "wiki-Vote": "https://snap.stanford.edu/data/wiki-Vote.html",
    "soc-Epinions1": "https://snap.stanford.edu/data/soc-Epinions1.html",
    "ego-Twitter": "https://snap.stanford.edu/data/ego-Twitter.html",
}

# Exact counts already obtained with ESU (and equal to igraph triad_census),
# same as ESATTI_NOTI in rand_esu_snap.py (+ CollegeMsg from results/esu_esatto.csv)
KNOWN_EXACT = {
    "CollegeMsg": {"030T": 1962, "030C": 66, "300": 2491},
    "email-Eu-core": {"030T": 5639, "030C": 419, "300": 34185},
    "wiki-Vote": {"030T": 462715, "030C": 6795, "300": 2119},
    "soc-Epinions1": {"030T": 531325, "030C": 7656, "300": 160097},
    "ego-Twitter": {"030T": 3400791, "030C": 23165, "300": 1818304},
}

# Adjacency representation (rows of the adjacency matrix of nodes A, B, C)
ADJACENCY = {
    "030T": "011/001/000",   # A->B, A->C, B->C
    "030C": "010/001/100",   # A->B, B->C, C->A
    "300":  "011/101/110",   # all pairs reciprocal
}

# Edges of one representative of each class (nodes 0=A, 1=B, 2=C)
REPRESENTATIVE_EDGES = {
    "030T": [(0, 1), (0, 2), (1, 2)],                          # A->B, A->C, B->C
    "030C": [(0, 1), (1, 2), (2, 0)],                          # A->B, B->C, C->A
    "300":  [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)],  # all mutual
}


# ---------------------------------------------------------------------------
# 0) Output: everything printed also ends up in the txt file
# ---------------------------------------------------------------------------

report_lines = []


def write(text=""):
    print(text, flush=True)
    report_lines.append(text)


def format_time(s):
    if s != s:                      # NaN
        return "?"
    if s < 60:
        return f"{s:.1f} s"
    if s < 3600:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.2f} h"


# ---------------------------------------------------------------------------
# 1) Datasets and graph loading
# ---------------------------------------------------------------------------

def find_file(name):
    """Path of the dataset file in the "dataset" folder (or None if missing)."""
    if not os.path.isdir(DATASET_DIR):
        return None
    expected = DATASETS[name].lower()
    for f in sorted(os.listdir(DATASET_DIR)):
        if f.lower() in (expected, expected + ".gz"):
            return os.path.join(DATASET_DIR, f)
    return None


def load_graph(path):
    """Reads the SNAP edge list (lines "u v [t]", comments starting with "#") and builds the directed graph.

    - skips comment lines and columns after the second one (e.g. the CollegeMsg timestamp);
    - duplicate edges u -> v become ONE single edge;
    - removes self-loops (u -> u).

    Returns:
      succ[u]      = set of successors of u                  (outgoing edges)
      neighbors[u] = set of neighbours of u ignoring direction
                     (needed by ESU, which looks for groups of connected nodes)
      n_edges      = number of directed edges
    """
    open_fn = gzip.open if path.endswith(".gz") else open
    edges = set()
    with open_fn(path, "rt") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u != v:
                edges.add((u, v))

    nodes = sorted({x for edge in edges for x in edge})
    succ = {u: set() for u in nodes}
    neighbors = {u: set() for u in nodes}
    for u, v in edges:
        succ[u].add(v)
        neighbors[u].add(v)
        neighbors[v].add(u)
    return succ, neighbors, len(edges)


# ---------------------------------------------------------------------------
# 2) Type of a triad
# ---------------------------------------------------------------------------

def triad_type(succ, a, b, c):
    """Returns '030T', '030C', '300' or None (all other types)."""
    edges = [(x, y) for x, y in ((a, b), (b, a), (a, c), (c, a), (b, c), (c, b))
             if y in succ[x]]
    if len(edges) == 6:
        return "300"
    if len(edges) == 3:
        pairs = {frozenset(e) for e in edges}
        if len(pairs) == 3:  # 3 distinct connected pairs, no reciprocal edge
            out_degrees = [sum(1 for x, _ in edges if x == n) for n in (a, b, c)]
            # cycle: each node has 1 outgoing edge; transitive: one node has 2
            return "030C" if out_degrees == [1, 1, 1] else "030T"
    return None


# ---------------------------------------------------------------------------
# 3) Exact ESU in pure Python (as in scripts_ESU/esu_*.py, with progress)
# ---------------------------------------------------------------------------

def esu(succ, neighbors, k=3, every=10.0):
    """EXACT count with ESU. Returns ({triad: count}, total leaves).

    Search tree: level 1 = start node v, then at each level one neighbour at a time
    is added, until the group has k nodes. Each leaf is found exactly once
    thanks to: only nodes with id > v; only "exclusive" neighbours of the new node w.
    Every `every` seconds it prints the progress with an estimate of the remaining time (ETA).
    """
    counts = {t: 0 for t in TRIADS}
    found = [0]                              # leaves = connected subgraphs of k nodes

    def extend(group, extension, v, neighborhood):
        extension = list(extension)
        while extension:
            w = extension.pop()
            new = group + [w]
            if len(new) == k:                # leaf: classify the subgraph
                found[0] += 1
                t = triad_type(succ, *new)
                if t is not None:
                    counts[t] += 1
                continue
            exclusive = {u for u in neighbors[w] if u > v and u not in neighborhood}
            extend(new, extension + list(exclusive), v, neighborhood | neighbors[w])

    # Work of a root v ~ C(|N+(v)|, 2) + sum_w |N(w)|, with N+(v) = neighbours with id > v
    roots = list(neighbors)
    work = []
    for v in roots:
        higher = [u for u in neighbors[v] if u > v]
        work.append(len(higher) * (len(higher) - 1) // 2 + sum(len(neighbors[u]) for u in higher))
    total_work = sum(work) or 1
    done = 0
    t0 = time.perf_counter()
    next_report = t0 + every
    n = len(roots)

    for i, v in enumerate(roots):            # level 1: start node
        extension = [u for u in neighbors[v] if u > v]
        extend([v], extension, v, neighbors[v] | {v})
        done += work[i]
        now = time.perf_counter()
        if now >= next_report:
            next_report = now + every
            elapsed = now - t0
            fraction = done / total_work
            eta = elapsed * (1 - fraction) / fraction if fraction > 0 else float("nan")
            write(f"  [progress] roots {i + 1:,}/{n:,} ({100 * (i + 1) / n:5.1f}%) | "
                  f"work ~{100 * fraction:5.1f}% | subgraphs found {found[0]:,} | "
                  f"elapsed {format_time(elapsed)} | ETA ~{format_time(eta)}")
    return counts, found[0]


# ---------------------------------------------------------------------------
# 4) igraph: graph, ESU check, ESU/RAND-ESU (as in rand_esu_snap.py)
# ---------------------------------------------------------------------------

def igraph_graph(succ):
    """The same cleaned graph (no self-loops or duplicates) as an igraph.Graph."""
    index = {u: i for i, u in enumerate(succ)}
    edges = [(index[u], index[v]) for u, s in succ.items() for v in s]
    return ig.Graph(n=len(index), edges=edges, directed=True)


def igraph_classes():
    """igraph isoclass ids (directed 3-node motifs) of the 3 triads."""
    return {t: ig.Graph(n=3, edges=e, directed=True).isoclass()
            for t, e in REPRESENTATIVE_EDGES.items()}


def igraph_check(g):
    """Counts 030T, 030C, 300 with igraph triad_census. Returns ({triad: n}, time_s)."""
    t0 = time.perf_counter()
    census = g.triad_census()
    return {t: int(census[t]) for t in TRIADS}, time.perf_counter() - t0


def rand_esu_igraph(g, iso, prob=None, seed=None):
    """ESU if prob is None, otherwise RAND-ESU with prob = [p1, p2, p3], using igraph.

    igraph walks the ESU tree and at level d cuts each branch with
    probability cut_prob[d] = 1 - p_d. Each subgraph is therefore seen with
    probability p1*p2*p3, and dividing the count by this product gives
    an unbiased estimate (on average) of the true count.
    """
    if prob is None:
        prob = [1.0, 1.0, 1.0]
    if seed is not None:
        random.seed(seed)            # python-igraph uses the random module's generator
    counts = g.motifs_randesu(size=3, cut_prob=[1.0 - p for p in prob])
    factor = prob[0] * prob[1] * prob[2]
    return {t: counts[iso[t]] / factor for t in TRIADS}


# ---------------------------------------------------------------------------
# 5) RAND-ESU in pure Python (as in esu.py), used only if igraph is missing
# ---------------------------------------------------------------------------

def rand_esu_python(succ, neighbors, k=3, prob=None, seed=None):
    """ESU if prob is None, otherwise RAND-ESU with prob = [p1, ..., pk] (pure Python).

    Same tree as ESU, but at level d each branch is entered only with
    probability p_d; the count is divided by p1*p2*...*pk.
    """
    if prob is None:
        prob = [1.0] * k
    rng = random.Random(seed)
    counts = {t: 0 for t in TRIADS}

    def extend(group, extension, v, neighborhood):
        level = len(group) + 1             # level of the children in the tree
        p = prob[level - 1]
        extension = list(extension)
        while extension:
            w = extension.pop()
            if p < 1.0 and rng.random() >= p:  # RAND-ESU: skip this branch
                continue
            new = group + [w]
            if len(new) == k:                # leaf: classify the subgraph
                t = triad_type(succ, *new)
                if t is not None:
                    counts[t] += 1
                continue
            exclusive = {u for u in neighbors[w] if u > v and u not in neighborhood}
            extend(new, extension + list(exclusive), v, neighborhood | neighbors[w])

    for v in neighbors:                      # level 1: start node
        if prob[0] < 1.0 and rng.random() >= prob[0]:
            continue
        extension = [u for u in neighbors[v] if u > v]
        extend([v], extension, v, neighbors[v] | {v})

    factor = 1.0
    for p in prob:
        factor *= p
    return {t: c / factor for t, c in counts.items()}


# ---------------------------------------------------------------------------
# 6) Experiments (output format of the original scripts)
# ---------------------------------------------------------------------------

def run_esu(name, path, succ, neighbors, n_edges, t_start, csv_files):
    """Like main() of scripts_ESU/esu_*.py. Returns the exact counts."""
    write(f"=== Exact ESU (Wernicke 2006) on {name} ===")
    write(f"File: {os.path.relpath(path, HERE)}")
    write(f"Nodes: {len(succ):,}")
    write(f"Edges: {n_edges:,}")
    write()

    t0 = time.perf_counter()
    counts, _ = esu(succ, neighbors, K)
    esu_time = time.perf_counter() - t0
    total_time = time.perf_counter() - t_start

    for t in TRIADS:
        write(f"{t:<5} {counts[t]:>14,}")
    write()
    write(f"ESU time: {format_time(esu_time)} ({esu_time:.2f} s)")
    write(f"Total time: {format_time(total_time)} ({total_time:.2f} s)")

    # --- final check with igraph ---
    write()
    comparison_rows = []
    if ig is None:
        write("igraph check skipped: python-igraph not installed "
              "(pip install python-igraph)")
    else:
        write("Checking with igraph ...")
        cens, t_cens = igraph_check(igraph_graph(succ))
        write(f"=== ESU vs igraph {ig.__version__} comparison ===")
        write(f"{'class':<6} {'ESU':>14} {'igraph':>14}  result")
        for t in TRIADS:
            outcome = "OK" if counts[t] == cens[t] else "DIFFERENT"
            write(f"{t:<6} {counts[t]:>14,} {cens[t]:>14,}  {outcome}")
            comparison_rows.append([t, counts[t], cens[t], outcome])
        write()
        write(f"igraph time (triad_census): {format_time(t_cens)} ({t_cens:.2f} s)")

    csv_files["triad_counts.csv"] = (
        ["class", "adjacency", "count"],
        [[t, ADJACENCY[t], counts[t]] for t in TRIADS])
    if comparison_rows:
        csv_files["igraph_comparison.csv"] = (
            ["class", "esu", "igraph_triad_census", "result"], comparison_rows)
    return counts, esu_time


def run_rand_esu(name, succ, neighbors, n_edges, probabilities, n_runs, use_known_exact,
                 esu_python, csv_files):
    """Like main() of rand_esu_snap.py, plus the total time of the runs.

    use_known_exact: use KNOWN_EXACT instead of re-running ESU.
    esu_python:      (counts, time) of the pure Python ESU already computed (reused only if
                     RAND-ESU also runs in pure Python, so that the speedup is comparable).
    """
    write(f"{name}: {len(succ)} nodes, {n_edges} directed edges\n")
    if ig is not None:
        g = igraph_graph(succ)
        iso = igraph_classes()

        def execute(prob=None, seed=None):
            return rand_esu_igraph(g, iso, prob, seed)
    else:
        write("(python-igraph not installed: RAND-ESU in pure Python, as in esu.py)")

        def execute(prob=None, seed=None):
            return rand_esu_python(succ, neighbors, K, prob, seed)

    # Exact ESU (reference)
    if use_known_exact:
        exact = dict(KNOWN_EXACT[name])
        esu_time = None
        write("ESU (exact): already known counts (ESU not re-run, speedup not computed)")
    elif ig is None and esu_python is not None:
        exact, esu_time = esu_python
        write(f"ESU (exact) in {esu_time:.2f} s")
    else:
        t0 = time.perf_counter()
        exact = execute()
        esu_time = time.perf_counter() - t0
        write(f"ESU (exact) in {esu_time:.2f} s")
    for t in TRIADS:
        write(f"  {t}: {int(exact[t])}")
    csv_files["esu_exact.csv"] = (
        ["triad", "count", "time_s"],
        [[t, int(exact[t]), round(esu_time, 4) if esu_time else ""] for t in TRIADS])

    # RAND-ESU, n_runs times for each choice of probabilities
    run_rows, summary_rows = [], []
    csv_files["randesu_runs.csv"] = (
        ["probabilities", "run", "seed"] + TRIADS + ["time_s"], run_rows)
    csv_files["randesu_summary.csv"] = (
        ["probabilities", "fraction", "triad", "exact", "mean_estimate",
         "error_of_mean_%", "mean_error_%", "std_dev", "cv_%",
         "min", "max", "mean_time_s", "total_time_s", "speedup"], summary_rows)
    seed = 0
    for prob in probabilities:
        fraction = prob[0] * prob[1] * prob[2]
        estimates = {t: [] for t in TRIADS}
        times = []
        for run in range(n_runs):
            seed += 1
            t0 = time.perf_counter()
            estimate = execute(prob, seed)
            times.append(time.perf_counter() - t0)
            for t in TRIADS:
                estimates[t].append(estimate[t])
            run_rows.append([str(prob), run, seed] +
                            [round(estimate[t], 2) for t in TRIADS] + [round(times[-1], 4)])

        mean_time = statistics.mean(times)
        total_time = sum(times)
        speedup = esu_time / mean_time if esu_time else None
        speedup_text = (f" (RAND-ESU {speedup:.1f} times faster than ESU)"
                        if speedup else "")
        write(f"\nRAND-ESU p = {prob}  (fraction of the tree = {fraction:g}), "
              f"{n_runs} runs, mean time {mean_time:.3f} s{speedup_text}")
        for t in TRIADS:
            true = exact[t]
            s = estimates[t]
            mean = statistics.mean(s)
            dev = statistics.stdev(s) if len(s) > 1 else 0.0
            if true:
                mean_err = 100 * statistics.mean(abs(x - true) / true for x in s)
                err_of_mean = 100 * (mean - true) / true
                cv = 100 * dev / true
            else:                                   # triad absent: relative error undefined
                mean_err = err_of_mean = cv = float("nan")
            summary_rows.append([
                str(prob), round(fraction, 4), t, int(true), round(mean, 1), round(err_of_mean, 2),
                round(mean_err, 2), round(dev, 1), round(cv, 2),
                round(min(s), 1), round(max(s), 1), round(mean_time, 4),
                round(total_time, 4), round(speedup, 2) if speedup else "",
            ])
            write(f"  {t}: exact {int(true):5d} | mean estimate {mean:8.1f} "
                  f"({err_of_mean:+.1f}%) | mean error of one run {mean_err:5.1f}% "
                  f"| std dev {dev:7.1f} | min {min(s):.0f}, max {max(s):.0f}")
        write(f"  RAND-ESU time: mean per run {mean_time:.3f} s | "
              f"total {n_runs} runs {format_time(total_time)} ({total_time:.2f} s)")


# ---------------------------------------------------------------------------
# 7) Terminal prompts
# ---------------------------------------------------------------------------

def ask(question, validate, error):
    """Repeats the question until validate(answer) returns a value other than None."""
    while True:
        try:
            answer = input(question).strip()
        except EOFError:
            sys.exit("\nInput ended.")
        value = validate(answer)
        if value is not None:
            return value
        print(f"  {error}")


def yes_no(question, default=False):
    suffix = " [Y/n]: " if default else " [y/N]: "

    def validate(r):
        r = r.lower()
        if r == "":
            return default
        if r in ("y", "yes", "s", "si", "sì"):
            return True
        if r in ("n", "no"):
            return False
        return None
    return ask(question + suffix, validate, "Answer y or n.")


def number_in(minimum, maximum):
    def validate(r):
        return int(r) if r.isdigit() and minimum <= int(r) <= maximum else None
    return validate


def valid_probability(r):
    try:
        p = float(r.replace(",", "."))
    except ValueError:
        return None
    if not 0 < p <= 1:
        return None
    return 1 if p == 1 else p


def choose_dataset():
    names = list(DATASETS)
    print("\nDatasets (dataset/ folder):")
    for i, n in enumerate(names, 1):
        status = "" if find_file(n) else "   [MISSING]"
        print(f"  {i}) {n:<14} {DATASETS[n]}[.gz]{status}")
    while True:
        i = ask(f"Choose the dataset [1-{len(names)}]: ", number_in(1, len(names)),
                f"Enter a number from 1 to {len(names)}.")
        name = names[i - 1]
        path = find_file(name)
        if path:
            return name, path
        print(f"  The file {DATASETS[name]} (or {DATASETS[name]}.gz) is not in the folder\n"
              f"  {DATASET_DIR}\n"
              f"  Download it from {SNAP_PAGE[name]} and put it there, or choose another dataset.")


def choose_probabilities():
    choices = []
    while True:
        print(f"\nProbabilities of triple {len(choices) + 1} (values in (0, 1]; "
              "p1 = root, p3 = leaves; Wernicke recommends p1 = 1):")
        triple = tuple(ask(f"  p{d}: ", valid_probability,
                           "Enter a number greater than 0 and at most 1 (e.g. 0.5).")
                       for d in (1, 2, 3))
        choices.append(triple)
        if not yes_no("Do you want to add another probability triple?"):
            return choices


def main():
    print("=== ESU / RAND-ESU: counting the triads 030T, 030C, 300 ===")
    if ig is None:
        print("(python-igraph not installed: no ESU check, RAND-ESU in pure Python."
              " To install it: pip install python-igraph)")

    name, path = choose_dataset()

    print("\nAlgorithm:\n  1) ESU (exact)\n  2) RAND-ESU (approximate)\n  3) both")
    algo = ask("Choose the algorithm [1-3]: ", number_in(1, 3), "Enter 1, 2 or 3.")
    do_esu, do_rand = algo in (1, 3), algo in (2, 3)

    probabilities, n_runs, use_known_exact = [], 0, False
    if do_rand:
        probabilities = choose_probabilities()
        n_runs = ask("\nNumber of RAND-ESU iterations (runs) for each triple: ",
                     lambda r: int(r) if r.isdigit() and int(r) >= 1 else None,
                     "Enter an integer >= 1 (with at least 2 the std dev is also computed).")
        if not do_esu:
            use_known_exact = yes_no("The errors need the exact count: use the already "
                                     "known one instead of re-running ESU (faster, but no speedup)?")

    save = yes_no("\nDo you want to save the results (results/ folder)?")
    print()

    # --- execution: from here on everything printed also goes into the txt ---
    csv_files = {}
    t_start = time.perf_counter()
    try:
        write(f"Loading {os.path.relpath(path, HERE)} ...")
        succ, neighbors, n_edges = load_graph(path)
        esu_python = None
        if do_esu:
            esu_python = run_esu(name, path, succ, neighbors, n_edges, t_start, csv_files)
        if do_rand:
            if do_esu:
                write()
                write("=" * 70)
                write()
            run_rand_esu(name, succ, neighbors, n_edges, probabilities, n_runs, use_known_exact,
                         esu_python, csv_files)
        if do_esu and do_rand:
            t_tot = time.perf_counter() - t_start
            write()
            write(f"Total time (ESU + RAND-ESU): {format_time(t_tot)} ({t_tot:.2f} s)")
    except KeyboardInterrupt:
        write()
        write("*** Interrupted by the user (Ctrl+C): partial results ***")

    if save:
        algorithm = {1: "ESU", 2: "RAND-ESU", 3: "ESU+RAND-ESU"}[algo]
        folder = os.path.join(RESULTS_DIR, f"{name}_{algorithm}_"
                              f"{datetime.now():%Y-%m-%d_%H-%M-%S}")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "results.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines) + "\n")
        for file_name, (header, rows) in csv_files.items():
            with open(os.path.join(folder, file_name), "w", newline="",
                      encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
        print(f"\nResults saved in {os.path.relpath(folder, HERE)}{os.sep}")


if __name__ == "__main__":
    main()
