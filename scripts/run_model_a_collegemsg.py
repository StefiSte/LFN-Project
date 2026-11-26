"""Compare CollegeMsg triads with degree-preserving model A samples."""

import argparse
import csv
import math
import multiprocessing
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import igraph
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loading import load_collegemsg
from src.null_models.model_a import randomize_model_a
from src.triads import CONNECTED_TRIADS, TRIAD_LABELS

OUTCOMES = (
    "swap",
    "triangle",
    "reject_selfloop",
    "reject_multiedge",
    "reject_extra",
)
PRELIMINARY_SAMPLE_COUNT = 100
SIGNIFICANCE_THRESHOLD = 2
MIN_EDGES = 2

EdgeList = list[tuple[int, int]]
DegreeSequence = tuple[list[int], list[int]]
Row = dict[str, Any]
Job = tuple[int, EdgeList, int, int, DegreeSequence]


def triad_counts(edges: EdgeList, n: int) -> dict[str, int]:
    census = igraph.Graph(n=n, edges=edges, directed=True).triad_census()
    return {label: census[label] for label in TRIAD_LABELS}


def degrees(edges: EdgeList, n: int) -> DegreeSequence:
    incoming, outgoing = [0] * n, [0] * n
    for u, v in edges:
        outgoing[u] += 1
        incoming[v] += 1
    return incoming, outgoing


def mutual_pairs(edges: EdgeList) -> int:
    edge_set = set(edges)
    return sum(u < v and (v, u) in edge_set for u, v in edge_set)


def random_graph_worker(
    job: Job,
) -> tuple[Row, Row]:
    seed, edges, n, n_steps, original_degrees = job
    start = time.perf_counter()
    randomized, stats = randomize_model_a(edges, n_steps, seed)
    assert degrees(randomized, n) == original_degrees, (
        f"Degree sequence changed for seed {seed}"
    )
    counts = triad_counts(randomized, n)
    mutual = mutual_pairs(randomized)
    elapsed = time.perf_counter() - start
    result_stats = {
        "seed": seed,
        **{label: stats[label] for label in OUTCOMES},
        "acceptance_rate": stats["acceptance_rate"],
        "elapsed_seconds": elapsed,
        "mutual_pairs": mutual,
    }
    return {"seed": seed, **counts}, result_stats


def write_csv(path: Path, fields: list[str], rows: list[Row]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def load_stage(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[EdgeList, int, Path, dict[str, int], DegreeSequence, int]:
    edges, n = load_collegemsg(args.data)
    m = len(edges)
    if m < MIN_EDGES:
        parser.error("the input graph must contain at least two edges")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    real = triad_counts(edges, n)
    original_degrees = degrees(edges, n)
    n_steps = args.swaps_factor * m
    return edges, n, output, real, original_degrees, n_steps


def convergence_stage(
    args: argparse.Namespace,
    edges: EdgeList,
    n: int,
    output: Path,
    real: dict[str, int],
    n_steps: int,
) -> None:
    m = len(edges)
    _, convergence = randomize_model_a(
        edges,
        n_steps,
        args.seed,
        track_every=args.track_every_factor * m,
        track_fn=partial(triad_counts, n=n),
    )
    convergence_rows = [
        {"step": step, "steps_over_m": step / m, **counts}
        for step, counts in convergence["trace"]
    ]
    write_csv(
        output / "convergence.csv",
        ["step", "steps_over_m", *TRIAD_LABELS],
        convergence_rows,
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    for label in CONNECTED_TRIADS:
        values = [
            row[label] / real[label] if real[label] else math.nan
            for row in convergence_rows
        ]
        if not real[label]:
            print(
                f"WARNING: real {label} count is zero; convergence ratio is undefined"
            )
        ax.plot([row["steps_over_m"] for row in convergence_rows], values, label=label)
    ax.set_xlabel("Steps / m")
    ax.set_ylabel("Count / real count")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output / "convergence.png")
    plt.close(fig)


def random_graphs_stage(
    args: argparse.Namespace,
    edges: EdgeList,
    n: int,
    output: Path,
    real: dict[str, int],
    original_degrees: DegreeSequence,
    n_steps: int,
) -> tuple[list[Row], list[Row]]:
    jobs = [
        (args.seed + i, edges, n, n_steps, original_degrees)
        for i in range(1, args.P + 1)
    ]
    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            results = pool.map(random_graph_worker, jobs)
    else:
        results = list(map(random_graph_worker, jobs))
    random_rows = [result[0] for result in results]
    stats_rows = [result[1] for result in results]

    write_csv(output / "real_triads.csv", list(TRIAD_LABELS), [real])
    write_csv(output / "random_triads.csv", ["seed", *TRIAD_LABELS], random_rows)
    write_csv(
        output / "stats.csv",
        ["seed", *OUTCOMES, "acceptance_rate", "elapsed_seconds", "mutual_pairs"],
        stats_rows,
    )
    return random_rows, stats_rows


def summary_stage(
    args: argparse.Namespace,
    edges: EdgeList,
    n: int,
    output: Path,
    real: dict[str, int],
    random_rows: list[Row],
    stats_rows: list[Row],
) -> None:
    m = len(edges)
    title = f"Model A z-scores (P={args.P})"
    if args.P < PRELIMINARY_SAMPLE_COUNT:
        title += " (preliminary)"
    print(f"\n{title}")
    print(f"{'label':<6} {'real N':>12} {'mean':>14} {'std':>14} {'z':>10}")
    for label in CONNECTED_TRIADS:
        values = np.array([row[label] for row in random_rows], dtype=float)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        z = (real[label] - mean) / std if std else math.nan
        marker = " *" if abs(z) > SIGNIFICANCE_THRESHOLD else ""
        print(
            f"{label:<6} {real[label]:>12d} {mean:>14.2f} {std:>14.2f} {z:>10.2f}{marker}"
        )
    mean_mutual = float(np.mean([row["mutual_pairs"] for row in stats_rows]))
    mean_seconds = float(np.mean([row["elapsed_seconds"] for row in stats_rows]))
    mean_acceptance = float(np.mean([row["acceptance_rate"] for row in stats_rows]))
    real_mutual = mutual_pairs(edges)
    summary = {
        "n": n,
        "m": m,
        "P": args.P,
        "real_mutual_pairs": real_mutual,
        "mean_random_mutual_pairs": mean_mutual,
        "mean_seconds_per_random_graph": mean_seconds,
        "estimated_seconds_for_P_100": PRELIMINARY_SAMPLE_COUNT * mean_seconds,
        "mean_acceptance_rate": mean_acceptance,
    }
    write_csv(output / "summary.csv", list(summary), [summary])
    print(f"Mutual pairs: real={real_mutual}, mean random={mean_mutual:.2f}")
    print(f"Mean seconds per random graph: {mean_seconds:.3f}")
    print(
        f"Estimated time for P=100: "
        f"{PRELIMINARY_SAMPLE_COUNT * mean_seconds:.1f} seconds sequentially"
    )
    print(f"Mean acceptance rate: {mean_acceptance:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/CollegeMsg.txt.gz")
    parser.add_argument("--P", type=positive_int, default=20)
    parser.add_argument("--swaps-factor", type=positive_int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--track-every-factor", type=positive_int, default=1)
    parser.add_argument("--out", default="results/model_a/collegemsg")
    args = parser.parse_args()

    edges, n, output, real, original_degrees, n_steps = load_stage(args, parser)
    convergence_stage(args, edges, n, output, real, n_steps)
    random_rows, stats_rows = random_graphs_stage(
        args, edges, n, output, real, original_degrees, n_steps
    )
    summary_stage(args, edges, n, output, real, random_rows, stats_rows)


if __name__ == "__main__":
    main()
