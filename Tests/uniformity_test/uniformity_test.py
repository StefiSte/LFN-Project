"""Check that our random-graph samplers are uniform, on graphs small enough
to list every possible answer by brute force.

For each test graph:
  1. enumerate ALL graphs that the sampler is allowed to return
     (same in/out degrees for model A; same mutual and one-way degrees for B);
  2. run the sampler and record the graph every `thin` steps;
  3. check that every allowed graph appears, and that they all appear about
     equally often (chi-square goodness-of-fit test against the uniform
     distribution).

Two variants are EXPECTED to fail, to show why the rules matter:
  * model A without 3-cycle reorientations: some graphs are never reached;
  * model A that retries invalid moves instead of staying ("not correct"
    algorithm from class): all graphs are reached, but not uniformly.

Usage:  python uniformity_test.py            (full run, ~5-10 minutes)
        python uniformity_test.py --quick    (fewer samples, ~1 minute)
"""
import argparse
import csv
import math
import os
import time
from collections import Counter

from enumerate_graphs import target_set
from samplers import ModelA, ModelB


# ---------------------------------------------------------------- statistics
def chi2_pvalue(x, df):
    """P[X >= x] for a chi-square variable with df degrees of freedom
    (regularized upper incomplete gamma function, no scipy needed)."""
    a, x = df / 2.0, x / 2.0
    if x <= 0:
        return 1.0
    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:                                  # series expansion
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(100000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(log_pref))
    tiny = 1e-300                                  # continued fraction (Lentz)
    b = x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = d if abs(d) > tiny else tiny
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(log_pref) * h


def evaluate(counts, allowed):
    """Compare observed counts with the uniform distribution over `allowed`."""
    K = len(allowed)
    N = sum(counts.values())
    expected = N / K
    outside = sum(c for g, c in counts.items() if g not in allowed)
    obs = [counts.get(g, 0) for g in allowed]
    chi2 = sum((o - expected) ** 2 / expected for o in obs)
    tv = 0.5 * sum(abs(o / N - 1 / K) for o in obs)
    return {
        "allowed graphs": K,
        "samples": N,
        "never reached": sum(1 for o in obs if o == 0),
        "outside allowed set": outside,
        "min/expected": min(obs) / expected,
        "max/expected": max(obs) / expected,
        "TV distance": tv,
        "chi2": chi2,
        "df": K - 1,
        "p-value": chi2_pvalue(chi2, K - 1) if K > 1 else 1.0,
    }


# ---------------------------------------------------------------- sampling
def sample(sampler, n_samples, thin, burn_in):
    sampler.run(burn_in)
    counts = Counter()
    for _ in range(n_samples):
        sampler.run(thin)
        counts[sampler.graph()] += 1
    return counts


# ---------------------------------------------------------------- test graphs
TESTS = [
    # name, n, edges, model, sampler options, expected to pass?
    ("3-cycle, A, swaps only", 3,
     [(0, 1), (1, 2), (2, 0)], "A", dict(use_triangles=False), False),
    ("3-cycle, A, swaps + 3-cycle reorientation", 3,
     [(0, 1), (1, 2), (2, 0)], "A", dict(use_triangles=True), True),
    ("6 nodes, A (correct: rejected = stay)", 6,
     [(0, 1), (1, 0), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5), (5, 1), (2, 4)],
     "A", dict(use_triangles=True), True),
    ("6 nodes, A (not correct: retry until valid)", 6,
     [(0, 1), (1, 0), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5), (5, 1), (2, 4)],
     "A", dict(use_triangles=True, retry_invalid=True), False),
    ("6 nodes, B (mutual pairs kept)", 6,
     [(0, 1), (1, 0), (2, 3), (3, 2), (0, 2), (2, 4), (4, 0), (1, 5), (5, 3), (3, 4)],
     "B", dict(), True),
    ("7 nodes, B (mutual pairs kept)", 7,
     [(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4),
      (0, 2), (2, 4), (4, 6), (6, 0), (1, 3), (5, 6), (6, 1)],
     "B", dict(), True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer samples")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alpha", type=float, default=0.001,
                    help="significance level of the chi-square test (strict, "
                         "because we run several tests)")
    args = ap.parse_args()

    per_graph = 100 if args.quick else 200     # expected samples per allowed graph
    thin_mult = 10 if args.quick else 20       # steps between samples = thin_mult * m
    os.makedirs("results", exist_ok=True)
    summary = []

    for idx, (name, n, edges, model, opts, should_pass) in enumerate(TESTS):
        t0 = time.time()
        allowed = set(target_set(edges, n, model))
        m = len(edges)
        thin, burn_in = thin_mult * m, 1000 * m
        n_samples = per_graph * len(allowed)
        if model == "A":
            sampler = ModelA(edges, n, seed=args.seed + idx, **opts)
        else:
            sampler = ModelB(edges, n, seed=args.seed + idx, **opts)
        counts = sample(sampler, n_samples, thin, burn_in)
        res = evaluate(counts, allowed)
        res["rejected moves"] = sampler.rejected / sampler.proposed
        if model == "B":
            res["rejected by merge rule"] = sampler.rejected_merge / sampler.proposed
        passed = (res["never reached"] == 0 and res["outside allowed set"] == 0
                  and res["p-value"] > args.alpha)
        res["seconds"] = time.time() - t0

        verdict = "uniform" if passed else "NOT uniform"
        note = "as expected" if passed == should_pass else "UNEXPECTED"
        print(f"\n=== {name}  ->  {verdict} ({note})")
        for k, v in res.items():
            print(f"  {k:24s} {v:.4g}" if isinstance(v, float) else f"  {k:24s} {v}")
        summary.append((name, verdict, note, res))

        # counts of every allowed graph, for plots / the report
        fname = os.path.join("results", f"test{idx + 1}_counts.csv")
        with open(fname, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["graph_id", "edges", "count"])
            for gid, g in enumerate(sorted(allowed, key=sorted)):
                w.writerow([gid, " ".join(f"{u}->{v}" for u, v in sorted(g)),
                            counts.get(g, 0)])
        plot(fname, name, idx + 1)

    print("\n=== SUMMARY")
    for name, verdict, note, res in summary:
        print(f"  {name:48s} {verdict:12s} p={res['p-value']:.3g}  "
              f"never reached={res['never reached']}  ({note})")


def plot(csv_path, title, test_id):
    """Bar plot of how often each allowed graph was sampled (optional)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        return
    with open(csv_path) as f:
        counts = [int(r["count"]) for r in csv.DictReader(f)]
    expected = sum(counts) / len(counts)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(range(len(counts)), counts, width=1.0, color="#4C72B0")
    ax.axhline(expected, color="#C44E52", linestyle="--", label="uniform")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("allowed graph (id)")
    ax.set_ylabel("times sampled")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join("results", f"test{test_id}_counts.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
