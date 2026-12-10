"""Experiment E2 (part 2): do the z-scores depend on the number of steps?

For several numbers of steps k (multiples of |E|) we generate P random graphs
of model B (or A, with --model A), each with a fresh chain of k steps, and compute the z-score of every
triad. If the chain has forgotten the starting graph, the z-scores (and the list
of motifs / anti-motifs) stop changing when k grows. This checks directly the
thing we care about: that the conclusions of RQ1 do not depend on k.

Note: each k uses its own random graphs, so the z-scores always fluctuate a
little from one k to the next; a systematic drift as k grows is the warning sign.

Usage from the Project folder (numba strongly recommended):
    python3 -m src.zscore_stability CollegeMsg
    python3 -m src.zscore_stability CollegeMsg --P 100 --factors 10,50,100,300,1000
    python3 -m src.zscore_stability CollegeMsg --model A       # null model A instead of B

Output in results/<name>/<model>/:
    zscore_stability.csv     one row per (k, triad): real count, mean and std over
                             the random graphs, z-score, motif / anti-motif / -
    zscore_stability.png     z-score of each connected triad vs k
    zscore_stability_counts.npz
                             the triad census of every random graph (reusable,
                             e.g. the k = 100 |E| counts for RQ1)
"""
import argparse
import time

import numpy as np

try:
    from .preprocessing import load_processed, PROJECT_DIR
    from .null_model_b import random_graph_B, HAVE_NUMBA
    from .null_model_a import random_graph_A
    from .triads import TRIAD_NAMES, CONNECTED, census_of_split, triad_census, z_scores
except ImportError:
    from preprocessing import load_processed, PROJECT_DIR
    from null_model_b import random_graph_B, HAVE_NUMBA
    from null_model_a import random_graph_A
    from triads import TRIAD_NAMES, CONNECTED, census_of_split, triad_census, z_scores

DEFAULT_FACTORS = [10, 50, 100, 300, 1000]
Z_THRESHOLD = 2.0
RANDOM_GRAPH = {"A": random_graph_A, "B": random_graph_B}


def classify(z):
    if np.isnan(z):
        return "undefined"
    if z > Z_THRESHOLD:
        return "motif"
    if z < -Z_THRESHOLD:
        return "anti-motif"
    return "-"


def run_stability(g, factors, P, seed, backend="igraph", use_numba=True, verbose=True,
                  model="B"):
    """Return (real census, counts) with counts of shape (len(factors), P, 16)."""
    random_graph = RANDOM_GRAPH[model]
    real = triad_census(g.n, g.arcs, backend)
    counts = np.zeros((len(factors), P, 16), dtype=np.int64)
    # independent seeds for every (factor, random graph)
    seeds = np.random.SeedSequence(seed).spawn(len(factors))
    t0 = time.time()
    for i, (f, s) in enumerate(zip(factors, seeds)):
        n_steps = int(round(f * g.m))
        for p, sp in enumerate(s.spawn(P)):
            M, O, _ = random_graph(g, n_steps, sp, use_numba=use_numba)
            counts[i, p] = census_of_split(g.n, M, O, backend)
            if verbose:
                print(f"  k = {f:g} x |E|: graph {p + 1}/{P}  ({time.time() - t0:.0f} s)", end="\r")
        if verbose:
            print()
    return real, counts


def save_csv(real, counts, factors, path, seed=0, P=0, model="B"):
    with open(path, "w") as fh:
        fh.write("factor,triad,real,mean_random,std_random,z,class,k,mean,std,cls,seed,P,model\n")
        for i, f in enumerate(factors):
            z, mean, std = z_scores(real, counts[i])
            for t, name in enumerate(TRIAD_NAMES):
                cls = classify(z[t]) if name in CONNECTED else "not connected"
                report_class = (
                    "motif" if z[t] > Z_THRESHOLD else
                    "anti" if z[t] < -Z_THRESHOLD else "neutral"
                )
                fh.write(f"{f:g},{name},{real[t]},{mean[t]:.3f},{std[t]:.3f},"
                         f"{z[t]:.4f},{cls},{f:g},{mean[t]:.3f},{std[t]:.3f},"
                         f"{report_class},{seed},{P},{model}\n")


def plot(real, counts, factors, name, path, model="B"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    zs = np.array([z_scores(real, counts[i])[0] for i in range(len(factors))])
    fig, axes = plt.subplots(4, 4, figsize=(14, 11), sharex=True)
    axes = axes.ravel()
    for ax, t in zip(axes, CONNECTED):
        j = TRIAD_NAMES.index(t)
        ax.axhspan(-Z_THRESHOLD, Z_THRESHOLD, color="#eeeeee")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.plot(factors, zs[:, j], marker="o", color="#1f4e79")
        ax.set_xscale("log")
        ax.set_title(t, fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes[len(CONNECTED):]:
        ax.axis("off")
    for ax in axes[-4:]:
        ax.set_xlabel("steps / |E|")
    fig.suptitle(f"{name}, null model {model}: z-score of each triad vs number of steps "
                 f"(P = {counts.shape[1]}; grey band: |z| < {Z_THRESHOLD:g})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="E2: stability of the z-scores vs number of steps.")
    ap.add_argument("name", help="processed dataset, e.g. CollegeMsg")
    ap.add_argument("--model", choices=["A", "B"], default="B", help="null model")
    ap.add_argument("--P", type=int, default=100, help="random graphs per number of steps")
    ap.add_argument("--factors", default=",".join(map(str, DEFAULT_FACTORS)),
                    help="comma-separated numbers of steps, as multiples of |E|")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="igraph", choices=["igraph", "networkx"])
    ap.add_argument("--no-numba", action="store_true")
    args = ap.parse_args()

    factors = sorted(float(x) for x in args.factors.split(","))
    g = load_processed(args.name)
    use_numba = HAVE_NUMBA and not args.no_numba
    total = args.P * sum(factors) * g.m
    print(f"{args.name}, model {args.model}: P = {args.P} random graphs for each k in {factors} x |E| "
          f"({total:,.0f} steps in total), {'numba' if use_numba else 'plain Python'}")
    if not use_numba and total > 1e8:
        print("  warning: this will be very slow without numba (pip install numba)")

    real, counts = run_stability(g, factors, args.P, args.seed, args.backend, use_numba,
                                 model=args.model)

    out_dir = PROJECT_DIR / "results" / args.name / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(
        real,
        counts,
        factors,
        out_dir / "zscore_stability.csv",
        seed=args.seed,
        P=args.P,
        model=args.model,
    )
    np.savez_compressed(out_dir / "zscore_stability_counts.npz", real=real, counts=counts,
                        factors=np.array(factors), triad_names=np.array(TRIAD_NAMES),
                        seed=args.seed, P=args.P, model=args.model)
    plot(real, counts, factors, args.name, out_dir / "zscore_stability.png", args.model)

    # table: z-score of each connected triad for each k (+ motif, - anti-motif)
    zs = np.array([z_scores(real, counts[i])[0] for i in range(len(factors))])
    print("\nz-scores (+ motif, - anti-motif):")
    print(f"{'triad':6s}" + "".join(f"{f:>12g}" for f in factors))
    changed = []
    for t in CONNECTED:
        j = TRIAD_NAMES.index(t)
        marks = [{"motif": "+", "anti-motif": "-"}.get(classify(z), " ") for z in zs[:, j]]
        print(f"{t:6s}" + "".join(f"{z:>11.1f}{m}" for z, m in zip(zs[:, j], marks)))
        if len(set(classify(z) for z in zs[:, j])) > 1:
            changed.append(t)
    if changed:
        print(f"\nClassification changes with k for: {', '.join(changed)}")
    else:
        print("\nThe classification (motif / anti-motif / neither) is the same for every k.")
    print(f"saved in {out_dir.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
