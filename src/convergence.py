"""Experiment E2 (part 1): how many steps does the chain of model B (or A) need?

We start several independent chains from the real graph and stop them at
increasing numbers of steps (checkpoints), computing the triad census at each
checkpoint. At the start the counts are those of the real graph; as the chain
"forgets" where it started they drift towards the values typical of a random
graph, and then only fluctuate. The number of steps to use is a value safely
after the point where all the counts have stopped drifting.

"Random level" of each triad: mean +- 3 std of the counts at the last two
checkpoints, over all chains (3 std rather than 2, so that a single random
fluctuation of one chain does not delay the convergence point). A triad has converged at the first checkpoint
after which every chain stays inside this band.

Usage from the Project folder:
    python3 -m src.convergence CollegeMsg
    python3 -m src.convergence CollegeMsg --chains 5 --checkpoints 0.1,1,10,100,1000
    python3 -m src.convergence CollegeMsg --model A          # null model A instead of B

Output in results/<name>/<model>/:
    convergence.csv   one row per (chain, checkpoint): steps, 16 triad counts,
                      and the fraction of moves accepted / rejected so far
    convergence.png   one panel per triad: counts vs steps/|E| (log scale)
"""
import argparse
import time
from pathlib import Path

import numpy as np

try:
    from .preprocessing import load_processed, PROJECT_DIR
    from .null_model_b import ChainB, COUNTER_NAMES, HAVE_NUMBA
    from .null_model_a import ChainA, COUNTER_NAMES as COUNTER_NAMES_A
    from .triads import TRIAD_NAMES, census_of_split, triad_census
except ImportError:
    from preprocessing import load_processed, PROJECT_DIR
    from null_model_b import ChainB, COUNTER_NAMES, HAVE_NUMBA
    from null_model_a import ChainA, COUNTER_NAMES as COUNTER_NAMES_A
    from triads import TRIAD_NAMES, census_of_split, triad_census

MODELS = {"A": (ChainA, COUNTER_NAMES_A), "B": (ChainB, COUNTER_NAMES)}   # chain, counters

DEFAULT_CHECKPOINTS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]


def run_convergence(g, checkpoints, n_chains, seed, backend="igraph", use_numba=True,
                    verbose=True, model="B"):
    """Return a list of rows (dicts): one per chain and checkpoint, plus the real graph."""
    Chain, counter_names = MODELS[model]
    real = triad_census(g.n, g.arcs, backend)
    metadata = {"seed": seed, "P": n_chains, "model": model}
    rows = [{"chain": -1, "factor": 0.0, "steps": 0, "checkpoint": 0.0,
             "steps_over_m": 0.0, **metadata,
             **dict(zip(TRIAD_NAMES, real.tolist()))}]
    seeds = np.random.SeedSequence(seed).spawn(n_chains)
    t0 = time.time()
    for c, s in enumerate(seeds):
        chain = Chain(g, s, use_numba=use_numba)
        for f in checkpoints:
            target = int(round(f * g.m))
            chain.run(target - chain.steps_done)          # continue the same chain
            census = census_of_split(g.n, chain.M, chain.O, backend)
            st = chain.stats()
            row = {"chain": c, "factor": f, "steps": chain.steps_done,
                   "checkpoint": f, "steps_over_m": chain.steps_done / g.m,
                   **metadata,
                   **dict(zip(TRIAD_NAMES, census.tolist()))}
            row.update({k: st[k] / max(st["steps"], 1) for k in counter_names})
            row.update({
                key.lower().replace(" ", "_"): st[key] / max(st["steps"], 1)
                for key in counter_names
            })
            rows.append(row)
            if verbose:
                print(f"  chain {c + 1}/{n_chains}  {f:>7g} x |E|  ({time.time() - t0:.0f} s)",
                      end="\r")
    if verbose:
        print()
    return rows


def convergence_points(rows, checkpoints, n_ref=2):
    """For every triad: the random-level band and the first checkpoint after which
    all chains stay inside it (None if they never do)."""
    ref_factors = checkpoints[-n_ref:]
    result = {}
    chains = sorted({r["chain"] for r in rows if r["chain"] >= 0})
    for t in TRIAD_NAMES:
        ref = np.array([r[t] for r in rows if r["factor"] in ref_factors and r["chain"] >= 0])
        lo, hi = ref.mean() - 3 * ref.std(), ref.mean() + 3 * ref.std()
        point = None
        for i, f in enumerate(checkpoints):
            later = [r[t] for r in rows if r["chain"] in chains and r["factor"] in checkpoints[i:]]
            if all(lo <= x <= hi for x in later):
                point = f
                break
        result[t] = {"band": (lo, hi), "converged_at": point}
    return result


def save_csv(rows, path):
    keys = list(rows[1].keys())                     # chain rows have all the columns
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")


def plot(rows, conv, checkpoints, name, path, model="B"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real = rows[0]
    chains = sorted({r["chain"] for r in rows if r["chain"] >= 0})
    fig, axes = plt.subplots(4, 4, figsize=(14, 11), sharex=True)
    for ax, t in zip(axes.ravel(), TRIAD_NAMES):
        lo, hi = conv[t]["band"]
        ax.axhspan(lo, hi, color="#cfe3f5", label="random level (mean ± 3 std)")
        ax.axhline(real[t], color="#C44E52", linestyle="--", linewidth=1, label="real graph")
        for c in chains:
            xs = [r["factor"] for r in rows if r["chain"] == c]
            ys = [r[t] for r in rows if r["chain"] == c]
            ax.plot(xs, ys, marker="o", markersize=2.5, linewidth=1, color="#1f4e79", alpha=0.7)
        if conv[t]["converged_at"] is not None:
            ax.axvline(conv[t]["converged_at"], color="gray", linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_title(t + ("" if t in TRIAD_NAMES[3:] else "  (not connected)"), fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("steps / |E|")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"{name}, null model {model}: triad counts along {len(chains)} chains "
                 "(dotted line: convergence point)", y=0.995, fontsize=11)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="E2: convergence of the chain of model B (or A).")
    ap.add_argument("name", help="processed dataset, e.g. CollegeMsg")
    ap.add_argument("--model", choices=["A", "B"], default="B", help="null model")
    ap.add_argument("--chains", type=int, default=5)
    ap.add_argument("--checkpoints", default=",".join(map(str, DEFAULT_CHECKPOINTS)),
                    help="comma-separated multiples of |E|")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="igraph", choices=["igraph", "networkx"])
    ap.add_argument("--no-numba", action="store_true")
    args = ap.parse_args()

    checkpoints = sorted(float(x) for x in args.checkpoints.split(","))
    g = load_processed(args.name)
    use_numba = HAVE_NUMBA and not args.no_numba
    print(f"{args.name}, model {args.model}: {args.chains} chains, checkpoints up to {checkpoints[-1]:g} x |E| "
          f"({int(checkpoints[-1] * g.m):,} steps), {'numba' if use_numba else 'plain Python'}")

    rows = run_convergence(g, checkpoints, args.chains, args.seed, args.backend, use_numba,
                           model=args.model)
    conv = convergence_points(rows, checkpoints)

    out_dir = PROJECT_DIR / "results" / args.name / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(rows, out_dir / "convergence.csv")
    plot(rows, conv, checkpoints, args.name, out_dir / "convergence.png", args.model)

    print(f"\n{'triad':6s} {'real':>12s} {'random level':>26s}  converged at")
    for t in TRIAD_NAMES:
        lo, hi = conv[t]["band"]
        at = conv[t]["converged_at"]
        print(f"{t:6s} {rows[0][t]:>12,} {lo:>12,.0f} - {hi:<12,.0f}  "
              f"{'never' if at is None else f'{at:g} x |E|'}")
    points = [conv[t]["converged_at"] for t in TRIAD_NAMES]
    if None in points:
        print("\nSome triads never entered the random level: use more steps.")
    else:
        print(f"\nAll triads converged by {max(points):g} x |E|.")
    last = rows[-1]
    print("Fraction of moves over the whole chain: "
          + ", ".join(f"{k} {last[k]:.3f}" for k in MODELS[args.model][1]))
    print(f"saved in {out_dir.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
