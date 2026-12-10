"""Pipeline (RQ1 / RQ2): real triad census vs null models A and B, in one command.

For the dataset and for each model:
  1. preprocess data/<name>.gz if data/processed/<name>.npz is missing
     (src/preprocessing.py);
  2. generate P random graphs with `python3 -m src.null_model_a` / `src.null_model_b`,
     or reuse the ones already in data/random/<name>/<model>/ when they were made
     with the same factor and seed and there are at least P of them (graph i
     always gets the same seed, so the first P of a larger run are the same graphs);
  3. triad census of the real graph and of every random graph (src/triads.py);
  4. z-scores and significance profile (src/triads.py); motif if z > 2,
     anti-motif if z < -2 (same rule as src/zscore_stability.py);
  5. write results/<name>/<model>/zscores.csv and print one table with the
     models side by side.
Orchestration only: every algorithm lives in the modules above.

Usage from the Project folder:
    python3 -m src.pipeline CollegeMsg --models A,B --P 100 --factor 100 --seed 0

Output in results/<name>/<model>/:
    zscores.csv        one row per triad: triad, real, mean, std, z, SP, class
                       (SP = significance profile, connected triads only;
                        class = motif / anti-motif / - / not connected)
    census.npz         real census and the census of every random graph (P x 16)
    pipeline.json      settings, acceptance rate, mutual pairs real vs random
"""
import argparse
import csv
import json
import subprocess
import sys
import time

import numpy as np

try:
    from .preprocessing import (DATA_DIR, PROCESSED_DIR, PROJECT_DIR, build_graph,
                                load_processed, save_processed)
    from .triads import (CONNECTED, TRIAD_NAMES, census_of_split, significance_profile,
                         triad_census, z_scores)
    from .zscore_stability import classify
except ImportError:
    from preprocessing import (DATA_DIR, PROCESSED_DIR, PROJECT_DIR, build_graph,
                               load_processed, save_processed)
    from triads import (CONNECTED, TRIAD_NAMES, census_of_split, significance_profile,
                        triad_census, z_scores)
    from zscore_stability import classify

MODELS = ("A", "B")
MARK = {"motif": "+", "anti-motif": "-"}


# --------------------------------------------------------------------------
# 1. data
# --------------------------------------------------------------------------
def ensure_processed(name):
    """Load data/processed/<name>.npz, preprocessing data/<name>.gz first if needed."""
    if not (PROCESSED_DIR / f"{name}.npz").exists():
        raw = DATA_DIR / f"{name}.gz"
        print(f"{name}: no processed file, preprocessing {raw.relative_to(PROJECT_DIR)}")
        save_processed(build_graph(name, raw))
    return load_processed(name)


# --------------------------------------------------------------------------
# 2. random graphs
# --------------------------------------------------------------------------
def ensure_random_graphs(name, model, P, factor, seed, no_numba=False):
    """Paths of P random graphs of `model` and the generator's summary.json,
    reusing existing graphs when the settings match, otherwise running the
    model's own command line (null_model_a.py / null_model_b.py)."""
    out_dir = DATA_DIR / "random" / name / model
    files = [out_dir / f"rg_{i:03d}.npz" for i in range(P)]
    summary_path = out_dir / "summary.json"

    def reusable():
        if not summary_path.exists():
            return None
        with open(summary_path) as f:
            s = json.load(f)
        ok = (s.get("model") == model and float(s.get("factor", -1)) == float(factor)
              and s.get("base_seed") == seed and s.get("P", 0) >= P
              and all(p.exists() for p in files))
        return s if ok else None

    summary = reusable()
    if summary is not None:
        print(f"  model {model}: reusing {P} random graphs in "
              f"{out_dir.relative_to(PROJECT_DIR)} (factor {factor:g}, seed {seed})")
        return files, summary
    cmd = [sys.executable, "-m", f"src.null_model_{model.lower()}", name,
           "--P", str(P), "--factor", str(factor), "--seed", str(seed)]
    if no_numba:
        cmd.append("--no-numba")
    print(f"  model {model}: generating {P} random graphs: {' '.join(cmd[1:])}")
    subprocess.run(cmd, check=True, cwd=PROJECT_DIR)
    summary = reusable()
    assert summary is not None, f"the generator of model {model} did not write {P} graphs"
    return files, summary


# --------------------------------------------------------------------------
# 3-4. census and statistics
# --------------------------------------------------------------------------
def random_census(n, files):
    """Census of every random graph (array P x 16) and the number of mutual pairs of each."""
    counts = np.zeros((len(files), 16), dtype=np.int64)
    mutual = np.zeros(len(files), dtype=np.int64)
    for i, path in enumerate(files):
        d = np.load(path)
        counts[i] = census_of_split(n, d["M"], d["O"])
        mutual[i] = len(d["M"])
    return counts, mutual


def statistics(real, counts):
    """z, mean, std (16 values) and the significance profile (NaN for not connected)."""
    z, mean, std = z_scores(real, counts)
    sp = np.full(16, np.nan)
    sp[[TRIAD_NAMES.index(t) for t in CONNECTED]] = significance_profile(z)
    cls = [classify(z[i]) if t in CONNECTED else "not connected"
           for i, t in enumerate(TRIAD_NAMES)]
    return {"z": z, "mean": mean, "std": std, "sp": sp, "class": cls}


def acceptance_rate(summary):
    """Fraction of accepted moves, from a generator's summary.json (A or B)."""
    return sum(v for k, v in summary["fraction_of_steps"].items() if k.startswith("accepted"))


# --------------------------------------------------------------------------
# 5. output
# --------------------------------------------------------------------------
def save_results(out_dir, real, counts, st, info):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "zscores.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "triad", "real", "mean", "std", "z", "SP", "class",
            "sp", "cls", "seed", "P", "factor", "model",
        ])
        for i, t in enumerate(TRIAD_NAMES):
            cls = (
                "motif" if st["z"][i] > 2 else
                "anti" if st["z"][i] < -2 else "neutral"
            )
            writer.writerow([
                t, int(real[i]), f"{st['mean'][i]:.3f}", f"{st['std'][i]:.3f}",
                f"{st['z'][i]:.4f}", f"{st['sp'][i]:.4f}", st["class"][i],
                f"{st['sp'][i]:.4f}", cls, info["base_seed"], info["P"],
                info["factor"], info["model"],
            ])
    np.savez_compressed(out_dir / "census.npz", real=real, counts=counts,
                        triad_names=np.array(TRIAD_NAMES), seed=info["base_seed"],
                        P=info["P"], factor=info["factor"], model=info["model"])
    with open(out_dir / "pipeline.json", "w") as fh:
        json.dump(info, fh, indent=2)
    run_summary = {
        "P": info["P"],
        "factor": info["factor"],
        "seed": info["base_seed"],
        "model": info["model"],
        "accepted_fraction": info["acceptance_rate"],
        "rejected_fraction_per_reason": info["rejected_fraction_per_reason"],
        "seconds_per_random_graph": info["seconds_per_random_graph"],
    }
    with open(out_dir / "run_summary.json", "w") as fh:
        json.dump(run_summary, fh, indent=2)


def print_table(name, real, stats_by_model, info_by_model):
    models = list(stats_by_model)
    head = f"{'triad':6s}{'real':>14s}"
    for m in models:
        head += f" |{'mean ' + m:>16s}{'z ' + m:>9s}{'SP ' + m:>8s}  "
    print(f"\n{name}: real census vs null models (+ motif, - anti-motif, |z| > 2)")
    print(head)
    print("-" * len(head))
    for i, t in enumerate(TRIAD_NAMES):
        line = f"{t:6s}{real[i]:>14,}"
        for m in models:
            st = stats_by_model[m]
            if t in CONNECTED:
                line += (f" |{st['mean'][i]:>16,.1f}{st['z'][i]:>9.1f}{st['sp'][i]:>8.3f}"
                         f" {MARK.get(st['class'][i], ' ')}")
            else:
                line += f" |{st['mean'][i]:>16,.1f}{'':>9s}{'':>8s}  "
        print(line)
    print()
    for m in models:
        info = info_by_model[m]
        print(f"model {m}: P = {info['P']}, {info['steps_per_graph']:,} steps per graph, "
              f"acceptance rate {info['acceptance_rate']:.3f}, mutual pairs real "
              f"{info['mutual_pairs_real']:,} / random mean {info['mutual_pairs_random_mean']:,.1f}")


def main():
    ap = argparse.ArgumentParser(description="Real triad census vs null models A and B.")
    ap.add_argument("name", help="dataset, e.g. CollegeMsg (data/<name>.gz)")
    ap.add_argument("--models", default="A,B", help="comma-separated: A, B or A,B")
    ap.add_argument("--P", type=int, default=100, help="random graphs per model")
    ap.add_argument("--factor", type=float, default=100,
                    help="steps per random graph = factor * number of arcs")
    ap.add_argument("--seed", type=int, default=0, help="base seed")
    ap.add_argument("--no-numba", action="store_true", help="force plain Python")
    args = ap.parse_args()

    models = [m.strip().upper() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            ap.error(f"unknown model {m!r}: use A and/or B")

    t0 = time.time()
    g = ensure_processed(args.name)
    print(f"{args.name}: n = {g.n:,}, m = {g.m:,}, mutual pairs = {len(g.M):,}; "
          f"models {', '.join(models)}, P = {args.P}, factor = {args.factor:g}, seed = {args.seed}")
    real = triad_census(g.n, g.arcs)

    stats_by_model, info_by_model = {}, {}
    for m in models:
        files, gen_summary = ensure_random_graphs(args.name, m, args.P, args.factor,
                                                  args.seed, args.no_numba)
        counts, mutual = random_census(g.n, files)
        st = statistics(real, counts)
        info = {
            "dataset": args.name, "model": m, "P": args.P, "factor": args.factor,
            "base_seed": args.seed, "steps_per_graph": gen_summary["steps_per_graph"],
            "random_graphs": str((DATA_DIR / "random" / args.name / m).relative_to(PROJECT_DIR)),
            "acceptance_rate": acceptance_rate(gen_summary),
            "mutual_pairs_real": int(len(g.M)),
            "mutual_pairs_random_mean": float(mutual.mean()),
            "mutual_pairs_random_min_max": [int(mutual.min()), int(mutual.max())],
            "rejected_fraction_per_reason": gen_summary.get(
                "rejected_fraction_per_reason",
                {
                    key: value for key, value in gen_summary.get("fraction_of_steps", {}).items()
                    if key.startswith("rejected")
                },
            ),
            "seconds_per_random_graph": gen_summary.get(
                "seconds_per_random_graph",
                gen_summary.get("seconds", 0.0) / max(args.P, 1),
            ),
        }
        out_dir = PROJECT_DIR / "results" / args.name / m
        save_results(out_dir, real, counts, st, info)
        print(f"  model {m}: saved {(out_dir / 'zscores.csv').relative_to(PROJECT_DIR)}")
        stats_by_model[m], info_by_model[m] = st, info

    print_table(args.name, real, stats_by_model, info_by_model)
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
