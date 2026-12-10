"""Build the midterm report assets from the experiment outputs."""
import argparse
import csv
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

try:
    from .triads import CONNECTED, TRIAD_NAMES
except ImportError:
    from triads import CONNECTED, TRIAD_NAMES

PROJECT_DIR = Path(__file__).resolve().parents[1]
RELATIONS = {
    "CollegeMsg": "communication",
    "email-Eu-core": "communication",
    "wiki-Vote": "voting",
    "soc-Epinions1": "trust",
    "ego-Twitter": "following",
}
MODELS = ("A", "B")
MODEL_COLORS = {"A": "tab:blue", "B": "tab:orange"}
CLASS_NAMES = {"motif": "motif", "anti-motif": "anti", "anti": "anti"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def normalized_class(row):
    value = row.get("cls") or row.get("class", "neutral")
    return CLASS_NAMES.get(value, "neutral")


def read_processed_stats(path):
    with np.load(path) as data:
        required = {
            "n", "arcs", "M", "O", "raw_lines",
            "self_loops_removed", "duplicates_merged",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{path} lacks preprocessing fields: {', '.join(sorted(missing))}")
        n = int(data["n"])
        arcs = data["arcs"]
        mutual = data["M"]
        one_way = data["O"]
        out_degree = np.bincount(arcs[:, 0], minlength=n)
        in_degree = np.bincount(arcs[:, 1], minlength=n)
        m = len(arcs)
        return {
            "n": n,
            "raw_lines": int(data["raw_lines"]),
            "m": m,
            "mutual_pairs": len(mutual),
            "one_way": len(one_way),
            "reciprocity": 2 * len(mutual) / m if m else 0.0,
            "max_in": int(in_degree.max(initial=0)),
            "max_out": int(out_degree.max(initial=0)),
        }


def collect_network_stats(root, nets):
    rows = []
    for net in nets:
        stats = read_processed_stats(root / "data" / "processed" / f"{net}.npz")
        rows.append({"net": net, "relation": RELATIONS.get(net, "unknown"), **stats})
    return rows


def collect_zscores(root, nets):
    rows = []
    by_net_model = {}
    for net in nets:
        for model in MODELS:
            path = root / "results" / net / model / "zscores.csv"
            if not path.exists():
                if net == "CollegeMsg":
                    raise FileNotFoundError(f"z-score output is missing: {path}")
                continue
            source_rows = read_csv(path)
            indexed = {row["triad"]: row for row in source_rows}
            if set(indexed) != set(TRIAD_NAMES):
                raise ValueError(f"{path} must contain all 16 triads")
            for triad in TRIAD_NAMES:
                row = indexed[triad]
                result = {
                    "net": net,
                    "model": model,
                    "triad": triad,
                    "real": row["real"],
                    "mean": row["mean"],
                    "std": row["std"],
                    "z": row["z"],
                    "sp": row.get("sp") or row.get("SP", ""),
                    "cls": normalized_class(row),
                }
                rows.append(result)
                by_net_model[(net, model, triad)] = result
    return rows, by_net_model


def collect_stability(root, nets):
    rows = []
    source_by_model = {}
    for net in nets:
        for model in MODELS:
            path = root / "results" / net / model / "zscore_stability.csv"
            if not path.exists():
                if net == "CollegeMsg":
                    raise FileNotFoundError(f"z-score stability output is missing: {path}")
                continue
            source_rows = read_csv(path)
            for source in source_rows:
                triad = source["triad"]
                result = {
                    "net": net,
                    "model": model,
                    "k": float(source.get("k") or source["factor"]),
                    "triad": triad,
                    "real": float(source["real"]),
                    "mean": float(source.get("mean") or source["mean_random"]),
                    "std": float(source.get("std") or source["std_random"]),
                    "z": float(source["z"]),
                    "cls": normalized_class(source),
                }
                rows.append(result)
                source_by_model.setdefault((net, model), []).append(result)
    return rows, source_by_model


def summarize_stability(rows, nets):
    summaries = []
    for net in nets:
        for model in MODELS:
            group = [row for row in rows
                     if row["net"] == net and row["model"] == model]
            ks = sorted({row["k"] for row in group})
            if not ks:
                continue
            kmax = ks[-1]
            latest = {row["triad"]: row for row in group if row["k"] == kmax}
            for k in ks:
                current = {row["triad"]: row for row in group if row["k"] == k}
                common = [triad for triad in CONNECTED
                          if triad in current and triad in latest]
                differences = [
                    abs(current[t]["z"] - latest[t]["z"])
                    for t in common
                    if np.isfinite(current[t]["z"]) and np.isfinite(latest[t]["z"])
                ]
                summaries.append({
                    "model": model,
                    "k": k,
                    "n_class_changes_vs_kmax": sum(
                        current[t]["cls"] != latest[t]["cls"] for t in common
                    ),
                    "max_abs_dz": max(differences, default=0.0),
                })
    return summaries


def load_counting_runs(root, nets):
    runs = []
    for net in nets:
        folder = root / "results" / net / "counting"
        if not folder.exists():
            if net == "CollegeMsg":
                raise FileNotFoundError(f"counting outputs are missing: {folder}")
            continue
        for path in sorted(folder.glob("*.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            if path.stem in {"esu", "randesu"} or result.get("seed") is None:
                continue
            counts = result.get("counts_list")
            if counts is None:
                old_counts = result["counts"]
                counts = [old_counts.get(triad) for triad in TRIAD_NAMES]
            if len(counts) != len(TRIAD_NAMES):
                raise ValueError(f"{path} must contain 16 ordered triad counts")
            runs.append({
                "net": net,
                "method": result["method"],
                "cut_prob": ",".join(f"{float(x):g}" for x in result["cut_prob"]),
                "seed": result["seed"],
                "seconds": float(result["seconds"]),
                "counts": {
                    triad: (float(value) if value is not None else float("nan"))
                    for triad, value in zip(TRIAD_NAMES, counts)
                },
            })
    return runs


def counting_csv_rows(runs):
    baselines = {}
    for run in runs:
        if run["method"] == "esu":
            baselines.setdefault(run["net"], run["counts"])
    result = []
    for run in runs:
        baseline = baselines.get(run["net"], {})
        errors = {
            f"rel_err_{triad}": (
                abs(run["counts"][triad] - baseline[triad]) / abs(baseline[triad])
                if baseline.get(triad) else 0.0
            )
            for triad in CONNECTED
        }
        mean_esu = np.mean([
            item["seconds"] for item in runs
            if item["net"] == run["net"] and item["method"] == "esu"
        ])
        result.append({
            "net": run["net"],
            "method": run["method"],
            "cut_prob": run["cut_prob"],
            "seed": run["seed"],
            "seconds": run["seconds"],
            "speedup_vs_esu": mean_esu / run["seconds"] if run["seconds"] else 0.0,
            **errors,
        })
    return result


def convergence_curve(path):
    rows = read_csv(path)
    chains = [row for row in rows if int(row["chain"]) >= 0]
    checkpoints = sorted({float(row.get("checkpoint") or row["factor"]) for row in chains})
    if not checkpoints:
        raise ValueError(f"{path} has no chain checkpoints")
    final_rows = [
        row for row in chains
        if float(row.get("checkpoint") or row["factor"]) in checkpoints[-2:]
    ]
    random_level = {
        triad: (
            np.mean([float(row[triad]) for row in final_rows]),
            np.std([float(row[triad]) for row in final_rows]),
        )
        for triad in CONNECTED
    }
    y = []
    for checkpoint in checkpoints:
        at_checkpoint = [
            row for row in chains
            if float(row.get("checkpoint") or row["factor"]) == checkpoint
        ]
        distances = []
        for triad in CONNECTED:
            mean = np.mean([float(row[triad]) for row in at_checkpoint])
            reference_mean, reference_std = random_level[triad]
            if reference_std == 0:
                distance = 0.0 if mean == reference_mean else float("inf")
            else:
                distance = abs(mean - reference_mean) / reference_std
            distances.append(distance)
        y.append(max(distances))
    return np.asarray(checkpoints), np.asarray(y)


def recommended_k(curves):
    checkpoints = sorted(set.intersection(*[
        set(points.tolist()) for points, _ in curves.values()
    ]))
    if not checkpoints:
        return 1000
    values = {
        model: dict(zip(points.tolist(), y.tolist()))
        for model, (points, y) in curves.items()
    }
    for index, checkpoint in enumerate(checkpoints):
        if all(
            all(values[model][point] < 3 for point in checkpoints[index:])
            for model in MODELS
        ):
            return next((candidate for candidate in (10, 100, 1000)
                         if candidate >= checkpoint), 1000)
    return 1000


def make_figures(root, curves, zscores, chosen_k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = root / "results" / "summary" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8}):
        fig, ax = plt.subplots(figsize=(3.4, 2.0))
        for model in MODELS:
            x, y = curves[model]
            ax.plot(x, y, marker="o", markersize=2.5, color=MODEL_COLORS[model],
                    label=f"Model {model}")
        ax.axhline(3, color="black", linestyle="--", linewidth=0.8)
        ax.axvline(chosen_k, color="gray", linestyle=":", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("Steps / |E|")
        ax.set_ylabel("Maximum normalized distance")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figure_dir / "fig_mid_convergence.pdf", format="pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.0, 2.0))
        x = np.arange(len(CONNECTED))
        width = 0.38
        for offset, model in enumerate(MODELS):
            values = [
                float(zscores[("CollegeMsg", model, triad)]["z"])
                for triad in CONNECTED
            ]
            ax.bar(x + (offset - 0.5) * width, values, width,
                   color=MODEL_COLORS[model], label=f"Model {model}")
        ax.axhline(2, color="black", linestyle="--", linewidth=0.8)
        ax.axhline(-2, color="black", linestyle="--", linewidth=0.8)
        ax.set_yscale("symlog", linthresh=2)
        ax.set_xticks(x, CONNECTED, rotation=45, ha="right")
        ax.set_ylabel("z-score")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figure_dir / "fig_mid_zscores.pdf", format="pdf")
        plt.close(fig)


def write_tables(root, network_stats, counting, zscores):
    table_dir = root / "results" / "summary" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    network_lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Network & Relation & Nodes & Raw edges & Edges & Mutual pairs & Reciprocity \\",
        r"\midrule",
    ]
    for row in network_stats:
        network_lines.append(
            f"{row['net']} & {row['relation']} & {row['n']} & {row['raw_lines']} & "
            f"{row['m']} & {row['mutual_pairs']} & {row['reciprocity']:.3f} \\\\"
        )
    network_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (table_dir / "tab_mid_networks.tex").write_text(
        "\n".join(network_lines) + "\n", encoding="utf-8"
    )

    grouped = {}
    for run in counting:
        label = (run["method"], run["cut_prob"])
        grouped.setdefault(label, []).append(run)
    counting_rows = counting_csv_rows(counting)
    counting_lines = [
        r"\begin{tabular}{llrrrrl}",
        r"\toprule",
        (r"Method & Cut probability & Seconds (mean $\pm$ std) & Speedup & "
         r"Mean rel. error & Max rel. error & Different classes \\"),
        r"\midrule",
    ]
    for (method, cut_prob), items in sorted(grouped.items()):
        seconds = np.asarray([item["seconds"] for item in items])
        speedup = np.mean([
            row["speedup_vs_esu"] for row in counting_rows
            if row["method"] == method and row["cut_prob"] == cut_prob
        ])
        error_cols = [f"rel_err_{triad}" for triad in CONNECTED]
        errors = [
            float(row[col]) for row in counting_rows
            if row["method"] == method and row["cut_prob"] == cut_prob
            for col in error_cols
        ]
        diff_triads = []
        if method != "esu":
            baseline = next((item for item in counting if item["method"] == "esu"), None)
            if baseline:
                for triad in CONNECTED:
                    rand_present = any(item["counts"][triad] > 0 for item in items)
                    esu_present = baseline["counts"][triad] > 0
                    if rand_present != esu_present:
                        diff_triads.append(triad)
        counting_lines.append(
            f"{method} & {cut_prob or '-'} & "
            f"{seconds.mean():.3f} $\\pm$ {seconds.std(ddof=1) if len(seconds) > 1 else 0:.3f} & "
            f"{speedup:.2f} & {np.mean(errors) if errors else 0:.3f} & "
            f"{max(errors, default=0):.3f} & {', '.join(diff_triads) or '-'} \\\\"
        )
    counting_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (table_dir / "tab_mid_counting.tex").write_text(
        "\n".join(counting_lines) + "\n", encoding="utf-8"
    )

    z_lines = [
        r"\begin{tabular}{lrrll}",
        r"\toprule",
        r"Triad & $z_A$ & $z_B$ & Class A & Class B \\",
        r"\midrule",
    ]
    for triad in CONNECTED:
        a = zscores[("CollegeMsg", "A", triad)]
        b = zscores[("CollegeMsg", "B", triad)]
        z_lines.append(
            f"{triad} & {float(a['z']):.2f} & {float(b['z']):.2f} & "
            f"{a['cls']} & {b['cls']} \\\\"
        )
    z_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (table_dir / "tab_mid_zscores.tex").write_text(
        "\n".join(z_lines) + "\n", encoding="utf-8"
    )


def versions():
    result = {
        "python": platform.python_version(),
        "numba": None,
        "igraph": None,
    }
    for package, key in (("numba", "numba"), ("igraph", "igraph")):
        try:
            result[key] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return result


def git_commit(root):
    try:
        return subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_report(root, nets, k=None):
    summary_dir = root / "results" / "summary"
    network_stats = collect_network_stats(root, nets)
    zscore_rows, zscores = collect_zscores(root, nets)
    stability_rows, _ = collect_stability(root, nets)
    stability_summary = summarize_stability(stability_rows, nets)
    runs = load_counting_runs(root, nets)
    counting_rows = counting_csv_rows(runs)
    curves = {
        model: convergence_curve(root / "results" / "CollegeMsg" / model / "convergence.csv")
        for model in MODELS
    }
    recommended = recommended_k(curves)
    chosen_k = recommended if k is None else k

    write_csv(
        summary_dir / "network_stats.csv",
        ["net", "relation", "n", "raw_lines", "m", "mutual_pairs",
         "one_way", "reciprocity", "max_in", "max_out"],
        network_stats,
    )
    write_csv(
        summary_dir / "zscores_all.csv",
        ["net", "model", "triad", "real", "mean", "std", "z", "sp", "cls"],
        zscore_rows,
    )
    write_csv(
        summary_dir / "zstability_summary.csv",
        ["model", "k", "n_class_changes_vs_kmax", "max_abs_dz"],
        stability_summary,
    )
    write_csv(
        summary_dir / "counting_all.csv",
        ["net", "method", "cut_prob", "seed", "seconds", "speedup_vs_esu"]
        + [f"rel_err_{triad}" for triad in CONNECTED],
        counting_rows,
    )
    make_figures(root, curves, zscores, chosen_k)
    write_tables(root, network_stats, runs, zscores)

    settings = {}
    for net in nets:
        settings[net] = {}
        for model in MODELS:
            path = root / "results" / net / model / "run_summary.json"
            settings[net][model] = (
                json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            )
    info = {
        "git_commit": git_commit(root),
        "date": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 (Python 3.10 support)
        "platform": platform.platform(),
        "versions": versions(),
        "parameters": {
            "mode": "midterm",
            "nets": nets,
            "models": list(MODELS),
            "requested_k": k,
            "chosen_k": chosen_k,
            "recommended_k_from_convergence": recommended,
            "z_threshold": 2,
            "run_settings": settings,
        },
    }
    (summary_dir / "run_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    return chosen_k, recommended, zscores, counting_rows


def print_summary(nets, chosen_k, recommended, zscores, counting_rows, requested_k):
    classes = {
        model: [
            zscores[("CollegeMsg", model, triad)]["cls"]
            for triad in CONNECTED
        ]
        for model in MODELS
    }
    a_significant = {
        triad for triad in CONNECTED
        if abs(float(zscores[("CollegeMsg", "A", triad)]["z"])) > 2
    }
    b_significant = {
        triad for triad in CONNECTED
        if abs(float(zscores[("CollegeMsg", "B", triad)]["z"])) > 2
    }
    speedups = {}
    for method in ("randesu",):
        for cut_prob in sorted({row["cut_prob"] for row in counting_rows
                                if row["method"] == method}):
            vals = [row["speedup_vs_esu"] for row in counting_rows
                    if row["method"] == method and row["cut_prob"] == cut_prob]
            speedups[cut_prob] = np.mean(vals) if vals else 0.0
    lines = [
        "Midterm report summary",
        f"Networks: {', '.join(nets)}",
        (f"Chosen k: {chosen_k}; convergence recommends {recommended} "
         f"(requested k: {requested_k if requested_k is not None else 'automatic'})."),
        f"Model A: {classes['A'].count('motif')} motifs.",
        f"Model A: {classes['A'].count('anti')} anti-motifs.",
        f"Model B: {classes['B'].count('motif')} motifs.",
        f"Model B: {classes['B'].count('anti')} anti-motifs.",
        f"Triads significant only with A: {', '.join(sorted(a_significant - b_significant)) or 'none'}.",
        "RAND-ESU mean speedup by cut_prob: " + (
            "; ".join(f"{key}: {value:.2f}x" for key, value in speedups.items()) or "unavailable"
        ) + ".",
        "Assets written to results/summary/ (CSVs, run_info.json, figures/, tables/).",
    ]
    for line in lines:
        print(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate midterm report assets.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--midterm", action="store_true")
    modes.add_argument("--final", action="store_true")
    parser.add_argument("--nets", default="CollegeMsg,email-Eu-core,wiki-Vote")
    parser.add_argument("--k", type=int)
    parser.add_argument("--project-root", type=Path, default=PROJECT_DIR,
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.final:
        print("TODO: final-report mode has not been implemented.")
        return

    nets = [name.strip() for name in args.nets.split(",") if name.strip()]
    missing = set(nets).difference(RELATIONS)
    if missing:
        parser.error(f"unknown network(s): {', '.join(sorted(missing))}")
    result = build_report(args.project_root, nets, args.k)
    chosen_k, recommended, zscores, counting_rows = result
    print_summary(nets, chosen_k, recommended, zscores, counting_rows, args.k)


if __name__ == "__main__":
    main()
