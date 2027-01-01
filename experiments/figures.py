"""The figures and the numbers of the tables of the final report.

    python3 -m experiments.figures

Reads the files in results/ and writes, in Reports/FinalReport/generated/:
    convergence.pdf   distance of the chains from a random graph vs steps (Section 5.1)
    profiles.pdf      significance profiles and their correlations, model B (RQ2)
    zscores.tex       rows of the table of the z-scores (RQ1)
    counting.tex      rows of the table of ESU and RAND-ESU (RQ3)
final.tex includes these files, so no number is copied by hand. What has not been
computed yet is skipped, or shown as a dash in the tables.
"""
import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.datasets import DATASETS
from src.preprocessing import PROJECT_DIR
from src.triads import CONNECTED

from .convergence import distance_from_random
from .random_graphs import NULL_MODELS, RESULTS_DIR

OUT_DIR = PROJECT_DIR / "Reports" / "FinalReport" / "generated"
OPEN = ["021D", "021U", "021C", "111D", "111U", "201"]
CLOSED = [t for t in CONNECTED if t not in OPEN]

# A colour and a marker for every network, always the same (readable also in grey)
STYLE = dict(zip(DATASETS, [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"),
                            ("#f2a600", "D"), ("#ee7fac", "v")]))
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"
DIVERGING = LinearSegmentedColormap.from_list("orange-grey-blue", ["#f47230", "#efefef", "#257de0"])
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.3, "lines.markersize": 3.5,
    "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42,
})


def read(name):
    path = RESULTS_DIR / name
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT_DIR / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  {name}")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def convergence_figure():
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 1.9), sharey=True)
    drawn = False
    for ax, model in zip(axes, NULL_MODELS):
        ax.axhline(2, color=GREY, linewidth=0.8, linestyle="--")
        for network, (color, marker) in STYLE.items():
            if not all((RESULTS_DIR / folder / f"{network}_{model}.csv").exists()
                       for folder in ("random_graphs", "convergence")):
                continue
            steps, distances = distance_from_random(network, model)
            ax.plot(steps, distances, color=color, marker=marker, label=network)
            drawn = True
        ax.set_xscale("symlog", linthresh=0.5, linscale=0.4)
        ax.set_yscale("log")
        ax.set_xticks([0, 1, 10, 100], ["0", "1", "10", "100"])
        ax.set_xticks([], minor=True)
        ax.set_title(f"Model {model}", color=INK)
        ax.set_xlabel("steps / $|E|$")
    axes[0].set_ylabel("distance (std)")
    if not drawn:
        plt.close(fig)
        return
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes), key=lambda h: len(h[0]))
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=5,
               columnspacing=1.2, handletextpad=0.4)
    save(fig, "convergence.pdf")


def profiles_figure(model="B"):
    rows = [r for r in read("zscores.csv")
            if r["model"] == model and r["method"] == "exact" and r["triad"] in CONNECTED]
    networks = [n for n in DATASETS if any(r["network"] == n for r in rows)]
    if not networks:
        return
    sp = {(r["network"], r["triad"]): float(r["SP"]) for r in rows}
    correlation = {(r["network 1"], r["network 2"]): float(r["correlation"])
                   for r in read("correlations.csv") if r["model"] == model}

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.7, 1.9), width_ratios=[1.75, 1])
    fig.subplots_adjust(wspace=0.42)
    x = np.arange(len(CONNECTED))
    left.axhline(0, color="#c2c2c2", linewidth=0.8)
    left.axvline(len(OPEN) - 0.5, color=GREY, linewidth=0.8, linestyle=":")
    for network in networks:                           # open and closed triads are two groups:
        color, marker = STYLE[network]                 # no line between them
        values = [sp[network, t] for t in OPEN + CLOSED]
        left.plot(x[:len(OPEN)], values[:len(OPEN)], color=color, marker=marker, label=network)
        left.plot(x[len(OPEN):], values[len(OPEN):], color=color, marker=marker)
    left.set_xticks(x, OPEN + CLOSED, rotation=60)
    left.grid(axis="x", visible=False)
    left.set_ylabel("$SP$")
    left.text(0.5 * (len(OPEN) - 1), 1.02, "open", color=GREY, ha="center",
              transform=left.get_xaxis_transform())
    left.text(len(OPEN) + 0.5 * (len(CLOSED) - 1), 1.02, "closed", color=GREY, ha="center",
              transform=left.get_xaxis_transform())
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.96), ncol=5,
               columnspacing=1.2, handletextpad=0.4)

    matrix = np.array([[correlation[a, b] for b in networks] for a in networks])
    right.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1)
    for i, j in np.ndindex(matrix.shape):
        strong = abs(matrix[i, j]) > 0.7
        right.text(j, i, f"{matrix[i, j]:.2f}".replace("-", "\N{MINUS SIGN}"), ha="center",
                   va="center", color="white" if strong else INK, fontsize=6.5)
    right.set_xticks(range(len(networks)), networks, rotation=40, ha="right", rotation_mode="anchor")
    right.set_yticks(range(len(networks)), networks)
    right.set_xticks(np.arange(len(networks) + 1) - 0.5, minor=True)
    right.set_yticks(np.arange(len(networks) + 1) - 0.5, minor=True)
    right.grid(which="major", visible=False)
    right.grid(which="minor", color="white", linewidth=1.5)
    right.tick_params(which="both", length=0)
    right.spines[:].set_visible(False)
    save(fig, "profiles.pdf")


# --------------------------------------------------------------------------
# Tables (the rows and the last line; the header is in sections/results.tex)
# --------------------------------------------------------------------------
def write_table(name, lines):
    (OUT_DIR / name).write_text("% written by experiments/figures.py: do not edit\n"
                                + "\n".join([*lines, r"\bottomrule"]) + "\n")
    print(f"  {name}")


def z_text(z):
    """One decimal below 100, no decimals above, powers of ten for the huge ones."""
    if abs(z) < 100:
        return f"${z:.1f}$"
    if abs(z) < 1e5:
        return f"${z:,.0f}$".replace(",", "{,}")
    mantissa, exponent = f"{z:.1e}".split("e")
    return f"${mantissa} \\cdot 10^{int(exponent)}$"


def zscores_table():
    z = {(r["network"], r["model"], r["triad"]): float(r["z"])
         for r in read("zscores.csv") if r["method"] == "exact"}

    def line(triad, label):
        cells = []
        for network in DATASETS:
            for model in NULL_MODELS:
                value = z.get((network, model, triad))
                cells.append("--" if value is None else "fixed" if np.isnan(value) else z_text(value))
        return f"{label} & " + " & ".join(cells) + r" \\"

    write_table("zscores.tex", [line(t, t) for t in OPEN] + [r"\midrule"]
                + [line(t, t) for t in CLOSED] + [r"\midrule", line("|M|", "$|M|$")])


def counting_table(networks=("CollegeMsg", "ego-Twitter")):
    rows = read("counting.csv")
    same = {(r["network"], r["method"].replace("cut", "RAND-ESU")): r["same class"]
            for r in read("rand_esu.csv") if r["model"] == "B"}

    def speedup_text(x):
        return f"{x:.1f}" if x < 9.95 else f"{x:.0f}"

    def seconds_text(s):
        return f"{s:.3f}" if s < 0.1 else f"{s:.2f}" if s < 10 else f"{s:.0f}"

    lines = []
    for network in networks:
        mine = [r for r in rows if r["network"] == network]
        if not mine:
            continue
        if lines:
            lines.append(r"\midrule")
        esu = np.mean([float(r["seconds"]) for r in mine if r["method"] == "ESU"])
        # of RAND-ESU, only the settings used on the random graphs too
        for i, method in enumerate(m for m in dict.fromkeys(r["method"] for r in mine)
                                   if m in ("fast census", "ESU") or (network, m) in same):
            runs = [r for r in mine if r["method"] == method]
            seconds = np.mean([float(r["seconds"]) for r in runs])
            if method.startswith("RAND-ESU"):
                cuts = method.split()[1:]
                label = f"RAND-ESU $({', '.join(cuts)})$"
                q = f"{np.prod([1 - float(c) for c in cuts]):g}"
                error = (f"{100 * np.mean([float(r['mean error']) for r in runs]):.1f}\\% / "
                         f"{100 * np.max([float(r['max error']) for r in runs]):.1f}\\%")
                classes = f"{same[network, method]}\\,/\\,13"
            else:
                label = "Our census" if method == "fast census" else method
                q, error, classes = "1", "exact", "13\\,/\\,13"
            lines.append(f"{network if i == 0 else ''} & {label} & {q} & {seconds_text(seconds)} & "
                         f"${speedup_text(esu / seconds)}\\times$ & {error} & {classes} \\\\")
    write_table("counting.tex", lines or [r"\multicolumn{7}{c}{not computed yet} \\"])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"written in {OUT_DIR.relative_to(PROJECT_DIR)}/:")
    convergence_figure()
    profiles_figure()
    zscores_table()
    counting_table()


if __name__ == "__main__":
    main()
