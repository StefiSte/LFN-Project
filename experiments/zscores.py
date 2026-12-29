"""From the counts of the random graphs to the answers of RQ1, RQ2 and RQ3.

    python3 -m experiments.zscores

Reads results/random_graphs/*.csv (written by experiments/random_graphs.py) and
writes, in results/:
    zscores.csv       z-score, significance profile and class of every triad, for
                      every network, null model and counting method. The "triad"
                      |M| is the number of mutual pairs (RQ1, reciprocity).
    correlations.csv  correlation between the profiles of every two networks (RQ2)
    rand_esu.csv      do RAND-ESU and the exact counts find the same motifs? (RQ3)
    moves.csv         fraction of accepted and rejected moves of the chains
It takes a few seconds, so it can be run again at any time.
"""
import csv
from itertools import product

import numpy as np

from src.datasets import DATASETS
from src.triads import CONNECTED, classify

from .random_graphs import METHODS, NULL_MODELS, RESULTS_DIR, read_rows


def z_score(real, random_values):
    """(z, mean, std); z is NaN if the value is the same in every random graph."""
    mean, std = np.mean(random_values), np.std(random_values, ddof=1)
    return ((real - mean) / std if std > 0 else np.nan), mean, std


def analyse(network, model, method):
    """The rows of zscores.csv for one network, one null model and one method."""
    rows = read_rows(RESULTS_DIR / "random_graphs" / f"{network}_{model}.csv")
    real = next(r for r in rows if r["graph"] == "real")
    random_rows = [r for r in rows if r["graph"] != "real"]

    columns = {t: f"{method} {t}" for t in CONNECTED}
    if method == "exact":
        columns["|M|"] = "mutual pairs"
    result = []
    for triad, column in columns.items():
        value = float(real[column])
        z, mean, std = z_score(value, [float(r[column]) for r in random_rows])
        result.append({"network": network, "model": model, "method": method, "graphs": len(random_rows),
                       "triad": triad, "real": value, "mean": mean, "std": std, "z": z,
                       "class": classify(z) if triad in CONNECTED else ""})
    norm = np.sqrt(sum(r["z"] ** 2 for r in result if r["triad"] in CONNECTED))
    for r in result:
        r["SP"] = r["z"] / norm if r["triad"] in CONNECTED else np.nan
    return result


def available():
    """The (network, model) pairs with at least two random graphs."""
    return [(n, m) for n, m in product(DATASETS, NULL_MODELS)
            if len(read_rows(RESULTS_DIR / "random_graphs" / f"{n}_{m}.csv")) >= 3]


def correlations(profiles):
    """Pearson correlation between the significance profiles of every two networks."""
    rows = []
    for model in NULL_MODELS:
        networks = [n for n in DATASETS if (n, model) in profiles]
        for a, b in product(networks, networks):
            c = np.corrcoef(profiles[a, model], profiles[b, model])[0, 1]
            rows.append({"model": model, "network 1": a, "network 2": b, "correlation": c})
    return rows


def compare_methods(classes):
    """For every RAND-ESU setting, the triads with a different class than with exact counts."""
    rows = []
    for (network, model, method), found in classes.items():
        if method != "exact":
            exact = classes[network, model, "exact"]
            different = [t for t in CONNECTED if found[t] != exact[t]]
            rows.append({"network": network, "model": model, "method": method,
                         "same class": len(CONNECTED) - len(different),
                         "different": " ".join(different)})
    return rows


def move_fractions(network, model):
    """Mean over the random graphs of the fraction of moves accepted, rejected, ..."""
    rows = read_rows(RESULTS_DIR / "random_graphs" / f"{network}_{model}.csv")[1:]
    names = [k for k in rows[0] if k.startswith(("accepted", "rejected", "no change"))]
    return [{"network": network, "model": model, "move": k,
             "fraction": np.mean([float(r[k]) for r in rows])} for k in names]


def save(name, rows):
    with open(RESULTS_DIR / name, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) and k != "real" else v
                             for k, v in r.items()})


def print_table(zscores):
    """z-scores with exact counts: one line per triad, one column per network and model."""
    exact = {(r["network"], r["model"], r["triad"]): r["z"] for r in zscores if r["method"] == "exact"}
    pairs = list(dict.fromkeys((n, m) for n, m, _ in exact))
    print("z-scores, exact counts\n" + " " * 6 + "".join(f"{n:>16s}" for n, _ in pairs))
    print("triad " + "".join(f"{m:>16s}" for _, m in pairs))
    for t in [*CONNECTED, "|M|"]:
        values = [exact[n, m, t] for n, m in pairs]
        print(f"{t:6s}" + "".join(f"{'fixed' if np.isnan(z) else f'{z:.1f}':>16s}" for z in values))


def main():
    pairs = available()
    if not pairs:
        raise SystemExit("no results yet: run python3 -m experiments.random_graphs first")
    zscores = [r for (n, m), method in product(pairs, METHODS) for r in analyse(n, m, method)]
    triads = [r for r in zscores if r["triad"] in CONNECTED]

    profiles, classes = {}, {}
    for r in triads:
        classes.setdefault((r["network"], r["model"], r["method"]), {})[r["triad"]] = r["class"]
        if r["method"] == "exact":
            profiles.setdefault((r["network"], r["model"]), []).append(r["SP"])
    correlation_rows, method_rows = correlations(profiles), compare_methods(classes)

    save("zscores.csv", zscores)
    save("correlations.csv", correlation_rows)
    save("rand_esu.csv", method_rows)
    save("moves.csv", [r for n, m in pairs for r in move_fractions(n, m)])

    print_table(zscores)
    print("\nCorrelation of the significance profiles")
    for r in correlation_rows:
        if list(DATASETS).index(r["network 1"]) < list(DATASETS).index(r["network 2"]):
            print(f"  model {r['model']}: {r['network 1']:14s} {r['network 2']:14s} {r['correlation']:6.2f}")
    print("\nTriads with the same class with RAND-ESU and with exact counts (out of 13)")
    for r in method_rows:
        print(f"  {r['network']:14s} {r['model']}  {r['method']:12s} {r['same class']:3d}  {r['different']}")
    print("\nsaved zscores.csv, correlations.csv, rand_esu.csv and moves.csv in results/")


if __name__ == "__main__":
    main()
