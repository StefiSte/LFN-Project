import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.triads import CONNECTED, TRIAD_NAMES

PROJECT_DIR = Path(__file__).resolve().parents[1]


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def make_fake_inputs(root):
    for net in ("CollegeMsg", "email-Eu-core", "wiki-Vote"):
        processed = root / "data" / "processed" / f"{net}.npz"
        processed.parent.mkdir(parents=True, exist_ok=True)
        arcs = np.asarray([(0, 1), (1, 0), (1, 2)], dtype=np.int64)
        np.savez_compressed(
            processed,
            n=3,
            arcs=arcs,
            M=np.asarray([(0, 1)], dtype=np.int64),
            O=np.asarray([(1, 2)], dtype=np.int64),
            node_labels=np.arange(3),
            raw_lines=4,
            self_loops_removed=0,
            duplicates_merged=1,
        )

    for model in ("A", "B"):
        folder = root / "results" / "CollegeMsg" / model
        zscore_rows = []
        stability_rows = []
        for index, triad in enumerate(TRIAD_NAMES):
            z = (index - 7) * (1 if model == "A" else 0.8)
            cls = "motif" if z > 2 else "anti-motif" if z < -2 else "-"
            zscore_rows.append({
                "triad": triad, "real": 100 + index, "mean": 95 + index,
                "std": 2, "z": z, "SP": 0.1, "class": cls,
                "sp": 0.1, "cls": "motif" if z > 2 else "anti" if z < -2 else "neutral",
                "seed": 0, "P": 100, "factor": 100, "model": model,
            })
            for k in (10, 100, 1000):
                stability_rows.append({
                    "factor": k, "triad": triad, "real": 100 + index,
                    "mean_random": 95 + index, "std_random": 2, "z": z,
                    "class": cls, "k": k, "mean": 95 + index, "std": 2,
                    "cls": "motif" if z > 2 else "anti" if z < -2 else "neutral",
                    "seed": 0, "P": 100, "model": model,
                })
        write_csv(folder / "zscores.csv", list(zscore_rows[0]), zscore_rows)
        write_csv(folder / "zscore_stability.csv", list(stability_rows[0]), stability_rows)
        (folder / "run_summary.json").write_text(json.dumps({
            "P": 100, "factor": 100, "seed": 0, "model": model,
            "accepted_fraction": 0.8,
            "rejected_fraction_per_reason": {"rejected duplicate": 0.2},
            "seconds_per_random_graph": 0.1,
        }), encoding="utf-8")

        convergence_rows = []
        for checkpoint in (10, 100, 1000):
            for chain in (0, 1):
                row = {
                    "chain": chain, "factor": checkpoint, "steps": checkpoint * 3,
                    "checkpoint": checkpoint, "steps_over_m": checkpoint,
                    "seed": 0, "P": 2, "model": model,
                }
                row.update({
                    triad: 100 + index + chain + (checkpoint == 10)
                    for index, triad in enumerate(TRIAD_NAMES)
                })
                convergence_rows.append(row)
        write_csv(folder / "convergence.csv", list(convergence_rows[0]), convergence_rows)

    counting_dir = root / "results" / "CollegeMsg" / "counting"
    counting_dir.mkdir(parents=True, exist_ok=True)
    exact = [None if triad not in CONNECTED else 10 + index
             for index, triad in enumerate(TRIAD_NAMES)]
    for seed in range(2):
        for method, cut_prob, seconds in (
            ("esu", [0.0, 0.0, 0.0], 0.2 + seed * 0.01),
            ("randesu", [0.0, 0.0, 0.5], 0.1 + seed * 0.01),
            ("randesu", [0.0, 0.0, 0.8], 0.05 + seed * 0.01),
        ):
            result = {
                "method": method,
                "cut_prob": cut_prob,
                "seed": seed,
                "seconds": seconds,
                "counts_list": exact,
            }
            if method == "esu":
                name = f"esu_s{seed}.json"
            else:
                cut_label = "-".join(f"{value:g}" for value in cut_prob)
                name = f"randesu_cp{cut_label}_s{seed}.json"
            (counting_dir / name).write_text(json.dumps(result), encoding="utf-8")


def csv_header(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return next(csv.reader(stream))


def assert_pdf_size(path, width, height):
    content = path.read_bytes()
    match = re.search(
        rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]",
        content,
    )
    assert match, f"PDF page size missing from {path}"
    assert abs(float(match.group(1)) - width * 72) < 0.1
    assert abs(float(match.group(2)) - height * 72) < 0.1


def test_report_builds_midterm_assets_and_schemas(tmp_path):
    make_fake_inputs(tmp_path)
    process = subprocess.run(
        [
            sys.executable, "-m", "src.report", "--midterm",
            "--nets", "CollegeMsg,email-Eu-core,wiki-Vote", "--k", "100",
            "--project-root", str(tmp_path),
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )

    summary = tmp_path / "results" / "summary"
    assert csv_header(summary / "network_stats.csv") == [
        "net", "relation", "n", "raw_lines", "m", "mutual_pairs",
        "one_way", "reciprocity", "max_in", "max_out",
    ]
    assert csv_header(summary / "zscores_all.csv") == [
        "net", "model", "triad", "real", "mean", "std", "z", "sp", "cls",
    ]
    assert csv_header(summary / "zstability_summary.csv") == [
        "model", "k", "n_class_changes_vs_kmax", "max_abs_dz",
    ]
    assert csv_header(summary / "counting_all.csv") == [
        "net", "method", "cut_prob", "seed", "seconds", "speedup_vs_esu",
        *[f"rel_err_{triad}" for triad in CONNECTED],
    ]

    figures = summary / "figures"
    assert_pdf_size(figures / "fig_mid_convergence.pdf", 3.4, 2.0)
    assert_pdf_size(figures / "fig_mid_zscores.pdf", 7.0, 2.0)
    tables = summary / "tables"
    assert {path.name for path in tables.glob("*.tex")} == {
        "tab_mid_networks.tex", "tab_mid_counting.tex", "tab_mid_zscores.tex",
    }
    assert (summary / "run_info.json").is_file()
    assert len(process.stdout.splitlines()) == 10
