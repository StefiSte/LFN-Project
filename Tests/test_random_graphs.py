"""Tests for experiments/random_graphs.py: a stopped run must continue correctly."""
import pytest

from experiments import random_graphs
from experiments.random_graphs import read_rows, run


@pytest.fixture
def results(tmp_path, monkeypatch):
    if not (random_graphs.PROJECT_DIR / "data" / "CollegeMsg.gz").exists():
        pytest.skip("data/CollegeMsg.gz not found (python3 -m src.datasets)")
    monkeypatch.setattr(random_graphs, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(random_graphs, "PROJECT_DIR", tmp_path)
    return tmp_path / "random_graphs" / "CollegeMsg_B.csv"


def counts(path):
    """What must not depend on how the run was split: everything except the time."""
    rows = read_rows(path)
    return {r["graph"]: {k: v for k, v in r.items() if k != "seconds"} for r in rows}


def test_stopped_and_continued_run_gives_the_same_rows(results):
    run("CollegeMsg", "B", n_graphs=4, steps=1, seed=0, workers=2)
    all_at_once = counts(results)
    assert list(sorted(all_at_once)) == ["1", "2", "3", "4", "real"]
    results.unlink()

    run("CollegeMsg", "B", n_graphs=2, steps=1, seed=0, workers=1)
    text = results.read_text()
    results.write_text(text[:-20])                       # a crash in the middle of the last row
    assert len(read_rows(results)) == 2                  # the real graph and one random graph
    run("CollegeMsg", "B", n_graphs=4, steps=1, seed=0, workers=2)
    assert counts(results) == all_at_once


def test_files_with_other_settings_are_not_mixed(results):
    run("CollegeMsg", "B", n_graphs=1, steps=1, seed=0, workers=1)
    with pytest.raises(SystemExit):
        run("CollegeMsg", "B", n_graphs=2, steps=2, seed=0, workers=1)
