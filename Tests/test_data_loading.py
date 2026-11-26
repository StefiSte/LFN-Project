"""Tests for CollegeMsg parsing and graph normalization."""

import gzip
from pathlib import Path

from src.data_loading import load_collegemsg


def test_plain_and_gzip_loading_normalizes_edges(tmp_path: Path) -> None:
    """Duplicates and loops are dropped and node IDs are sorted and remapped."""
    data = "30 10 100\n10 20 101\n30 10 102\n20 20 103\n20 10 104\n"
    text_path = tmp_path / "CollegeMsg.txt"
    gzip_path = tmp_path / "CollegeMsg.txt.gz"
    text_path.write_text(data, encoding="utf-8")
    with gzip.open(gzip_path, "wt", encoding="utf-8") as file:
        file.write(data)

    expected = ([(0, 1), (1, 0), (2, 0)], 3)
    assert load_collegemsg(str(text_path)) == expected
    assert load_collegemsg(str(gzip_path)) == expected
