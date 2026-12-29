"""Preprocessing of the SNAP datasets.

Turns a raw SNAP edge-list file into a clean directed graph and splits it into
the two parts used by null model (B):

    M : mutual pairs   u <-> v   (stored once, as (u, v) with u < v)
    O : one-way arcs   u  -> v   (v -> u does not exist)

Steps (same for every dataset):
  1. read the edge list (.txt or .gz), skipping comment lines starting with '#'
     and ignoring any extra column (e.g. the timestamps of CollegeMsg);
  2. relabel the nodes as 0, 1, ..., n-1, so that we can use numpy arrays
     (the original ids are kept in `node_labels`);
  3. remove self-loops (u -> u) and merge repeated arcs into one;
  4. split the arcs into M and O and check that nothing was lost.

Usage from the Project folder:
    python3 -m src.preprocessing CollegeMsg
    (reads data/CollegeMsg.gz, writes data/processed/CollegeMsg.npz)

Usage from Python:
    from src.preprocessing import load_processed
    g = load_processed("CollegeMsg")
    g.n, g.arcs, g.M, g.O
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"


@dataclass
class DirectedGraph:
    """A simple directed graph on nodes 0..n-1, already split into M and O."""
    name: str
    n: int                    # number of nodes
    arcs: np.ndarray          # shape (m, 2): every arc u -> v, no self-loops, no duplicates
    M: np.ndarray             # shape (|M|, 2): mutual pairs (u, v) with u < v
    O: np.ndarray             # shape (|O|, 2): one-way arcs (u, v)
    node_labels: np.ndarray   # node_labels[i] = original SNAP id of node i
    raw_lines: int = 0
    self_loops_removed: int = 0
    duplicates_merged: int = 0

    @property
    def m(self):
        return len(self.arcs)

    def summary(self):
        """A few statistics, useful for experiment E1."""
        return {
            "nodes": self.n,
            "arcs": self.m,
            "mutual pairs |M|": len(self.M),
            "one-way arcs |O|": len(self.O),
            "reciprocity (arcs in a mutual pair)": 2 * len(self.M) / self.m,
        }


# --------------------------------------------------------------------------
# Step 1-3: read, relabel, clean
# --------------------------------------------------------------------------
def read_edge_list(path):
    """Read a SNAP edge list and return the raw (source, target) pairs.

    Works for plain text and .gz files; lines starting with '#' are comments;
    only the first two columns are used."""
    raw = np.loadtxt(path, comments="#", usecols=(0, 1), dtype=np.int64, ndmin=2)
    return raw


def clean_and_relabel(raw):
    """Relabel nodes as 0..n-1, remove self-loops and duplicate arcs.

    Returns (arcs, node_labels). All nodes that appear in the file are kept,
    so n matches the number of nodes reported by SNAP."""
    # np.unique gives the sorted list of original ids and, for every endpoint,
    # its position in that list: this position is the new label.
    node_labels, new_ids = np.unique(raw.ravel(), return_inverse=True)
    arcs = new_ids.reshape(-1, 2)

    arcs = arcs[arcs[:, 0] != arcs[:, 1]]       # remove self-loops
    arcs = np.unique(arcs, axis=0)              # merge repeated arcs (also sorts them)
    return arcs, node_labels


# --------------------------------------------------------------------------
# Step 4: split into mutual pairs (M) and one-way arcs (O)
# --------------------------------------------------------------------------
def split_mutual_oneway(arcs, n):
    """Split the arcs into mutual pairs M (u < v) and one-way arcs O."""
    u, v = arcs[:, 0], arcs[:, 1]
    key = u * n + v            # one integer per arc u -> v
    reverse_key = v * n + u    # the integer of the reverse arc v -> u
    has_reverse = np.isin(reverse_key, key)

    M = arcs[has_reverse & (u < v)]   # each mutual pair once
    O = arcs[~has_reverse]
    return M, O


def check_split(arcs, M, O, n):
    """Sanity checks: raise an error if something is wrong."""
    assert np.all(arcs[:, 0] != arcs[:, 1]), "self-loops found"
    assert len(np.unique(arcs, axis=0)) == len(arcs), "duplicate arcs found"
    assert 2 * len(M) + len(O) == len(arcs), "2|M| + |O| must equal the number of arcs"
    assert np.all(M[:, 0] < M[:, 1]), "mutual pairs must be stored with u < v"

    # rebuild the graph from M and O: it must be exactly the original one
    rebuilt = np.vstack([M, M[:, ::-1], O])
    assert np.array_equal(np.unique(rebuilt, axis=0), arcs), "M and O do not rebuild the graph"

    # no one-way arc may have its reverse in O (otherwise it would be mutual)
    keys_O = O[:, 0] * n + O[:, 1]
    assert not np.any(np.isin(O[:, 1] * n + O[:, 0], keys_O)), "O contains a mutual pair"


# --------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------
def build_graph(name, path):
    raw = read_edge_list(path)
    arcs, node_labels = clean_and_relabel(raw)
    n = len(node_labels)
    M, O = split_mutual_oneway(arcs, n)
    check_split(arcs, M, O, n)
    non_loops = raw[raw[:, 0] != raw[:, 1]]
    return DirectedGraph(
        name=name,
        n=n,
        arcs=arcs,
        M=M,
        O=O,
        node_labels=node_labels,
        raw_lines=len(raw),
        self_loops_removed=len(raw) - len(non_loops),
        duplicates_merged=len(non_loops) - len(arcs),
    )


def save_processed(g):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{g.name}.npz"
    np.savez_compressed(
        out,
        n=g.n,
        arcs=g.arcs,
        M=g.M,
        O=g.O,
        node_labels=g.node_labels,
        raw_lines=g.raw_lines,
        self_loops_removed=g.self_loops_removed,
        duplicates_merged=g.duplicates_merged,
    )
    return out


def load_processed(name):
    """Load a preprocessed graph. If data/processed/<name>.npz is missing (or was
    written by an old version, without the raw-file statistics), it is created
    from data/<name>.gz first."""
    path, raw_path = PROCESSED_DIR / f"{name}.npz", DATA_DIR / f"{name}.gz"
    if path.exists():
        with np.load(path) as d:
            if "raw_lines" in d.files:
                return DirectedGraph(
                    name=name,
                    n=int(d["n"]),
                    arcs=d["arcs"],
                    M=d["M"],
                    O=d["O"],
                    node_labels=d["node_labels"],
                    raw_lines=int(d["raw_lines"]),
                    self_loops_removed=int(d["self_loops_removed"]),
                    duplicates_merged=int(d["duplicates_merged"]),
                )
    if not raw_path.exists():
        raise FileNotFoundError(f"data/{name}.gz not found: download it with "
                                "python3 -m src.datasets")
    g = build_graph(name, raw_path)
    save_processed(g)
    return g


def main():
    parser = argparse.ArgumentParser(description="Preprocess a SNAP dataset.")
    parser.add_argument("name", help="dataset name, e.g. CollegeMsg (reads data/<name>.gz)")
    parser.add_argument("--input", help="path of the raw file, if different from data/<name>.gz")
    args = parser.parse_args()

    path = Path(args.input) if args.input else DATA_DIR / f"{args.name}.gz"
    g = build_graph(args.name, path)
    out = save_processed(g)

    print(f"{args.name}  (from {path.name})")
    for k, val in g.summary().items():
        print(f"  {k:38s} {val:.3f}" if isinstance(val, float) else f"  {k:38s} {val}")
    print(f"saved to {out.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
