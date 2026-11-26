"""Load the SNAP CollegeMsg temporal edge list as a simple directed graph."""

import gzip

EXPECTED_N = 1899
EXPECTED_M = 20296


def load_collegemsg(path: str) -> tuple[list[tuple[int, int]], int]:
    """Drop loops and duplicate arcs, and relabel nodes in sorted order."""
    opener = gzip.open if path.endswith(".gz") else open
    unique_edges: set[tuple[int, int]] = set()
    raw_lines = 0
    self_loops = 0
    with opener(path, "rt", encoding="utf-8") as data:
        for line in data:
            raw_lines += 1
            src, dst, timestamp = line.split()
            u, v = int(src), int(dst)
            int(timestamp)
            if u == v:
                self_loops += 1
                continue
            unique_edges.add((u, v))

    nodes = sorted({node for edge in unique_edges for node in edge})
    node_index = {node: i for i, node in enumerate(nodes)}
    edges = sorted((node_index[u], node_index[v]) for u, v in unique_edges)
    n, m = len(nodes), len(edges)
    mutual_pairs = sum(u < v and (v, u) in unique_edges for u, v in unique_edges)
    print(f"Raw lines: {raw_lines}")
    print(f"Self-loops dropped: {self_loops}")
    print(f"n={n}, m={m}, mutual pairs={mutual_pairs}")
    if (n, m) != (EXPECTED_N, EXPECTED_M):
        print(f"WARNING: expected n={EXPECTED_N}, m={EXPECTED_M}; got n={n}, m={m}")
    return edges, n
