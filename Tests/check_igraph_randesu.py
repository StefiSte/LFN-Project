"""Check how igraph's RAND-ESU (Graph.motifs_randesu with cut_prob) scales its counts.

cut_prob[d] is the probability of cutting the search tree at level d, so each
connected triad should be reached with probability q = prod(1 - cut_prob[d]).
If igraph returns raw counts (as its C code suggests), the mean of the raw
totals divided by the exact total should be about q (0.5 below); if igraph
rescaled them, it would be about 1.

Run from the Project folder:
    python3 Tests/check_igraph_randesu.py
"""
from pathlib import Path

import igraph as ig
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
d = np.load(PROJECT_DIR / "data" / "processed" / "CollegeMsg.npz")
n, arcs = int(d["n"]), d["arcs"]

G = ig.Graph(n=n, edges=arcs.tolist(), directed=True)
exact = np.nansum(G.motifs_randesu(size=3))        # all connected triads, no cuts
print(f"exact number of connected triads: {exact:,.0f} (expected 727,244)")

for cp in ([0, 0, 0.5], [0, 0.5, 0], [0.5, 0, 0]):
    q = np.prod([1 - c for c in cp])
    runs = np.array([np.nansum(G.motifs_randesu(size=3, cut_prob=cp)) for _ in range(50)])
    print(f"cut_prob={cp}: q = {q:.2f}, mean raw / exact = {runs.mean() / exact:.4f}, "
          f"mean (raw / q) / exact = {runs.mean() / q / exact:.4f}, "
          f"single-run std = {runs.std(ddof=1) / q / exact:.2%}")
