"""Null model (B): random directed graphs with the same mutual pairs and one-way degrees.

Every node keeps
  * its number of mutual partners      (u <-> v),
  * its number of outgoing one-way arcs (u -> v, no v -> u),
  * its number of incoming one-way arcs,
so the random graph has the same degrees AND the same reciprocity as the real one.

The graph is split into M (mutual pairs, an undirected graph) and O (one-way
arcs, a directed graph). At every step, with probability p_M we try an
undirected swap in M (the algorithm seen in class), otherwise a move of the
Berger--Mueller-Hannemann chain in O (directed swap, or reorientation of a
directed triangle). A move is rejected -- and the graph stays the same -- if it
would create a self-loop, a duplicate, or link a pair of nodes that is already
linked in M or in O (merge rule). Rejected moves count as steps.

Speed: if numba is installed (pip install numba) the main loop is compiled and
runs ~50-100x faster; otherwise the same code runs in plain Python. Both give
exactly the same result for the same seed, because all random numbers are drawn
outside the loop with numpy.

Usage from the Project folder:
    python3 -m src.null_model_b CollegeMsg --P 100 --factor 100 --seed 0
    -> data/random/CollegeMsg/B/rg_000.npz ... rg_099.npz + summary.json

Usage from Python:
    from src.preprocessing import load_processed
    from src.null_model_b import random_graph_B, ChainB
    g = load_processed("CollegeMsg")
    M, O, stats = random_graph_B(g, n_steps=100 * g.m, seed=0)   # one random graph

    chain = ChainB(g, seed=0)     # a chain that can be paused and continued
    chain.run(g.m); chain.run(g.m)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

try:                                    # works both with "python3 -m src.null_model_b"
    from .preprocessing import load_processed, DATA_DIR, PROJECT_DIR
except ImportError:                     # ... and with "python3 null_model_b.py" from src/
    from preprocessing import load_processed, DATA_DIR, PROJECT_DIR

# numba is optional: without it, njit does nothing and the loop runs in Python
try:
    if os.environ.get("NO_NUMBA"):
        raise ImportError
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


# Positions in the `counts` array (statistics of the run, useful for E2)
NO_CHANGE = 0      # the proposed move would not change the graph (e.g. two arcs from the same node)
ACC_M = 1          # accepted undirected swap in M
ACC_O = 2          # accepted directed swap in O
ACC_TRI = 3        # accepted triangle reorientation in O
REJ_SELF = 4       # rejected: would create a self-loop
REJ_DUP = 5        # rejected: the new edge already exists (same part)
REJ_MERGE = 6      # rejected by the merge rule (pair already linked in the other part,
                   #   or the reverse arc exists, i.e. a new mutual pair would appear)
REJ_TRI = 7        # rejected: two arcs a->b->d not closed by d->a (no triangle to reorient)
COUNTER_NAMES = ["no change", "accepted M swap", "accepted O swap", "accepted triangle",
                 "rejected self-loop", "rejected duplicate", "rejected merge rule",
                 "rejected not a triangle"]


# --------------------------------------------------------------------------
# The main loop (plain Python; compiled by numba if available)
# --------------------------------------------------------------------------
def _run_steps_py(M, O, mutual, posO, r_type, u1, u2, bits, p_M, counts):
    """Run len(r_type) steps of the chain, modifying M, O, mutual, posO in place.

    M      : (|M|, 2) mutual pairs, stored as (min, max)
    O      : (|O|, 2) one-way arcs
    mutual : n x n bool matrix, mutual[x, y] = mutual[y, x] = True if x <-> y
    posO   : n x n int matrix, posO[x, y] = row of arc x -> y in O, or -1
    r_type, u1, u2, bits : pre-drawn random numbers, one per step
    """
    nM = M.shape[0]
    nO = O.shape[0]
    for t in range(r_type.shape[0]):
        if r_type[t] < p_M:
            # ---------- undirected swap in M:  a-b, c-d  ->  a-d, c-b ----------
            if nM < 2:
                counts[NO_CHANGE] += 1
                continue
            i = int(u1[t] * nM)
            j = int(u2[t] * (nM - 1))
            if j >= i:
                j += 1                   # two different pairs
            a = M[i, 0]
            b = M[i, 1]
            c = M[j, 0]
            d = M[j, 1]
            if bits[t] & 1:              # random orientation of the two pairs
                a, b = b, a
            if bits[t] & 2:
                c, d = d, c
            if a == c or b == d:
                counts[NO_CHANGE] += 1
                continue
            if a == d or c == b:
                counts[REJ_SELF] += 1
                continue
            if mutual[a, d] or mutual[c, b]:
                counts[REJ_DUP] += 1
                continue
            if posO[a, d] >= 0 or posO[d, a] >= 0 or posO[c, b] >= 0 or posO[b, c] >= 0:
                counts[REJ_MERGE] += 1
                continue
            mutual[a, b] = False
            mutual[b, a] = False
            mutual[c, d] = False
            mutual[d, c] = False
            mutual[a, d] = True
            mutual[d, a] = True
            mutual[c, b] = True
            mutual[b, c] = True
            M[i, 0] = min(a, d)
            M[i, 1] = max(a, d)
            M[j, 0] = min(c, b)
            M[j, 1] = max(c, b)
            counts[ACC_M] += 1
        else:
            # ---------- Berger--Mueller-Hannemann move in O ----------
            if nO < 2:
                counts[NO_CHANGE] += 1
                continue
            i = int(u1[t] * nO)
            j = int(u2[t] * (nO - 1))
            if j >= i:
                j += 1
            a = O[i, 0]
            b = O[i, 1]
            c = O[j, 0]
            d = O[j, 1]
            if b == c:
                # directed path a -> b -> d: reorient the triangle if d -> a exists.
                # The three pairs are already one-way arcs, so the reversed arcs do
                # not exist (the triangle is induced) and the merge rule holds.
                if d == a:
                    counts[REJ_TRI] += 1
                    continue
                k = posO[d, a]
                if k < 0:
                    counts[REJ_TRI] += 1
                    continue
                posO[a, b] = -1
                posO[b, d] = -1
                posO[d, a] = -1
                O[i, 0] = b                   # a -> b  becomes  b -> a
                O[i, 1] = a
                posO[b, a] = i
                O[j, 0] = d                   # b -> d  becomes  d -> b
                O[j, 1] = b
                posO[d, b] = j
                O[k, 0] = a                   # d -> a  becomes  a -> d
                O[k, 1] = d
                posO[a, d] = k
                counts[ACC_TRI] += 1
            else:
                # directed swap: a -> b, c -> d  ->  a -> d, c -> b
                if a == c or b == d:
                    counts[NO_CHANGE] += 1
                    continue
                if a == d:
                    counts[REJ_SELF] += 1
                    continue
                if posO[a, d] >= 0 or posO[c, b] >= 0:
                    counts[REJ_DUP] += 1
                    continue
                if posO[d, a] >= 0 or posO[b, c] >= 0 or mutual[a, d] or mutual[c, b]:
                    counts[REJ_MERGE] += 1
                    continue
                posO[a, b] = -1
                posO[c, d] = -1
                O[i, 1] = d
                posO[a, d] = i
                O[j, 1] = b
                posO[c, b] = j
                counts[ACC_O] += 1


_run_steps = njit(cache=True)(_run_steps_py) if HAVE_NUMBA else _run_steps_py


# --------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------
class ChainB:
    """A Markov chain of model B that can be run, paused and continued.

    chain = ChainB(g, seed=0)
    chain.run(1_000_000)          # 1M steps
    chain.run(1_000_000)          # 1M more steps, continuing from where it stopped
    chain.M, chain.O              # current random graph
    chain.stats()                 # what happened so far (accepted / rejected moves)

    g        : DirectedGraph from preprocessing.load_processed
    seed     : int or numpy SeedSequence, for reproducibility
    p_M      : probability of a move in M; default |M| / (|M| + |O|), so that every
               edge gets about the same attention. Any fixed value keeps the
               sampling uniform; it only changes the speed of mixing.
    """

    def __init__(self, g, seed, p_M=None, use_numba=True, batch_size=1_000_000):
        n = g.n
        if n * n * 5 > 3e9:
            raise MemoryError(f"n = {n} is too large for the dense n x n matrices "
                              "used here (fine for CollegeMsg, email-Eu-core, wiki-Vote).")
        self.n = n
        self.M = g.M.astype(np.int64).copy()
        self.O = g.O.astype(np.int64).copy()
        self.mutual = np.zeros((n, n), dtype=np.bool_)
        self.mutual[self.M[:, 0], self.M[:, 1]] = True
        self.mutual[self.M[:, 1], self.M[:, 0]] = True
        self.posO = np.full((n, n), -1, dtype=np.int32)
        self.posO[self.O[:, 0], self.O[:, 1]] = np.arange(len(self.O), dtype=np.int32)

        self.p_M = len(self.M) / (len(self.M) + len(self.O)) if p_M is None else p_M
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(len(COUNTER_NAMES), dtype=np.int64)
        self._run = _run_steps if use_numba else _run_steps_py
        self.batch_size = batch_size
        self.steps_done = 0

    def run(self, n_steps):
        """Run n_steps more steps (rejected moves included)."""
        done = 0
        while done < n_steps:                  # random numbers are drawn in batches
            size = min(self.batch_size, n_steps - done)
            r_type = self.rng.random(size)
            u1 = self.rng.random(size)
            u2 = self.rng.random(size)
            bits = self.rng.integers(0, 4, size)
            self._run(self.M, self.O, self.mutual, self.posO,
                      r_type, u1, u2, bits, self.p_M, self.counts)
            done += size
        self.steps_done += n_steps
        return self

    def stats(self):
        stats = dict(zip(COUNTER_NAMES, self.counts.tolist()))
        stats["steps"] = int(self.steps_done)
        stats["p_M"] = float(self.p_M)
        return stats


def random_graph_B(g, n_steps, seed, p_M=None, use_numba=True, batch_size=1_000_000):
    """Return (M, O, stats) of one random graph of model B: a fresh chain started
    from graph g and run for n_steps proposed moves (e.g. 100 * g.m)."""
    chain = ChainB(g, seed, p_M=p_M, use_numba=use_numba, batch_size=batch_size)
    chain.run(n_steps)
    return chain.M, chain.O, chain.stats()


def arcs_from_split(M, O):
    """Rebuild the full list of arcs (sorted) from M and O."""
    arcs = np.vstack([M, M[:, ::-1], O])
    return np.unique(arcs, axis=0)


def check_same_constraints(g, M, O):
    """Raise an error if (M, O) does not satisfy the constraints of model B."""
    n = g.n
    assert len(M) == len(g.M) and len(O) == len(g.O), "sizes changed"
    assert np.all(M[:, 0] < M[:, 1]), "M not stored as (min, max) / self-loop in M"
    assert np.all(O[:, 0] != O[:, 1]), "self-loop in O"
    same = np.array_equal
    assert same(np.bincount(M.ravel(), minlength=n), np.bincount(g.M.ravel(), minlength=n)), \
        "mutual degrees changed"
    assert same(np.bincount(O[:, 0], minlength=n), np.bincount(g.O[:, 0], minlength=n)), \
        "one-way out-degrees changed"
    assert same(np.bincount(O[:, 1], minlength=n), np.bincount(g.O[:, 1], minlength=n)), \
        "one-way in-degrees changed"
    keys_M = M[:, 0] * n + M[:, 1]
    keys_O = O[:, 0] * n + O[:, 1]
    assert len(np.unique(keys_M)) == len(M), "duplicate mutual pair"
    assert len(np.unique(keys_O)) == len(O), "duplicate one-way arc"
    assert not np.any(np.isin(O[:, 1] * n + O[:, 0], keys_O)), "a mutual pair appeared in O"
    pairs_O = np.minimum(O[:, 0], O[:, 1]) * n + np.maximum(O[:, 0], O[:, 1])
    assert not np.any(np.isin(pairs_O, keys_M)), "a pair is linked both in M and in O"


# --------------------------------------------------------------------------
# Command line: generate P random graphs and save them
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate random graphs of null model B.")
    parser.add_argument("name", help="processed dataset, e.g. CollegeMsg")
    parser.add_argument("--P", type=int, default=100, help="number of random graphs")
    parser.add_argument("--factor", type=float, default=100,
                        help="steps per random graph = factor * number of arcs")
    parser.add_argument("--seed", type=int, default=0, help="base seed")
    parser.add_argument("--no-numba", action="store_true", help="force plain Python")
    args = parser.parse_args()

    g = load_processed(args.name)
    n_steps = int(args.factor * g.m)
    out_dir = DATA_DIR / "random" / args.name / "B"
    out_dir.mkdir(parents=True, exist_ok=True)
    use_numba = HAVE_NUMBA and not args.no_numba
    print(f"{args.name}: {args.P} random graphs, {n_steps:,} steps each, "
          f"{'numba' if use_numba else 'plain Python (pip install numba to go faster)'}")

    # one independent seed per random graph: graph i can be regenerated alone
    seeds = np.random.SeedSequence(args.seed).spawn(args.P)
    totals = {}
    t0 = time.time()
    for idx, s in enumerate(seeds):
        M, O, stats = random_graph_B(g, n_steps, s, use_numba=use_numba)
        check_same_constraints(g, M, O)
        np.savez_compressed(out_dir / f"rg_{idx:03d}.npz", n=g.n, M=M, O=O)
        for k in COUNTER_NAMES:
            totals[k] = totals.get(k, 0) + stats[k]
        print(f"  graph {idx + 1}/{args.P} done ({time.time() - t0:.0f} s)", end="\r")
    print()

    total_steps = n_steps * args.P
    summary = {
        "dataset": args.name, "model": "B", "P": args.P, "steps_per_graph": n_steps,
        "factor": args.factor, "base_seed": args.seed, "p_M": stats["p_M"],
        "numba": use_numba, "seconds": round(time.time() - t0, 1),
        "fraction_of_steps": {k: v / total_steps for k, v in totals.items()},
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved in {out_dir.relative_to(PROJECT_DIR)}")
    for k, v in summary["fraction_of_steps"].items():
        print(f"  {k:24s} {v:.3f}")


if __name__ == "__main__":
    main()
