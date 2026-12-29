"""Null model (A): random directed graphs with the same in- and out-degree of every node.

Every node keeps its in-degree and its out-degree; nothing else is fixed. In
particular the number of mutual pairs (u <-> v) is NOT kept: model A destroys
reciprocity, model B (null_model_b.py) keeps it.

Markov chain of Berger and Mueller-Hannemann (arXiv:0912.0685), ported from
Eduardo's `directed_move` (branch Eddi-AlgA). At every step:
  1. draw an ordered pair of distinct arcs (a -> b), (c -> d);
  2. if they form a path x -> y -> z with x, y, z distinct and z -> x exists,
     the three arcs form a directed triangle: if it is induced (none of
     y -> x, z -> y, x -> z exists) reverse it, otherwise reject;
  3. otherwise try the directed swap (a -> b, c -> d) -> (a -> d, c -> b),
     rejected if it would create a self-loop or a duplicate arc.
A rejected move leaves the graph unchanged and counts as a step. There is no
merge rule: new mutual pairs may appear and old ones may disappear.

Why B's loop is not reused: B's move in O has no switch to turn the merge rule
off, and its triangle case assumes the triangle is induced (true in O, not in a
general digraph). So this file is the only implementation of model A.

Memory: the arcs are an (m, 2) array and the chain remembers which arcs exist
with a hash table (key x * n + y -> row of the arc), so memory grows with m, not
with n^2: it also runs on soc-Epinions1 and ego-Twitter.

Speed: if numba is installed the loop is compiled (numba.typed.Dict); otherwise
the same code runs in plain Python. Both give exactly the same graph for the
same seed, because all random numbers are drawn outside the loop with numpy
(same scheme as null_model_b.py).

Usage from the Project folder:
    python3 -m src.null_model_a CollegeMsg --P 100 --factor 100 --seed 0
    -> data/random/CollegeMsg/A/rg_000.npz ... rg_099.npz + summary.json

Usage from Python:
    from src.preprocessing import load_processed
    from src.null_model_a import random_graph_A, check_same_constraints_A, ChainA
    g = load_processed("CollegeMsg")
    M, O, stats = random_graph_A(g, n_steps=100 * g.m, seed=0)   # one random graph
    check_same_constraints_A(g, M, O)

    chain = ChainA(g, seed=0)     # a chain that can be paused and continued
    chain.run(g.m); chain.run(g.m)
"""
import argparse
import json
import os
import time

import numpy as np

try:                                    # works both with "python3 -m src.null_model_a"
    from .preprocessing import load_processed, split_mutual_oneway, DATA_DIR, PROJECT_DIR
except ImportError:                     # ... and with "python3 null_model_a.py" from src/
    from preprocessing import load_processed, split_mutual_oneway, DATA_DIR, PROJECT_DIR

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


# Positions in the `counts` array (same names as in null_model_b.py where they apply)
ACC_SWAP = 0       # accepted directed swap
ACC_TRI = 1        # accepted reversal of an induced directed triangle
REJ_SELF = 2       # rejected: the swap would create a self-loop
REJ_DUP = 3        # rejected: a new arc already exists (swap or triangle)
COUNTER_NAMES = ["accepted swap", "accepted triangle",
                 "rejected self-loop", "rejected duplicate"]


# --------------------------------------------------------------------------
# The main loop (plain Python; compiled by numba if available)
# --------------------------------------------------------------------------
# Hash table `pos`: key x * n + y -> row of the arc x -> y in `arcs`.
# Translation from Eduardo's directed_move (same checks, same order):
#   (x, y) in edge_index   ->  x * n + y in pos
#   edge_index[(x, y)]     ->  pos[x * n + y]
#   edges[i]               ->  arcs[i, 0], arcs[i, 1]
# The only change is where the random numbers come from: u1, u2 are drawn in
# advance with numpy instead of random.Random.randrange, so that numba and
# plain Python give the same graph.

def _run_steps_py(arcs, pos, n, u1, u2, counts):
    """Run len(u1) steps of the chain, modifying arcs and pos in place.

    arcs   : (m, 2) int64 array of arcs a -> b
    pos    : hash table, key a * n + b -> row of a -> b in arcs
    u1, u2 : pre-drawn uniform numbers in [0, 1), one pair per step
    """
    m = arcs.shape[0]
    for t in range(u1.shape[0]):
        # ordered pair of distinct arcs: symmetric proposals
        i = int(u1[t] * m)
        j = int(u2[t] * (m - 1))
        if j >= i:
            j += 1
        a = arcs[i, 0]
        b = arcs[i, 1]
        c = arcs[j, 0]
        d = arcs[j, 1]

        if b == c:                       # path a -> b -> d
            x = a
            y = b
            z = d
        elif d == a:                     # path c -> a -> b
            x = c
            y = a
            z = b
        else:
            x = a
            y = a
            z = a

        # Swaps alone cannot reverse a 3-cycle; reversal makes the chain irreducible.
        if x != y and y != z and z != x and (z * n + x) in pos:
            if (y * n + x) in pos or (z * n + y) in pos or (x * n + z) in pos:
                counts[REJ_DUP] += 1     # triangle not induced: stay
                continue
            p1 = pos[x * n + y]
            p2 = pos[y * n + z]
            p3 = pos[z * n + x]
            del pos[x * n + y]
            del pos[y * n + z]
            del pos[z * n + x]
            arcs[p1, 0] = y              # x -> y  becomes  y -> x
            arcs[p1, 1] = x
            pos[y * n + x] = p1
            arcs[p2, 0] = z              # y -> z  becomes  z -> y
            arcs[p2, 1] = y
            pos[z * n + y] = p2
            arcs[p3, 0] = x              # z -> x  becomes  x -> z
            arcs[p3, 1] = z
            pos[x * n + z] = p3
            counts[ACC_TRI] += 1
            continue

        # directed swap: a -> b, c -> d  ->  a -> d, c -> b
        if a == d or c == b:
            counts[REJ_SELF] += 1
            continue
        if (a * n + d) in pos or (c * n + b) in pos:
            counts[REJ_DUP] += 1
            continue
        del pos[a * n + b]
        del pos[c * n + d]
        arcs[i, 1] = d
        pos[a * n + d] = i
        arcs[j, 1] = b
        pos[c * n + b] = j
        counts[ACC_SWAP] += 1


def _build_table_py(arcs, n):
    """Hash table of the arcs (plain Python dict)."""
    return dict(zip((arcs[:, 0] * n + arcs[:, 1]).tolist(), range(len(arcs))))


if HAVE_NUMBA:
    from numba import types
    from numba.typed import Dict

    @njit(cache=True)
    def _build_table_nb(arcs, n):
        """Same as _build_table_py, but a numba dict filled inside numba."""
        pos = Dict.empty(key_type=types.int64, value_type=types.int64)
        for r in range(arcs.shape[0]):
            pos[arcs[r, 0] * n + arcs[r, 1]] = r
        return pos

    _run_steps = njit(cache=True)(_run_steps_py)
else:
    _build_table_nb = _build_table_py
    _run_steps = _run_steps_py


# --------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------
class ChainA:
    """A Markov chain of model A that can be run, paused and continued
    (same interface as ChainB in null_model_b.py).

    chain = ChainA(g, seed=0)
    chain.run(1_000_000)          # 1M steps
    chain.run(1_000_000)          # 1M more steps, continuing from where it stopped
    chain.arcs                    # current random graph, as arcs
    chain.M, chain.O              # the same graph split into mutual pairs / one-way arcs
    chain.stats()                 # what happened so far (accepted / rejected moves)

    g    : DirectedGraph from preprocessing.load_processed
    seed : int or numpy SeedSequence, for reproducibility
    """

    def __init__(self, g, seed, use_numba=True, batch_size=1_000_000):
        self.n = int(g.n)
        self.arcs = np.asarray(g.arcs, dtype=np.int64).copy()
        if len(self.arcs) < 2:
            raise ValueError("a move of model A needs at least two arcs")
        use_numba = use_numba and HAVE_NUMBA
        build = _build_table_nb if use_numba else _build_table_py
        self.pos = build(self.arcs, np.int64(self.n))
        if len(self.pos) != len(self.arcs):
            raise ValueError("the input graph contains duplicate arcs")
        if np.any(self.arcs[:, 0] == self.arcs[:, 1]):
            raise ValueError("the input graph contains self-loops")
        self._run = _run_steps if use_numba else _run_steps_py
        self.use_numba = use_numba
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(len(COUNTER_NAMES), dtype=np.int64)
        self.batch_size = batch_size
        self.steps_done = 0
        self.seconds = 0.0
        self._split = None                     # (steps_done, M, O) cache

    def run(self, n_steps):
        """Run n_steps more steps (rejected moves included)."""
        t0 = time.perf_counter()
        done = 0
        while done < n_steps:                  # random numbers are drawn in batches
            size = min(self.batch_size, n_steps - done)
            u1 = self.rng.random(size)
            u2 = self.rng.random(size)
            self._run(self.arcs, self.pos, np.int64(self.n), u1, u2, self.counts)
            done += size
        self.steps_done += n_steps
        self.seconds += time.perf_counter() - t0
        return self

    def split(self):
        """(M, O) of the current graph: mutual pairs (u < v) and one-way arcs."""
        if self._split is None or self._split[0] != self.steps_done:
            M, O = split_mutual_oneway(self.arcs, self.n)
            self._split = (self.steps_done, M, O)
        return self._split[1], self._split[2]

    @property
    def M(self):
        return self.split()[0]

    @property
    def O(self):
        return self.split()[1]

    def stats(self):
        stats = dict(zip(COUNTER_NAMES, self.counts.tolist()))
        stats["steps"] = int(self.steps_done)
        stats["acceptance rate"] = ((stats["accepted swap"] + stats["accepted triangle"])
                                    / max(self.steps_done, 1))
        stats["seconds"] = round(self.seconds, 3)
        stats["storage"] = "hash"
        return stats


def random_graph_A(g, n_steps, seed, use_numba=True, batch_size=1_000_000):
    """Return (M, O, stats) of one random graph of model A: a fresh chain started
    from graph g and run for n_steps proposed moves (e.g. 100 * g.m).
    M, O are computed from the randomized arcs, in the same format as g.M, g.O."""
    chain = ChainA(g, seed, use_numba=use_numba, batch_size=batch_size)
    chain.run(n_steps)
    M, O = chain.split()
    return M, O, chain.stats()


def arcs_from_split(M, O):
    """Rebuild the list of arcs from M and O (NOT deduplicated, so that duplicates
    can be detected)."""
    return np.vstack([M, M[:, ::-1], O]).astype(np.int64)


def check_same_constraints_A(g, M, O):
    """Raise an error if (M, O) does not satisfy the constraints of model A:
    same in- and out-degree of every node, no self-loops, no duplicate arcs."""
    n = g.n
    arcs = arcs_from_split(M, O)
    assert len(arcs) == g.m, "number of arcs changed"
    assert np.all(M[:, 0] < M[:, 1]), "M not stored as (min, max) / self-loop in M"
    assert np.all(arcs[:, 0] != arcs[:, 1]), "self-loop"
    keys = arcs[:, 0] * n + arcs[:, 1]
    assert len(np.unique(keys)) == len(keys), "duplicate arc"
    same = np.array_equal
    assert same(np.bincount(arcs[:, 0], minlength=n), np.bincount(g.arcs[:, 0], minlength=n)), \
        "out-degrees changed"
    assert same(np.bincount(arcs[:, 1], minlength=n), np.bincount(g.arcs[:, 1], minlength=n)), \
        "in-degrees changed"


# --------------------------------------------------------------------------
# Command line: generate P random graphs and save them (same format as model B)
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate random graphs of null model A.")
    parser.add_argument("name", help="processed dataset, e.g. CollegeMsg")
    parser.add_argument("--P", type=int, default=100, help="number of random graphs")
    parser.add_argument("--factor", type=float, default=100,
                        help="steps per random graph = factor * number of arcs")
    parser.add_argument("--seed", type=int, default=0, help="base seed")
    parser.add_argument("--no-numba", action="store_true", help="force plain Python")
    args = parser.parse_args()

    g = load_processed(args.name)
    n_steps = int(args.factor * g.m)
    out_dir = DATA_DIR / "random" / args.name / "A"
    out_dir.mkdir(parents=True, exist_ok=True)
    use_numba = HAVE_NUMBA and not args.no_numba
    print(f"{args.name}: {args.P} random graphs, {n_steps:,} steps each, "
          f"{'numba' if use_numba else 'plain Python (pip install numba to go faster)'}")

    # one independent seed per random graph: graph i can be regenerated alone
    seeds = np.random.SeedSequence(args.seed).spawn(args.P)
    totals = {}
    mutual = []
    t0 = time.time()
    for idx, s in enumerate(seeds):
        M, O, stats = random_graph_A(g, n_steps, s, use_numba=use_numba)
        check_same_constraints_A(g, M, O)
        np.savez_compressed(
            out_dir / f"rg_{idx:03d}.npz",
            n=g.n,
            M=M,
            O=O,
            model="A",
            seed=args.seed,
            P=args.P,
            factor=args.factor,
        )
        for k in COUNTER_NAMES:
            totals[k] = totals.get(k, 0) + stats[k]
        mutual.append(len(M))
        print(f"  graph {idx + 1}/{args.P} done ({time.time() - t0:.0f} s)", end="\r")
    print()

    total_steps = n_steps * args.P
    fractions = {k: v / total_steps for k, v in totals.items()}
    summary = {
        "dataset": args.name, "model": "A", "P": args.P, "steps_per_graph": n_steps,
        "factor": args.factor, "base_seed": args.seed, "seed": args.seed, "storage": "hash",
        "numba": use_numba, "seconds": round(time.time() - t0, 1),
        "seconds_per_random_graph": (time.time() - t0) / max(args.P, 1),
        "fraction_of_steps": fractions,
        "acceptance_rate": fractions["accepted swap"] + fractions["accepted triangle"],
        "accepted_fraction": fractions["accepted swap"] + fractions["accepted triangle"],
        "rejected_fraction_per_reason": {
            key: value for key, value in fractions.items() if key.startswith("rejected")
        },
        "mutual_pairs": {"real": int(len(g.M)), "random_mean": float(np.mean(mutual))},
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved in {out_dir.relative_to(PROJECT_DIR)}")
    for k, v in fractions.items():
        print(f"  {k:24s} {v:.3f}")
    print(f"  {'acceptance rate':24s} {summary['acceptance_rate']:.3f}")
    print(f"  mutual pairs: real {len(g.M):,}, random mean {np.mean(mutual):,.1f}")


if __name__ == "__main__":
    main()
