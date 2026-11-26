# LFN Project

## Scripts description
### 1. `preprocessing.py`
Example of execution:
```bash
python3 preprocessing.py CollegeMsg
```

Arguments:
```bash
python3 preprocessing.py name                       #name of dataset in folder data/<name>.gz
python3 preprocessing.py -h                         #help
python3 preprocessing.py --input path/to/file.gz    #if dataset is not in data folder
```

**Processed `.npz` files contain:**

| Name | What it is | CollegeMsg |
|---|---|---|
| `n` | number of nodes | 1899 |
| `arcs` | every arc u → v, one per row (2 columns), already cleaned (no self-loops, no duplicates) | 20,296 rows, e.g. `[0, 1]`, `[0, 2]` |
| `M` | mutual pairs, one row each, smaller id first | 6,458 rows, e.g. `[0, 2]` means 0 ⇄ 2 |
| `O` | one-way arcs | 7,380 rows, e.g. `[0, 1]` means 0 → 1 only |
| `node_labels` | the original SNAP id of each new node number | `node_labels[0] = 1`: new node 0 is SNAP's node 1 |

`arcs` is the full graph; `M` + `O` are the same graph split in two
(`2|M| + |O| = |arcs|`).

To load a processed file:
```python
from src.preprocessing import load_processed
g = load_processed("CollegeMsg")
print(g.n, len(g.M), len(g.O))   # 1899 6458 7380
```

### 2. `null_model_b.py`
Generates random graphs of **null model B**: every node keeps its number of
mutual partners and its one-way in/out degrees (same degrees and same
reciprocity as the real graph). The graph is split into M (mutual pairs) and O
(one-way arcs); at each step, with probability `p_M = |M| / (|M| + |O|)` we try an
undirected swap in M (algorithm seen in class), otherwise a Berger--Müller-Hannemann
move in O (directed swap or reorientation of a directed triangle). Moves that would
create a self-loop, a duplicate, or link an already linked pair (merge rule) are
rejected and the graph stays the same.

Example of execution (from the `Project` folder, after preprocessing the dataset):
```bash
python3 -m src.null_model_b CollegeMsg --P 100 --factor 100 --seed 0
```

Arguments:
```bash
--P 100          # number of random graphs
--factor 100     # steps per random graph = factor * number of arcs (100|E| as in class)
--seed 0         # base seed: graph i always gets the same random numbers
--no-numba       # force plain Python
```

Output, in `data/random/<name>/B/`:
* `rg_000.npz`, `rg_001.npz`, ...: one random graph each, with arrays `n`, `M`, `O`
  (same format as the processed files);
* `summary.json`: settings, running time, and the fraction of steps that were
  accepted / rejected for each reason (needed for experiment E2).

Speed: `pip install numba` makes it ~50-100x faster; without numba the same code
runs in plain Python (about 8 µs per step, ~15 s per random graph of CollegeMsg).
Both give exactly the same graphs for the same seed.

Memory: it uses two n x n matrices, so it works for CollegeMsg, email-Eu-core and
wiki-Vote, but not for soc-Epinions1 and ego-Twitter (they need another data structure).

From Python:
```python
from src.preprocessing import load_processed
from src.null_model_b import random_graph_B, check_same_constraints
g = load_processed("CollegeMsg")
M, O, stats = random_graph_B(g, n_steps=100 * g.m, seed=0)
check_same_constraints(g, M, O)   # raises an error if a constraint is violated
```

### 3. `triads.py`
Triad census: for every group of 3 nodes, which of the 16 possible directed
patterns it forms (MAN code of Holland and Leinhardt: number of **M**utual,
**A**symmetric and **N**ull pairs). The 13 connected patterns are our motifs.
Uses igraph's `triad_census()` (`pip install python-igraph`); a brute-force
version and networkx are used only to check it in the tests. It also contains
`z_scores` and `significance_profile`.

| Pattern | Meaning (nodes A, B, C) | Pattern | Meaning |
|---|---|---|---|
| `003` | no links (not connected) | `030C` | A<-B<-C, A->C (cycle) |
| `012` | A->B (not connected) | `201` | A<->B<->C |
| `102` | A<->B (not connected) | `120D` | A<-B->C, A<->C |
| `021D` | A<-B->C (out-star) | `120U` | A->B<-C, A<->C |
| `021U` | A->B<-C (in-star) | `120C` | A->B->C, A<->C |
| `021C` | A->B->C (chain) | `210` | A->B<->C, A<->C |
| `111D` | A<->B<-C | `300` | all three pairs mutual |
| `111U` | A<->B->C | | |
| `030T` | A->B<-C, A->C (transitive) | | |

```python
from src.triads import census_of_split, triad_census, TRIAD_NAMES
real = triad_census(g.n, g.arcs)            # array of 16 counts, order of TRIAD_NAMES
rand = census_of_split(g.n, M, O)           # same, for a random graph given as M, O
```

### 4. `convergence.py` (experiment E2, part 1)
How many steps does the chain need? Runs several chains from the real graph and
computes the triad census at increasing numbers of steps (checkpoints). The
"random level" of each triad is mean ± 3 std of the counts at the last two
checkpoints; a triad has converged once every chain stays inside it.
```bash
python3 -m src.convergence CollegeMsg                       # 5 chains, checkpoints 0.1 ... 1000 x |E|
python3 -m src.convergence CollegeMsg --chains 5 --checkpoints 0.1,1,10,100,1000
```
Output in `results/<name>/B/`: `convergence.csv`, `convergence.png`
(one panel per triad, counts vs steps/|E|), and a printed table with the
convergence point of every triad and the fraction of accepted/rejected moves.

### 5. `zscore_stability.py` (experiment E2, part 2)
Do the z-scores depend on the number of steps? For each k (multiples of |E|),
generates P random graphs with k steps and computes the z-score of every triad.
```bash
python3 -m src.zscore_stability CollegeMsg                  # P = 100, k = 10, 50, 100, 300, 1000 x |E|
python3 -m src.zscore_stability CollegeMsg --P 100 --factors 10,100,1000
```
Output in `results/<name>/B/`: `zscore_stability.csv` (z-score and
motif / anti-motif for every k and triad), `zscore_stability.png` (z vs k),
`zscore_stability_counts.npz` (the census of every random graph, reusable for RQ1).
Needs numba: about 3 billion steps for CollegeMsg with the default settings.

## Tests
```bash
python3 Tests/test_null_model_b.py          # constraints, numba == Python, uniformity on a 6-node graph (~10 min without numba)
python3 Tests/test_null_model_b.py --full   # also the 7-node graph (slow without numba)
python3 Tests/test_triads.py                # igraph triad census vs brute force and networkx
```
