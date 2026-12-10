# LFN Project

## Setup

Use Python 3.10 or later. From the project root, create and activate a virtual
environment, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Numba is optional and accelerates the null-model samplers:

```powershell
python -m pip install numba
```

Place each raw SNAP edge list in `data/<name>.gz` (for example,
`data/CollegeMsg.gz`). The pipeline preprocesses it on the first run.

## Reproduce the midterm

The runner downloads the three SNAP inputs when they are not already present,
then executes preprocessing (M1), convergence (M2), z-score stability (M3),
the two-null-model comparison (M4), ESU/RAND-ESU counting (M5), and the report
generator in that order. Activate the project environment first.

```bash
bash scripts/run_midterm.sh
bash scripts/run_midterm.sh --factor 100 --force
```

On Windows PowerShell:

```powershell
.\scripts\run_midterm.ps1
.\scripts\run_midterm.ps1 -Factor 100 -Force
```

`--factor` / `-Factor` defaults to 100 and controls M4 and the report's selected
stability checkpoint. Existing experiment outputs are reused unless forced.
The report assets are written to `results/summary/`.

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

Memory: `storage="auto"` uses dense matrices for graphs with at most 15,000 nodes
and hash tables for larger graphs, so model B also supports soc-Epinions1 and
ego-Twitter. Use `--storage hash` to select the sparse representation explicitly.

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
python3 -m src.convergence CollegeMsg --model A             # null model A instead of B
```
Arguments: `--model A|B` (default `B`) chooses the null model.
Output in `results/<name>/<model>/`: `convergence.csv`, `convergence.png`
(one panel per triad, counts vs steps/|E|), and a printed table with the
convergence point of every triad and the fraction of accepted/rejected moves.

### 5. `zscore_stability.py` (experiment E2, part 2)
Do the z-scores depend on the number of steps? For each k (multiples of |E|),
generates P random graphs with k steps and computes the z-score of every triad.
```bash
python3 -m src.zscore_stability CollegeMsg                  # P = 100, k = 10, 50, 100, 300, 1000 x |E|
python3 -m src.zscore_stability CollegeMsg --P 100 --factors 10,100,1000
python3 -m src.zscore_stability CollegeMsg --model A        # null model A instead of B
```
Arguments: `--model A|B` (default `B`) chooses the null model.
Output in `results/<name>/<model>/`: `zscore_stability.csv` (z-score and
motif / anti-motif for every k and triad), `zscore_stability.png` (z vs k),
`zscore_stability_counts.npz` (the census of every random graph, reusable for RQ1).
Needs numba: about 3 billion steps for CollegeMsg with the default settings.

### 6. `null_model_a.py`
Generates random graphs of **null model A**: every node keeps its in-degree and its
out-degree, and nothing else (the number of mutual pairs is NOT kept). Markov chain of
Berger--Müller-Hannemann, ported from Eduardo's `directed_move` (branch `Eddi-AlgA`):
at each step draw an ordered pair of distinct arcs; if they form a path x→y→z closed by
z→x, reverse the triangle when it is induced (none of y→x, z→y, x→z exists); otherwise
try the directed swap (a→b, c→d) → (a→d, c→b), rejected on a self-loop or a duplicate
arc. Rejected moves leave the graph unchanged. No merge rule.

Example of execution (from the `Project` folder, after preprocessing the dataset):
```bash
python3 -m src.null_model_a CollegeMsg --P 100 --factor 100 --seed 0
```

Arguments:
```bash
--P 100          # number of random graphs
--factor 100     # steps per random graph = factor * number of arcs
--seed 0         # base seed: graph i always gets the same random numbers
--no-numba       # force plain Python
```

Output, in `data/random/<name>/A/` (same format as model B):
* `rg_000.npz`, `rg_001.npz`, ...: one random graph each, with arrays `n`, `M`, `O`;
* `summary.json`: settings, running time, fraction of steps accepted / rejected for each
  reason, acceptance rate, mutual pairs of the real graph vs mean of the random graphs.

On CollegeMsg about 84% of the moves are accepted, and the random graphs have about
620 mutual pairs instead of 6,458: model A destroys reciprocity.

Speed: with numba ~0.5 s per random graph of CollegeMsg (100|E| steps); numba and
plain Python give exactly the same graphs for the same seed.

Memory: arcs in an (m, 2) array plus a hash table, so memory grows with the number of
arcs, not with n²: it also runs on soc-Epinions1 and ego-Twitter (~0.7 GB).

From Python:
```python
from src.null_model_a import random_graph_A, check_same_constraints_A, ChainA
M, O, stats = random_graph_A(g, n_steps=100 * g.m, seed=0)
check_same_constraints_A(g, M, O)   # raises an error if a degree changed, or self-loop / duplicate
```

### 7. `motif_counting.py` (RQ3: exact vs approximate counting)
Counts the 13 connected triads with **ESU** (exact) and **RAND-ESU** (sampled), using
igraph's `motifs_randesu`. RAND-ESU cuts each branch of the search tree at level d with
probability `c_d` and divides the counts by `(1-c1)(1-c2)(1-c3)`, so its values are
estimates of the true counts (Marco's `p = (1, 1, 0.5)` is `--cut-prob 0,0,0.5`).
The igraph isoclass → MAN name mapping is built in code, by running `triad_census` on
the graph of every isoclass. Both functions return 16 values in the order of
`TRIAD_NAMES`; `003`, `012`, `102` (not connected) are `NaN`.
```bash
python3 -m src.motif_counting CollegeMsg --method esu
python3 -m src.motif_counting CollegeMsg --method randesu --cut-prob 0,0,0.5 --seed 0
```
Output: `results/<name>/counting/<method>.json` (counts, settings, running time).
```python
from src.motif_counting import count_triads_esu, count_triads_randesu
exact = count_triads_esu(g)
approx = count_triads_randesu(g, cut_prob=[0, 0, 0.5], seed=0)
```

### 8. `pipeline.py` (RQ1 / RQ2)
Real triad census vs the null models, in one command: preprocesses the dataset if the
`.npz` is missing, generates P random graphs per model (or reuses the ones in
`data/random/<name>/<model>/` made with the same factor and seed), computes the census,
the z-scores and the significance profile, and prints the models side by side.
Orchestration only: the algorithms are those of the files above.
```bash
python3 -m src.pipeline CollegeMsg --models A,B --P 100 --factor 100 --seed 0
```

Arguments:
```bash
--models A,B     # null models to use: A, B or A,B
--P 100          # random graphs per model
--factor 100     # steps per random graph = factor * number of arcs
--seed 0         # base seed
--no-numba       # force plain Python
```

Output in `results/<name>/<model>/`:
* `zscores.csv`: one row per triad: `triad, real, mean, std, z, SP, class`
  (`SP` = significance profile, connected triads only; `class` = motif if z > 2,
  anti-motif if z < -2, `-` otherwise, `not connected` for 003/012/102);
* `census.npz`: census of the real graph and of every random graph;
* `pipeline.json`: settings, acceptance rate, mutual pairs real vs random.

Model B automatically switches to hash tables for large graphs, so
`--models B` also supports soc-Epinions1 and ego-Twitter.

## Tests
```bash
python -m pytest Tests/test_null_model_b_storage.py
python3 Tests/test_null_model_b.py          # constraints, numba == Python, uniformity on a 6-node graph (~10 min without numba)
python3 Tests/test_null_model_b.py --full   # also the 7-node graph (slow without numba)
python3 Tests/test_triads.py                # igraph triad census vs brute force and networkx
python3 Tests/test_null_model_a.py          # degrees, 3-cycle reversal, uniformity on a 4-node graph, numba == Python
python3 Tests/test_motif_counting.py        # isoclass mapping, ESU == triad census (CollegeMsg), RAND-ESU unbiased
```

## Use of AI tools
Integration of null model A, motif counting and the pipeline (branch `integration`):
done with Claude (Anthropic) from prompts by Eduardo, and checked with the tests in `Tests/`.
