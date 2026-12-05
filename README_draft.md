# Directed network motifs — Learning from Networks project

**DRAFT for the integration meeting.** This file proposes how to put together the
three parts written so far (null model A, null model B, ESU / RAND-ESU) behind a
small common interface. Nothing here is final: we discuss it, change it, and then
it becomes the real `README.md`.

We compare the directed triad census of five SNAP networks with random null
models: RQ1 (which triads are motifs, and do they match reciprocity, triadic
closure and hierarchy?), RQ2 (do networks with the same kind of relationship have
similar significance profiles?), RQ3 (exact vs approximate counting: ESU vs
RAND-ESU).

---

## 1. Current state

| Part | Owner | Where it is now | Data structure | Status |
|---|---|---|---|---|
| Preprocessing (all datasets) | Stefano | `ste`: `src/preprocessing.py` | numpy arrays, `.npz` | done, 5 datasets |
| Null model A | Eduardo | `Eddi-AlgA`: `src/null_models/model_a.py` | list of tuples + dict | done, tested (pytest) |
| Null model B | Stefano | `ste`: `src/null_model_b.py` | numpy + numba | done, tested |
| Triad census, z-scores | Stefano / Eduardo | `ste`: `src/triads.py`; `Eddi-AlgA`: `src/triads.py` (labels only) | numpy / igraph | two versions, same order |
| ESU / RAND-ESU | Marco | `bruno`: `esu.py` (repo root) | dicts of sets | done for 3 triads (030T, 030C, 300) |
| E2 experiments | Stefano | `ste`: `src/convergence.py`, `src/zscore_stability.py` | — | model B only |

Main problems: three different data loaders, two `triads.py`, three READMEs,
code in Italian and English, two test styles (pytest and plain scripts), and
experiment scripts that only work with one model.

---

## 2. Proposed repository layout

```text
.
├── README.md                  # this file, once agreed
├── requirements.txt           # pinned versions (Eduardo's + numba + networkx)
├── pyproject.toml             # pytest settings
├── data/                      # NOT in git (raw .gz and processed .npz)
├── results/<dataset>/<model>/ # small CSV / PNG outputs, in git
├── src/
│   ├── data.py                # loading + preprocessing (from Stefano's preprocessing.py)
│   ├── triads.py              # TRIAD_NAMES, triad census, classify a triple, z-scores, profiles
│   ├── null_models/
│   │   ├── __init__.py        # random_graph(g, model, ...): the common entry point
│   │   ├── model_a.py         # Eduardo
│   │   └── model_b.py         # Stefano
│   └── counting/
│       ├── __init__.py        # count_triads(...): the common entry point
│       └── esu.py             # Marco
├── scripts/                   # one script per experiment, all with --dataset and --model
│   ├── preprocess.py
│   ├── convergence.py         # E2, part 1
│   ├── zscore_stability.py    # E2, part 2
│   ├── motifs.py              # RQ1 / RQ2: z-scores and significance profiles
│   └── esu_vs_randesu.py      # RQ3
└── Tests/                     # pytest
```

Each person **moves** their code into this layout and wraps it behind the common
functions of section 3. Nobody needs to rewrite their internals.

---

## 3. The common interface (the "contract")

Everything that crosses from one part to another goes through these functions.
Inside your own module you can use any data structure you like.

### 3.1 Graphs — `src/data.py`

```python
g = load_processed(name)      # e.g. "CollegeMsg"; run scripts/preprocess.py first
g.n                           # number of nodes, labelled 0 .. n-1
g.arcs                        # np.ndarray (m, 2) int64: arcs u -> v, sorted,
                              #   no self-loops, no duplicates
g.M, g.O                      # mutual pairs (u < v) and one-way arcs (used by model B)
g.node_labels                 # original SNAP id of each node

# helpers, so that everyone can keep their internal structures:
g.edge_list()                 # list[tuple[int, int]]          (model A)
g.successors(), g.neighbors() # dict[int, set[int]]           (ESU)
```

**Everyone loads data only through `load_processed`**, so that all parts use the
same cleaning and the same node numbering (otherwise results are not comparable).

### 3.2 Null models — `src/null_models/__init__.py`

```python
arcs, stats = random_graph(g, model, n_steps, seed)
```
* `model`: `"A"` (same in/out degrees) or `"B"` (also same mutual pairs);
* `n_steps`: proposed moves, rejected ones included (default in scripts: `100 * g.m`);
* `seed`: int or `numpy.random.SeedSequence`;
* returns `arcs` as in 3.1 (np.ndarray (m, 2)) and a dict `stats` with at least
  `steps`, `accepted`, `rejected` (model-specific extra keys are allowed,
  e.g. `rejected_merge_rule` for model B).

### 3.3 Counting — `src/counting/__init__.py`

```python
counts = count_triads(n, arcs, method="igraph", prob=None, seed=None)
```
* `method`: `"igraph"` (exact triad census), `"esu"` (Marco, exact),
  `"randesu"` (Marco, sampled, with `prob = (p1, p2, p3)`);
* returns `np.ndarray` of shape (16,), in the order of `TRIAD_NAMES`;
  RAND-ESU values are already **rescaled** (divided by p1·p2·p3);
* ESU / RAND-ESU only see connected triples: the three unconnected classes
  (`003`, `012`, `102`) are `NaN`.

To count all 13 connected triads (not only 030T, 030C, 300), ESU can classify
each triple with a function `triads.classify_triple(arcs_of_the_triple)`. It does
not exist yet as a public function, but Stefano's `triads.py` already contains
the classifier used by its brute-force census (tested against igraph and
networkx): it only needs to be exposed.

### 3.4 Statistics — `src/triads.py`

```python
TRIAD_NAMES, CONNECTED                       # the 16 names in igraph order, and the 13 connected ones
z, mean, std = z_scores(real, random_counts) # random_counts: (P, 16); z = NaN if std = 0
sp = significance_profile(z)                 # Milo et al. 2004, connected triads only
```

---

## 4. Conventions

* **Language**: code, comments, READMEs and results in English (the report is in English).
* **Seeds**: `numpy.random.SeedSequence(base_seed).spawn(P)`, one child per random
  graph, so any graph can be regenerated alone; save `base_seed` in the results.
* **Steps**: always "proposed moves including rejections", written as a multiple of `m`.
* **Z-score threshold**: motif if z > 2, anti-motif if z < −2.
* **Results**: `results/<dataset>/<model>/<experiment>.csv` (+ `.png`), with the
  settings (P, factor, seed, method) in a `summary.json` next to them.

---

## 5. Tests (pytest)

Run before every merge:
```bash
pytest -m "not slow"     # fast tests
pytest                   # everything, including the statistical uniformity tests
```

Every part keeps at least these tests:

| Part | Required tests |
|---|---|
| `data.py` | CollegeMsg has 1,899 nodes and 20,296 arcs; `2|M| + |O| = m`; no self-loops / duplicates |
| model A | in/out degrees preserved; simple graph; uniformity on small graphs (slow) |
| model B | mutual and one-way degrees preserved; numba == Python; uniformity on small graphs (slow) |
| counting | igraph == brute force; ESU == igraph census on CollegeMsg and random graphs; mean of many RAND-ESU runs ≈ exact counts (slow) |
| null models + counting | the same `random_graph` / `count_triads` calls work for A and B and for every method |

Stefano's plain test scripts (`Tests/test_null_model_b.py`, `Tests/test_triads.py`)
are converted to pytest functions.

---

## 6. Git workflow

* `main` = integrated code that passes all tests.
* One branch per piece of work; merge into `main` with a **pull request reviewed by
  one teammate** (the review is also how we all learn each other's code).
* Never commit `data/` or LaTeX build files (`*.aux`, `*.log`, `*.synctex.gz`, ...);
  add them to `.gitignore`. Data committed by mistake: `git rm -r --cached data/`.
* Merge order: (1) `requirements.txt`, `pyproject.toml`, `data.py`, `triads.py`;
  (2) model B; (3) model A; (4) counting; (5) generalized scripts. Run all tests
  after each merge.

---

## 7. Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt   # numpy, numba, python-igraph, networkx, matplotlib, pytest, ...
python scripts/preprocess.py CollegeMsg     # repeat for the other datasets
pytest -m "not slow"
```

---

## 8. Open questions for the meeting

1. RQ3: do we compare **Marco's ESU / RAND-ESU** with the exact counts, igraph's
   `motifs_randesu`, or both? (The midterm paragraph on igraph must match the choice.)
2. ESU for all 13 connected triads, or only 030T, 030C, 300?
3. Model A is pure Python (~2 s per CollegeMsg graph): fine for the small networks;
   do we need numba for soc-Epinions1 and ego-Twitter?
4. Model B (and model A?) need a version without n × n matrices for soc-Epinions1
   and ego-Twitter: who does it?
5. Who integrates what this week, and by when (midterm deadline December 11)?

---

## Use of AI tools

Model A code, tests and experiment script: written with GitHub Copilot from
prompts by Eduardo. Model B, preprocessing, triad census, E2 scripts and tests:
written with Claude from design choices discussed by Stefano. ESU / RAND-ESU:
*to be filled in by Marco*. All code is checked with the tests in `Tests/`.
