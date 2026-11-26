# Directed network motifs

This project compares the directed triad census of SNAP networks with random
null models. It investigates RQ1 social theories, RQ2 the kind of relationship,
and RQ3 exact versus approximate counting.

## Repo layout

```text
.
├── .gitignore                        # Local caches, data and check outputs
├── README.md                         # Project and usage guide
├── pyproject.toml                    # Pytest import path and slow marker
├── requirements.txt                  # Pinned Python dependencies
├── Proposal/                         # Project proposal and references
├── data/
│   └── CollegeMsg.txt.gz             # Downloaded SNAP edge list
├── results/
│   ├── model_a/collegemsg/           # Default experiment outputs
│   ├── _baseline/                    # Optional before-cleanup outputs
│   └── _check/                       # Optional after-cleanup outputs
├── scripts/
│   └── run_model_a_collegemsg.py     # CollegeMsg model A experiment
├── src/
│   ├── data_loading.py               # CollegeMsg loader
│   ├── triads.py                     # MAN triad labels
│   └── null_models/
│       └── model_a.py                # Degree-preserving MCMC sampler
└── Tests/
    ├── conftest.py                   # Shared graph fixture and helpers
    ├── test_data_loading.py          # Plain and gzip loader tests
    ├── test_model_a.py               # Sampler invariants and uniformity tests
    └── uniformity_test/              # Existing independent sampler experiments
```

## Setup

Use Python 3.10 or later and install the pinned packages from the project root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

Download `CollegeMsg.txt.gz` from
[SNAP CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html) into `data/`.
The loader removes self-loops and repeated arcs and ignores timestamps.

## Running tests

```sh
pytest -m "not slow"  # Fast tests
pytest -q             # Full suite, including the statistical uniformity test
```

## Running the model A experiment

From the project root:

```sh
python scripts/run_model_a_collegemsg.py --P 20
```

| Argument | Default | Meaning |
|---|---|---|
| `--data` | `data/CollegeMsg.txt.gz` | Input edge list, plain or gzip |
| `--P` | `20` | Number of independent random graphs |
| `--swaps-factor` | `100` | Proposals per edge, including rejections |
| `--seed` | `0` | Convergence seed; random-graph seeds are seed+1 through seed+P |
| `--workers` | `1` | Worker processes for random graphs |
| `--track-every-factor` | `1` | Record convergence every factor × m proposals |
| `--out` | `results/model_a/collegemsg` | Output directory |

CollegeMsg takes approximately 2 seconds per random graph on Eduardo's machine;
the convergence chain and plotting take additional time. Timings vary by machine.

## Outputs

The default directory is `results/model_a/collegemsg/`. Each set of 16 triad
columns uses MAN labels in igraph order. Standard deviations use sample `ddof=1`
when P > 1; z-scores are undefined when the standard deviation is zero.

| File | Columns / content |
|---|---|
| `real_triads.csv` | One row with the 16 real triad counts |
| `random_triads.csv` | `seed`, followed by the 16 triad counts |
| `convergence.csv` | `step`, `steps_over_m`, followed by the 16 triad counts |
| `convergence.png` | Connected-triad count / real count versus steps / m |
| `stats.csv` | `seed`, `swap`, `triangle`, `reject_selfloop`, `reject_multiedge`, `reject_extra`, `acceptance_rate`, `elapsed_seconds`, `mutual_pairs` |
| `summary.csv` | `n`, `m`, `P`, `real_mutual_pairs`, `mean_random_mutual_pairs`, `mean_seconds_per_random_graph`, `estimated_seconds_for_P_100`, `mean_acceptance_rate` |

The figure's ratio is undefined for a triad whose real count is zero.
Elapsed time in `stats.csv` includes sampling, degree checking and census.

## Null model A

- Each chain starts from the original simple directed graph.
- Ordered edge proposals swap destinations or reverse an induced directed triangle.
- Rejections leave the state unchanged; self-loops and duplicate arcs are forbidden.
- Every node's in-degree and out-degree are preserved; mutual-pair counts are not.
- Triangle reversal permits transitions that swaps alone cannot make
  ([Berger & Müller-Hannemann, 2009](https://arxiv.org/abs/0912.0685)).

For model B, reuse `directed_move` with an `extra_reject(u, v)` predicate. For a
merge rule, reject when either direction is already present in directed-edge
sets `M` or `O`; see the function docstring for an example. The caller must
maintain any model-B-specific invariants and data structures.

## Status and ownership

| Work | Owner | Status |
|---|---|---|
| Model A | Eduardo | done |
| Model B | Stefano | TBD |
| ESU/RAND-ESU | Marco | TBD |

## Use of AI tools

Model A code, its tests and the experiment script were written with GitHub Copilot from prompts by Eduardo, and checked with the tests in Tests/.
