# What Kind of Relationship Is This?

Testing classic triad theories (reciprocity, triadic closure, hierarchy) on five online
networks. Project for the course *Learning from Networks* (University of Padova, 2026/27)
by Marco Bruno, Eduardo Pane and Stefano Zanon.

We count the 13 connected directed triads of each network and compare them with random
graphs from two null models:

* **Model A** keeps the in- and out-degree of every node.
* **Model B** also keeps the mutual pairs of every node, so it preserves reciprocity.

## Setup

Python 3.10 or later. Run everything from this folder.

```bash
pip install -r requirements.txt
python3 -m src.datasets          # downloads the networks from SNAP and preprocesses them
python3 -m pytest                # tests (add --runslow for the two large networks)
```

## Experiments

```bash
python3 -m experiments.random_graphs     # the long one: 100 random graphs per network and model
python3 -m experiments.convergence       # how many steps the chains need (under an hour)
python3 -m experiments.counting          # time and error of ESU and RAND-ESU; run it alone
python3 -m experiments.zscores           # z-scores, profiles, correlations (seconds)
python3 -m experiments.figures           # figures and tables of the final report (seconds)
python3 -m experiments.collegemsg        # why CollegeMsg is different (hours, for ego-Twitter)
```

`bash run_all.sh` runs all of them in this order.

The first two use 5 cores by default (`--workers`). `random_graphs` takes hours, but it can
be stopped with Ctrl-C: the same command continues from where it was. Everything is seeded, so the results can be
reproduced exactly.

## Code

| File | What it does |
|---|---|
| `src/datasets.py` | the five networks; download |
| `src/preprocessing.py` | from a SNAP edge list to a simple digraph, split into mutual pairs `M` and one-way arcs `O` |
| `src/triads.py` | triad census with several backends, z-scores, significance profile |
| `src/fast_census.py` | our exact census: lists only the triangles, gets the open triads from the degrees |
| `src/motif_counting.py` | ESU and RAND-ESU, with igraph |
| `src/null_model_a.py` | null model A: the Markov chain of Berger and Müller-Hannemann |
| `src/null_model_b.py` | null model B: undirected swaps in `M`, the chain of model A in `O` |
| `experiments/random_graphs.py` | generates the random graphs and counts their triads |
| `experiments/convergence.py` | follows a few chains and counts the triads after 0.5, 1, ..., 100 times \|E\| steps |
| `experiments/counting.py` | exact and approximate counting on the real networks: time and error |
| `experiments/zscores.py` | from the counts of the random graphs to the results of RQ1, RQ2 and RQ3 |
| `experiments/collegemsg.py` | why CollegeMsg has the opposite profile: networks without their hubs, clustering of the original paper |
| `experiments/figures.py` | writes the figures and tables in `Reports/FinalReport/generated/` |

The tests check the triad census against brute force, igraph and NetworkX, and the null
models on very small graphs: there all the valid graphs can be listed, and the chains must
return each of them equally often.

## Results

In `results/`: `random_graphs/<network>_<model>.csv` has one row per graph (the first one is
the real network), and `zscores.csv`, `correlations.csv`, `rand_esu.csv` and `moves.csv` are
computed from them. `convergence/`, `collegemsg/` and `counting.csv` are written by the
experiments with the same names.

## Use of AI tools

The code was written with AI assistants (Claude, Gemini, Copilot), and checked with the
tests in `Tests/`. The details are in the last page of the reports.
