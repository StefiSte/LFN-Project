# ESU and RAND-ESU on SNAP datasets

Counting of 3 types of directed triads (030T, 030C, 300) with **ESU** (exact) and
**RAND-ESU** (approximate), on a dataset of your choice, from a single interactive script.

## Structure

```
LFN-Project/
├── esu_randesu.py   single script (ESU, RAND-ESU or both)
├── dataset/         SNAP files (.txt or .txt.gz)
├── results/         created when you choose to save
├── Proposal/
└── Tests/
```

Datasets expected in `dataset/` (SNAP file name, also compressed as `.gz`):

| dataset | file |
|---|---|
| CollegeMsg | CollegeMsg.txt |
| email-Eu-core | email-Eu-core.txt |
| wiki-Vote | Wiki-Vote.txt |
| soc-Epinions1 | soc-Epinions1.txt |
| ego-Twitter | twitter_combined.txt |

If a file is missing, the script marks it as `[MISSING]` and shows the SNAP page to download it from.

## Usage

```bash
pip install python-igraph     # recommended (ESU check and fast RAND-ESU in C)
python esu_randesu.py
```

The script asks, in order:

1. the dataset;
2. the algorithm: ESU, RAND-ESU or both;
3. for RAND-ESU only: the probabilities p1, p2, p3 (more triples can be added) and the
   number of iterations (runs) for each triple; if only RAND-ESU is chosen, whether to use
   the already known exact counts instead of re-running ESU;
4. whether to save the results.

If you save, `results/<dataset>_<algorithm>_<date-time>/` is created with:

- `results.txt`: identical to what is printed in the terminal;
- for ESU: `triad_counts.csv`, `igraph_comparison.csv`;
- for RAND-ESU: `esu_exact.csv`, `randesu_summary.csv`, `randesu_runs.csv`.

Ctrl+C interrupts the run: if you chose to save, the partial results are saved.

## Implementations

- **ESU**: pure Python (as in `scripts_ESU`), with progress every 10 s and a final check
  with igraph `triad_census`.
- **RAND-ESU**: igraph `motifs_randesu` with `cut_prob = 1 - p` (as in `rand_esu_snap.py`),
  count divided by p1·p2·p3. The exact reference for errors and speedup is
  igraph's ESU, so that the times are comparable. If igraph is not installed, the
  pure Python version from `esu.py` is used.
- Run seeds start at 1 and increase by 1 at each run, as before: with the triple
  (1, 1, 0.5) and 50 runs you get the same numbers as the results saved in the archive.
