# Uniformity test for the random-graph samplers

This folder checks that the two random-graph models of the project produce
**uniformly random** graphs, on graphs small enough that every possible answer
can be listed by brute force.

## Files

| File | What it does |
|---|---|
| `samplers.py` | The two samplers. **Model A**: directed graphs with the same in/out degree of every node, using the Markov chain of Berger and Müller-Hannemann (arXiv:0912.0685): draw two arcs; if they form a path a→b→d closed by d→a, reorient the (induced) triangle, otherwise try the swap; invalid moves leave the graph unchanged. **Model B**: also keeps the mutual pairs: the graph is split into an undirected graph M of mutual pairs and a directed graph O of one-way links; at each step, with probability 1/2 an undirected swap in M (as in class), otherwise a Model A move in O, always with the merge rule. These are the samplers to reuse in the project. |
| `enumerate_graphs.py` | Lists **all** graphs a sampler is allowed to return (brute force, only for 6–7 nodes). |
| `uniformity_test.py` | Runs the samplers, counts how often each allowed graph comes out, and tests whether the counts are uniform. |

Only the Python standard library is needed. If `matplotlib` is installed, a bar
plot is also saved for each test.

## How to run

```
python3 uniformity_test.py --quick   # about 1 minute
python3 uniformity_test.py           # full run, about 5-10 minutes
```

Results are printed and saved in `results/`:
`testN_counts.csv` (how many times each allowed graph was sampled) and
`testN_counts.png` (bar plot, with the uniform level as a dashed line).
The folder already contains the results of one full run
(`results/full_run_output.txt`): all six tests behaved as expected.

## What the test does

For each small test graph:

1. **Enumerate** all graphs the sampler may return: same in/out degrees
   (model A), or same mutual-pair and one-way degrees (model B).
2. **Sample**: after a burn-in, record the current graph every `thin` steps.
3. **Check**:
   * every allowed graph is reached (`never reached = 0`), and nothing outside
     the allowed set appears;
   * the counts are compatible with the uniform distribution: chi-square
     goodness-of-fit test, uniform if `p-value > 0.001` (strict level because
     several tests are run).

## The six tests

| Test | Expected result | Why |
|---|---|---|
| 3-cycle, A, swaps only | **not uniform** | a directed triangle can never be reversed by swaps, so one of the two allowed graphs is never reached |
| 3-cycle, A, swaps + 3-cycle reorientation | uniform | adding the reorientation fixes it |
| 6 nodes, A (rejected = stay) | uniform | the correct algorithm from class, directed version |
| 6 nodes, A (retry until valid) | **not uniform** | the "not correct" algorithm from class: all graphs are reached, but with different probabilities |
| 6 nodes, B | uniform | model B on a graph with 2 mutual pairs |
| 7 nodes, B | uniform | model B on a graph with 3 mutual pairs |

The two tests that are *expected* to fail show that the test is able to detect
a wrong sampler, so a "uniform" result for the correct ones means something.

## How to read the output

* `allowed graphs`: how many graphs the sampler should return.
* `never reached`: allowed graphs that never came out (should be 0).
* `min/expected`, `max/expected`: least and most frequent graph, relative to the
  uniform count (both should be close to 1; they get closer with more samples).
* `TV distance`: total variation distance from the uniform distribution
  (0 = perfectly uniform; it shrinks with more samples only if the sampler is
  uniform).
* `p-value`: chi-square test against the uniform distribution.
* `rejected moves`: fraction of proposed moves that were rejected (graph stays).
* `rejected by merge rule` (model B only): fraction of moves rejected because
  they would link a pair twice or create a new mutual pair.

## Why the probabilities of the moves do not matter

The chain is uniform as long as (1) the type of move is chosen with fixed
probabilities that do not depend on the current graph, (2) every move is
symmetric (G→G' as likely as G'→G), (3) invalid moves mean "stay", and (4) the
moves together can reach every allowed graph. A mix of symmetric moves with
fixed weights is still symmetric, so 1/2–1/2 (or any other fixed choice) gives
the same uniform result; the weights only change how fast the chain mixes.

## Limits

This is evidence, not a proof: it checks uniformity on small graphs only. The
chi-square test also assumes the samples are independent; samples are taken
`thin` steps apart to reduce the dependence between them. Since each test uses a
p-value, a correct sampler will occasionally fail by chance: rerun with a
different `--seed` before drawing conclusions.
