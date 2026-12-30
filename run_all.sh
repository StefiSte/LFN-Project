#!/usr/bin/env bash
# All the experiments of the final report, from the data to the figures (one night).
# It can be stopped with Ctrl-C and started again: what is already done is kept.
set -e
cd "$(dirname "$0")"

python3 -m src.datasets
python3 -m experiments.random_graphs
python3 -m experiments.convergence
python3 -m experiments.counting
python3 -m experiments.zscores
python3 -m experiments.figures
python3 -m experiments.collegemsg
