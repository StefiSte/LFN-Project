#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

FORCE=0
K="${K:-100}"
while (($#)); do
    case "$1" in
        --force)
            FORCE=1
            shift
            ;;
        --factor)
            K="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: bash scripts/run_midterm.sh [--force] [--factor K]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ ! "$K" =~ ^[1-9][0-9]*$ ]]; then
    echo "Factor must be a positive integer, got: $K" >&2
    exit 2
fi

run_step() {
    local name="$1"
    shift
    echo "== $name =="
    if "$@"; then
        return 0
    else
        local status=$?
        echo "FAILED: $name" >&2
        exit "$status"
    fi
}

preprocess_networks() {
    local net url raw processed metadata_ok
    local entries=(
        "CollegeMsg|https://snap.stanford.edu/data/CollegeMsg.txt.gz"
        "email-Eu-core|https://snap.stanford.edu/data/email-Eu-core.txt.gz"
        "wiki-Vote|https://snap.stanford.edu/data/wiki-Vote.txt.gz"
    )
    mkdir -p data
    for entry in "${entries[@]}"; do
        IFS='|' read -r net url <<< "$entry"
        raw="data/${net}.gz"
        processed="data/processed/${net}.npz"
        metadata_ok=0
        if [[ -f "$processed" ]]; then
            python -c 'import numpy as np,sys; d=np.load(sys.argv[1]); sys.exit(0 if {"raw_lines","self_loops_removed","duplicates_merged"} <= set(d.files) else 1)' "$processed" >/dev/null 2>&1 && metadata_ok=1 || true
        fi
        if (( FORCE )) || (( ! metadata_ok )); then
            if [[ ! -f "$raw" ]]; then
                echo "Downloading $net from SNAP"
                curl -fL --retry 3 "$url" -o "$raw" || return $?
            fi
            python -m src.preprocessing "$net" || return $?
        else
            echo "M1: $net already preprocessed"
        fi
    done
}

run_convergence() {
    local model
    if (( ! FORCE )) \
        && [[ -s results/CollegeMsg/A/convergence.csv ]] \
        && [[ -s results/CollegeMsg/B/convergence.csv ]]; then
        echo "M2 outputs already exist"
        return 0
    fi
    for model in A B; do
        python -m src.convergence CollegeMsg --model "$model" --chains 5 \
            --checkpoints 0.1,0.2,0.5,1,2,5,10,20,50,100,200,500,1000 --seed 0 \
            || return $?
    done
}

run_stability() {
    local model
    if (( ! FORCE )) \
        && [[ -s results/CollegeMsg/A/zscore_stability.csv ]] \
        && [[ -s results/CollegeMsg/B/zscore_stability.csv ]]; then
        echo "M3 outputs already exist"
        return 0
    fi
    for model in A B; do
        python -m src.zscore_stability CollegeMsg --model "$model" --P 100 \
            --factors 10,100,1000 --seed 0 || return $?
    done
}

run_pipeline() {
    local model summary
    if (( ! FORCE )); then
        local complete=1
        for model in A B; do
            summary="results/CollegeMsg/${model}/run_summary.json"
            if [[ ! -f "$summary" ]] || ! python -c \
                'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("P")==100 and float(d.get("factor",-1))==float(sys.argv[2]) and d.get("seed")==0 and d.get("model")==sys.argv[3] else 1)' \
                "$summary" "$K" "$model" >/dev/null 2>&1; then
                complete=0
            fi
        done
        if (( complete )); then
            echo "M4 outputs already match P=100, factor=$K, seed=0"
            return 0
        fi
    fi
    python -m src.pipeline CollegeMsg --models A,B --P 100 --factor "$K" --seed 0
}

run_counting() {
    local seed output
    local cut
    local cuts=("0,0,0.5" "0,0,0.8")
    if (( ! FORCE )); then
        local complete=1
        for seed in $(seq 0 9); do
            [[ -s "results/CollegeMsg/counting/esu_s${seed}.json" ]] || complete=0
            for cut in "${cuts[@]}"; do
                local label="${cut//,/-}"
                output="results/CollegeMsg/counting/randesu_cp${label}_s${seed}.json"
                [[ -s "$output" ]] || complete=0
            done
        done
        if (( complete )); then
            echo "M5 outputs for all 10 seeds already exist"
            return 0
        fi
    fi
    for seed in $(seq 0 9); do
        python -m src.motif_counting CollegeMsg --method esu --seed "$seed" || return $?
        for cut in "${cuts[@]}"; do
            python -m src.motif_counting CollegeMsg --method randesu \
                --cut-prob "$cut" --seed "$seed" || return $?
        done
    done
}

run_report() {
    local outputs=(
        results/summary/network_stats.csv
        results/summary/zscores_all.csv
        results/summary/zstability_summary.csv
        results/summary/counting_all.csv
        results/summary/run_info.json
        results/summary/figures/fig_mid_convergence.pdf
        results/summary/figures/fig_mid_zscores.pdf
        results/summary/tables/tab_mid_networks.tex
        results/summary/tables/tab_mid_counting.tex
        results/summary/tables/tab_mid_zscores.tex
    )
    local output complete
    if (( ! FORCE )); then
        complete=1
        for output in "${outputs[@]}"; do
            [[ -s "$output" ]] || complete=0
        done
        if (( complete )); then
            echo "Report outputs already exist"
            return 0
        fi
    fi
    python -m src.report --midterm --nets CollegeMsg,email-Eu-core,wiki-Vote --k "$K"
}

run_step "M1: preprocess CollegeMsg, email-Eu-core, wiki-Vote" preprocess_networks
run_step "M2: convergence for models A and B" run_convergence
run_step "M3: z-score stability for models A and B" run_stability
run_step "M4: 100 null graphs per model" run_pipeline
run_step "M5: ESU and RAND-ESU, 10 seeds" run_counting
run_step "Midterm report" run_report
echo "Midterm experiments and report completed."
