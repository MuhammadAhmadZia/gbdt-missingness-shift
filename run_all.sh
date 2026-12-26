#!/usr/bin/env bash
# Runs every experiment, then writes the tables and figures. Finished seeds are skipped.
# usage: bash run_all.sh [output folder, default out] [data folder, default data]
set -euo pipefail
cd "$(dirname "$0")"
OUT=${1:-out}; DATA=${2:-data}
python run_experiment.py --exp dose     --seeds 0:10 --out "$OUT" --data "$DATA"
python run_experiment.py --exp real     --seeds 0:20 --out "$OUT" --data "$DATA"
python run_experiment.py --exp unit     --seeds 0:10 --out "$OUT" --data "$DATA"
python run_experiment.py --exp library  --seeds 0:5  --out "$OUT" --data "$DATA"
python run_experiment.py --exp sens     --seeds 0:5  --out "$OUT" --data "$DATA"
python run_experiment.py --exp ablation --seeds 0:5  --out "$OUT" --data "$DATA"
python new_gaps_learners.py             --seeds 0:20 --out "$OUT" --data "$DATA"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_experiment.py --exp latency --seeds 0:3 --out "$OUT" --data "$DATA" --n_jobs 1
python analyze.py --out "$OUT"
python make_tables.py --out "$OUT" > /dev/null
python make_figures.py --out "$OUT" --data "$DATA"
python make_method_figure.py --out "$OUT"
