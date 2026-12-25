#!/usr/bin/env bash
# Runs every experiment on two processes, then writes the tables and figures. About one hour on a two-core machine.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p parts/dose
python src/dose_response.py 0 2 10 parts/dose & a=$!
python src/dose_response.py 1 2 10 parts/dose & b=$!
wait $a; wait $b
python -c "import glob, pandas as pd; d = pd.concat(map(pd.read_csv, sorted(glob.glob('parts/dose/part_*.csv')))); d.round(6).to_csv('results/dose_response.csv', index=False)"
for e in own units learners settings training; do python src/other_experiments.py $e 2 results; done
python src/new_gaps_other_learners.py 20 results
python src/other_experiments.py time 1 results      # alone, so that nothing else disturbs the clock
python src/make_tables.py
python src/make_figures.py
