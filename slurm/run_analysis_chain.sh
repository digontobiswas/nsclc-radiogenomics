#!/bin/bash
# Submit the analysis as a chain of short jobs.
#
# On this cluster jobs in the `shared` partition are cancelled by root on every quarter hour
# (xx:00, xx:15, xx:30, xx:45). Each job in the chain starts after the previous one ends
# (afterany = also after a cancel), skips finished steps, loads every finished model from
# results/cache and continues. Once the analysis is complete the remaining jobs exit at once.
#
#   bash slurm/run_analysis_chain.sh            # 20 jobs, partition shared
#   N=30 PARTITION=shared bash slurm/run_analysis_chain.sh
set -euo pipefail
cd "$(dirname "$0")/.."
N="${N:-20}"
PARTITION="${PARTITION:-shared}"
EXTRA="${ACCOUNT:+--account=$ACCOUNT}"
mkdir -p logs
prev=""
for i in $(seq 1 "$N"); do
  dep=""
  if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; fi
  prev=$(sbatch --parsable --partition="$PARTITION" --time=00:30:00 $EXTRA $dep slurm/03_analysis.sbatch)
  echo "chain job $i/$N: $prev"
done
echo "Submitted $N chained jobs. Watch progress with:  tail -f \$(ls -t logs/rg-analysis_*.out | head -1)"
