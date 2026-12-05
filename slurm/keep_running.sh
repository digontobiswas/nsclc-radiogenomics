#!/bin/bash
# Keep the analysis going on a cluster that cancels jobs (and their queued dependents).
#
# Runs on the LOGIN node, uses no CPU: submits ONE analysis job, waits until it has left the
# queue (finished or cancelled), and submits the next one, until results/.analysis_done exists.
# Every job resumes from results/cache. Start it in the background and log out if you like:
#
#   nohup bash slurm/keep_running.sh > logs/keep_running.log 2>&1 &
#   tail -f logs/keep_running.log            # progress
#   pkill -f keep_running.sh                 # stop it
set -uo pipefail
cd "$(dirname "$0")/.."
PARTITION="${PARTITION:-shared}"
MAX="${MAX:-40}"
EXTRA="${ACCOUNT:+--account=$ACCOUNT}"
mkdir -p logs
for i in $(seq 1 "$MAX"); do
  if [ -e results/.analysis_done ]; then echo "[$(date)] analysis finished"; exit 0; fi
  jid=$(sbatch --parsable --partition="$PARTITION" $EXTRA slurm/03_analysis.sbatch) || { echo "[$(date)] sbatch failed; retry in 2 min"; sleep 120; continue; }
  echo "[$(date)] attempt $i/$MAX: job $jid"
  while squeue -h -j "$jid" 2>/dev/null | grep -q .; do sleep 60; done
  st=$(sacct -n -X -j "$jid" -o State%30 2>/dev/null | head -1 | xargs)
  echo "[$(date)] job $jid left the queue: $st"
  if [[ "$st" == FAILED* ]]; then echo "Job failed with an error (not a cancel): see logs/rg-analysis_$jid.out"; exit 1; fi
  sleep 20
done
echo "[$(date)] stopped after $MAX attempts; results/.analysis_done still missing - check logs/rg-analysis_*.out"
exit 1
