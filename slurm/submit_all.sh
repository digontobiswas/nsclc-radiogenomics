#!/bin/bash
# Submit the whole chain after the download has finished:  bash slurm/submit_all.sh
# Optional: PARTITION=cpu ACCOUNT=myproj bash slurm/submit_all.sh
cd "$(dirname "$0")/.."
EXTRA=""
[ -n "${PARTITION:-}" ] && EXTRA="$EXTRA --partition=$PARTITION"
[ -n "${ACCOUNT:-}" ] && EXTRA="$EXTRA --account=$ACCOUNT"
j1=$(sbatch --parsable $EXTRA slurm/01_preprocess.sbatch)
j2=$(sbatch --parsable $EXTRA --dependency=afterok:$j1 slurm/02_features.sbatch)
j3=$(sbatch --parsable $EXTRA --dependency=afterok:$j1 slurm/02b_fmcib.sbatch)
j4=$(sbatch --parsable $EXTRA --dependency=afterok:$j2,afterany:$j3 slurm/03_analysis.sbatch)
echo "preprocess=$j1 features=$j2 fmcib=$j3 analysis=$j4"
echo "Watch with: squeue -u $USER ; tail -f logs/rg-*.out"
