#!/bin/bash
#SBATCH --job-name=rg-fmcib
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Optional model. If this job fails, everything downstream runs without feature set F.
source slurm/common.sh
set +u; conda activate "$FMCIB_ENV"; set -u
OMP_NUM_THREADS=$RG_NCPUS python scripts/03_extract_deep.py --models fmcib || echo "FMCIB failed (optional)"
