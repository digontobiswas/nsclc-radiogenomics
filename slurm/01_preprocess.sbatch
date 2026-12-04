#!/bin/bash
#SBATCH --job-name=rg-prep
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
source slurm/common.sh
set +u; conda activate "$CONDA_ENV"; set -u
python scripts/01_preprocess.py
python scripts/04_omics_clinical.py
