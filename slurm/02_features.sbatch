#!/bin/bash
#SBATCH --job-name=rg-feat
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
source slurm/common.sh
set +u; conda activate "$CONDA_ENV"; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1      # weights were cached on the login node
python scripts/02_extract_radiomics.py
OMP_NUM_THREADS=$RG_NCPUS MKL_NUM_THREADS=$RG_NCPUS python scripts/03_extract_deep.py --models biomedclip resnet50
