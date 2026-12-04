#!/bin/bash
#SBATCH --job-name=rg-analysis
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
source slurm/common.sh
set +u; conda activate "$CONDA_ENV"; set -u
python scripts/04_omics_clinical.py
python scripts/05_concepts_radiogenomics.py
python scripts/06_egfr.py --n-perm ${NPERM:-200}
python scripts/07_survival.py --n-perm ${NPERM:-200}
python scripts/07_survival.py --endpoint os --n-perm 0 --skip-ablation || true
python scripts/08_explainability.py
python scripts/09_report.py
