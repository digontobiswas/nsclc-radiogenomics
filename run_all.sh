#!/bin/bash
# Run the whole pipeline without SLURM (after data download). Usage: bash run_all.sh [config.yaml]
set -euo pipefail
CFG=${1:-config.yaml}
python scripts/01_preprocess.py --config "$CFG"
python scripts/04_omics_clinical.py --config "$CFG"
python scripts/02_extract_radiomics.py --config "$CFG"
python scripts/03_extract_deep.py --config "$CFG" --models biomedclip resnet50
(conda run -n nsclc-fmcib python scripts/03_extract_deep.py --config "$CFG" --models fmcib) || echo "FMCIB skipped"
python scripts/05_concepts_radiogenomics.py --config "$CFG"
python scripts/06_egfr.py --config "$CFG" --n-perm "${NPERM:-200}"
python scripts/07_survival.py --config "$CFG" --n-perm "${NPERM:-200}"
python scripts/07_survival.py --config "$CFG" --endpoint os --n-perm 0 --skip-ablation || true
python scripts/08_explainability.py --config "$CFG"
python scripts/09_report.py --config "$CFG"
