#!/bin/bash
# Run on the LOGIN node (compute nodes are often offline). Safe to re-run: finished series are skipped.
#   nohup bash slurm/download_login.sh > logs/download.log 2>&1 &
source "$(dirname "$0")/common.sh"
set +u; conda activate "$CONDA_ENV"; set -u
python scripts/00_download.py --dry-run
python scripts/00_download.py --workers 6 --prefetch-models
# FMCIB weights (optional)
set +u; conda activate "$FMCIB_ENV" 2>/dev/null && python -c "from fmcib.models import fmcib_model; fmcib_model()" || true
echo "Download finished: $(du -sh data/raw | cut -f1)"
