# Sourced by every job script. Edit the three lines below for your HPC once.
MODULES="${MODULES:-}"                 # e.g. "anaconda3/2023.09" ; leave empty if conda is on PATH
CONDA_ENV="${CONDA_ENV:-nsclc-rg}"     # main environment (created by setup_env.sh)
FMCIB_ENV="${FMCIB_ENV:-nsclc-fmcib}"  # separate environment for the optional FMCIB model

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
REPO="$(pwd)"
if [ -n "$MODULES" ]; then module load $MODULES; fi
if ! command -v conda >/dev/null 2>&1; then
  for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3"; do
    [ -f "$c/etc/profile.d/conda.sh" ] && source "$c/etc/profile.d/conda.sh" && break
  done
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
export RG_NCPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # joblib parallelises across patients/folds
export HF_HOME="$REPO/models_cache/hf" TORCH_HOME="$REPO/models_cache/torch"
export PYTHONUNBUFFERED=1
echo "[$(date)] host=$(hostname) cpus=$RG_NCPUS repo=$REPO"
