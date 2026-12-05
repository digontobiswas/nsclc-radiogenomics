# Sourced by every job script. Edit the three lines below for your HPC once.
MODULES="${MODULES:-}"                 # e.g. "anaconda3/2023.09" ; leave empty if conda is on PATH
CONDA_ENV="${CONDA_ENV:-nsclc-rg}"     # main environment (created by setup_env.sh)
FMCIB_ENV="${FMCIB_ENV:-nsclc-fmcib}"  # separate environment for the optional FMCIB model

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
REPO="$(pwd)"
# PARAM Shakti policy: jobs must be submitted from /scratch/$USER, not /home.
case "$REPO" in
  /home/*|"$HOME"|"$HOME"/*) if [ -z "${ALLOW_NON_SCRATCH:-}" ]; then
       echo "ERROR: run from your scratch folder \$SCRATCH (this cluster's rule), not $REPO."
       echo "  mv ~/nsclc-radiogenomics \$SCRATCH/   then   cd \$SCRATCH/nsclc-radiogenomics"
       exit 1
     fi ;;
  *) ;;
esac
if [ -n "$MODULES" ]; then module load $MODULES; fi
# conda.sh makes `conda activate` work in batch jobs (this HPC: /home/apps/anaconda3)
CONDA_SH="${CONDA_SH:-}"
for c in "$CONDA_SH" /home/apps/anaconda3/etc/profile.d/conda.sh "$HOME/miniforge3/etc/profile.d/conda.sh"          "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh"; do
  if [ -n "$c" ] && [ -f "$c" ]; then source "$c"; break; fi
done
if ! command -v conda >/dev/null 2>&1; then echo "conda not found: set CONDA_SH in slurm/common.sh"; exit 1; fi
set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; set -u
export RG_NCPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # joblib parallelises across patients/folds
export HF_HOME="$REPO/models_cache/hf" TORCH_HOME="$REPO/models_cache/torch"
export PYTHONUNBUFFERED=1
echo "[$(date)] host=$(hostname) cpus=$RG_NCPUS repo=$REPO"
