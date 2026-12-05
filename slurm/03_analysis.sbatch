#!/bin/bash
#SBATCH --job-name=rg-analysis
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --partition=shared
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Resumable: each step is skipped when its final output already exists, so a cancelled or
# timed-out job can simply be resubmitted.  FORCE=1 sbatch ... reruns everything.
# Inside a step every finished model / permutation null is cached in results/cache, so a
# resubmitted job continues from the last finished model instead of starting the step again.
source slurm/common.sh
set +u; conda activate "$CONDA_ENV"; set -u
R=results
if [ -z "${FORCE:-}" ] && [ -e $R/.analysis_done ]; then echo "Analysis already finished ($R/.analysis_done); nothing to do."; exit 0; fi
step () {  # step <output-that-marks-done> <command...>
  local done_file="$1"; shift
  if [ -z "${FORCE:-}" ] && [ -e "$done_file" ]; then echo "[skip] $* ($done_file exists)"; return 0; fi
  echo "[run ] $*  ($(date +%H:%M:%S))"; "$@"
  case "$done_file" in */.done_*) touch "$done_file" ;; esac
}
step $R/features/G_pathways.csv            python scripts/04_omics_clinical.py
step $R/aim1/aim1_summary.json             python scripts/05_concepts_radiogenomics.py
step $R/egfr/.done_stack_v2                python scripts/06_egfr.py --n-perm ${NPERM:-200}
step $R/rfs/.done_stack_v2                 python scripts/07_survival.py --n-perm ${NPERM:-200}
step $R/figures/fig5_survival_os.png       python scripts/07_survival.py --endpoint os --n-perm 0 --skip-ablation || true
step $R/figures/fig7_explainability.png    python scripts/08_explainability.py
step $R/figures/fig7b_concept_saliency.png python scripts/10_imaging_figures.py
python scripts/09_report.py
touch $R/.analysis_done
echo "ANALYSIS FINISHED $(date)"
