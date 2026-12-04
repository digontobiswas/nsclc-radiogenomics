#!/bin/bash
# Run ONCE on the LOGIN node (needs internet):  bash slurm/setup_env.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source slurm/common.sh || true
set +u
if conda env list | grep -q "^nsclc-rg "; then
  conda env update -n nsclc-rg -f environment.yml
else
  conda env create -n nsclc-rg -f environment.yml
fi
conda activate nsclc-rg
pip install --no-build-isolation pyradiomics          # needs gcc (module load gcc if missing)
python -c "import radiomics, open_clip, sksurv, lifelines, shap, SimpleITK, pydicom; print('main env OK')"

# Optional FMCIB environment (its pinned dependencies clash with the main env)
if ! conda env list | grep -q "^nsclc-fmcib "; then
  conda create -y -n nsclc-fmcib python=3.10 pip
fi
conda activate nsclc-fmcib
pip install --pre foundation-cancer-image-biomarker pydicom pyyaml pandas SimpleITK \
  && python -c "import fmcib; print('FMCIB env OK')" \
  || echo "FMCIB install failed - the pipeline will run without feature set F."
