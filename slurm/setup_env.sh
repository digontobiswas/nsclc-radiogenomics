#!/bin/bash
# Run ONCE on the LOGIN node (needs internet):  bash slurm/setup_env.sh
# Lightweight: conda only creates a bare Python 3.10 (tiny solve); everything else comes from pip wheels.
set -eo pipefail
cd "$(dirname "$0")/.."
source slurm/common.sh || true
set +u +e
mkdir -p logs

make_env () {   # $1 = env name
  if conda env list | awk '{print $1}' | grep -qx "$1"; then
    echo "conda env $1 exists"
  else
    conda create -y -n "$1" python=3.10 pip --override-channels -c conda-forge \
      || conda create -y -n "$1" python=3.10 pip
  fi
}

# ---------------- main environment
make_env nsclc-rg || { echo "conda create failed"; exit 1; }
conda activate nsclc-rg
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
# pyradiomics is built from source: needs numpy present and a C compiler (try: module load gcc)
python -m pip install --no-build-isolation pyradiomics \
  || echo "!!! pyradiomics failed: run 'module avail gcc', 'module load gcc/<version>' and re-run this script"
python -c "import torch, open_clip, sksurv, lifelines, shap, SimpleITK, pydicom, statsmodels; print('main env OK, torch', torch.__version__)"
python -c "import radiomics; print('pyradiomics OK')" || echo "!!! pyradiomics missing"

# ---------------- optional FMCIB environment (its pinned dependencies clash with the main env)
conda deactivate
make_env nsclc-fmcib
conda activate nsclc-fmcib
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install --pre foundation-cancer-image-biomarker pydicom pyyaml pandas SimpleITK \
  && python -c "import fmcib; print('FMCIB env OK')" \
  || echo "FMCIB install failed - the pipeline will run without feature set F (optional)."
echo "Setup finished."
