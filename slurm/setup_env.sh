#!/bin/bash
# Run ONCE on the LOGIN node (needs internet):  bash slurm/setup_env.sh 2>&1 | tee logs/setup.log
# conda only creates a bare Python 3.10; everything else is pip wheels pinned to versions that
# work on old glibc (2.17). The script stops at the first real error.
set -eo pipefail
cd "$(dirname "$0")/.."
source slurm/common.sh
set +u
mkdir -p logs

COMPILED="numpy,pandas,scipy,scikit-learn,scikit-survival,statsmodels,SimpleITK,pillow,matplotlib,PyWavelets,shap,numba,llvmlite,tokenizers,safetensors,regex,pyyaml,torch,torchvision"
TORCH="torch==2.5.1+cpu torchvision==0.20.1+cpu"
PIPX="--prefer-binary --only-binary=$COMPILED --extra-index-url https://download.pytorch.org/whl/cpu"

make_env () {   # $1 = env name
  if conda env list | awk '{print $1}' | grep -qx "$1"; then
    echo "conda env $1 exists"
  else
    conda create -y -n "$1" python=3.10 pip --override-channels -c conda-forge \
      || conda create -y -n "$1" python=3.10 pip
  fi
}

# ---------------- main environment
make_env nsclc-rg
conda activate nsclc-rg
python -m pip install --upgrade "pip<25" wheel
python -m pip install $PIPX $TORCH
python -m pip install $PIPX -r requirements-hpc.txt
python -c "import torch, open_clip, sksurv, lifelines, shap, SimpleITK, pydicom, statsmodels, sklearn; print('main env OK, torch', torch.__version__)"

# pyradiomics: built from source against the numpy above; needs a C compiler (module load gcc)
if ! python -c "import radiomics" 2>/dev/null; then
  python -m pip install --no-build-isolation --no-deps "pyradiomics==3.1.0" \
    || python -m pip install --no-build-isolation --no-deps "pyradiomics==3.0.1" \
    || { echo "!!! pyradiomics build failed. Run 'module avail gcc', 'module load gcc/<version>', then re-run this script."; exit 1; }
  python -m pip install $PIPX pykwalify six
fi
python -c "import radiomics; from radiomics import featureextractor; print('pyradiomics OK', radiomics.__version__)"
echo "=== MAIN ENVIRONMENT READY ==="

# ---------------- optional FMCIB environment (failure here does not stop the pipeline)
set +e
conda deactivate
make_env nsclc-fmcib && conda activate nsclc-fmcib \
  && python -m pip install --upgrade "pip<25" \
  && python -m pip install $PIPX $TORCH numpy==1.26.4 pandas==2.2.3 SimpleITK==2.4.0 pydicom==2.4.4 pyyaml \
  && python -m pip install --prefer-binary --extra-index-url https://download.pytorch.org/whl/cpu --pre foundation-cancer-image-biomarker \
  && python -c "import fmcib; print('FMCIB env OK')" \
  || echo "(optional) FMCIB environment failed - the pipeline runs without feature set F."
echo "Setup finished."
