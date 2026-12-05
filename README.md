# Vision-language and foundation-model CT phenotypes link to transcriptomic programs and recurrence in NSCLC

Reproducible CPU-only pipeline for a radiogenomics study on the TCIA **NSCLC Radiogenomics** cohort
(Bakr et al., *Sci Data* 2018): pre-operative CT with radiologist tumour segmentations, tumour
RNA-seq (GEO GSE103584), EGFR/KRAS status and recurrence/survival follow-up. All imaging models
are used **pretrained, without training**; only small linear / tree / Cox models are fitted, inside
repeated nested cross-validation.

| Code | Feature set | Model |
|---|---|---|
| R | Handcrafted radiomics (IBSI-aligned; original + wavelet + LoG), ICC-filtered | PyRadiomics |
| F | 3D CT foundation-model embedding (4096-d), optional | FMCIB (Pai et al., *Nat Mach Intell* 2024) |
| C | 2D vision-only control on the same slices as V | ImageNet ResNet-50 |
| V | Vision-language image embedding (512-d) | BiomedCLIP (ViT-B/16 + PubMedBERT) |
| T | Zero-shot radiology concept scores (13 concepts, contrastive prompts) | BiomedCLIP text tower |
| G | 50 Hallmark ssGSEA scores + MCP-counter immune/stromal cells | RNA-seq |
| K | Age, sex, smoking, pack-years, histology, pT, pN, grade | Clinical |

Vision-only full model = **R+F+G+K**; vision-language full model = **R+F+V+T+G+K**.

## Analyses and outputs

| Step | Script | Main outputs |
|---|---|---|
| Download (login node) | `00_download.py` | `data/raw/` (segmented CT + SEG only, RNA-seq, clinical, gene sets, AIM), `.tcia` manifest |
| Preprocess | `01_preprocess.py` | 1 mm NIfTI crops, `clinical.csv`, `cohort.csv`, `results/cohort_flow.json` |
| Radiomics (R) | `02_extract_radiomics.py` | `R_radiomics.csv`, ICC(2,1) under mask erosion/dilation |
| Deep features (V, T, C, F) | `03_extract_deep.py` | embeddings, concept scores, slice-number / prompt / mask-perturbation variants |
| Omics + clinical (G, K) | `04_omics_clinical.py` | `G_pathways.csv`, `K_clinical.csv`, labels, semantic references |
| Aim 1 | `05_concepts_radiogenomics.py` | **Table 2** concept validation; radiogenomic map (Spearman, BH-FDR, permutation null); **fig3_concepts_radiogenomic_map** |
| Aim 2 | `06_egfr.py` | **Table 3** (feature set x LR/RF/SVM, vote/stack ensembles), DeLong + bootstrap (Holm), calibration, decision curves, permutation null, LOSO; **fig4_egfr** |
| Aim 3 | `07_survival.py` | **Table 4** (Harrell/Uno C, td-AUC, IBS; early/late/stacking fusion), **Table 6** multivariable Cox + PH test, KM/log-rank, calibration; **fig5_survival** |
| Explainability | `08_explainability.py` | SHAP for interpretable fused models; **fig7_explainability** |
| Report | `09_report.py` | **Table 1**, **Table 5** ablations, **Table 7** robustness, **fig1_architecture**, fig2_cohort_flow, **fig6_ablation**, `results/RESULTS.md`, `results/results_summary.json` |

All figures are saved at 300 dpi as PNG and PDF in `results/figures/`; all tables are CSV in
`results/tables/`.

Statistics: repeated (10x) stratified 5-fold CV with an inner 5-fold CV for tuning; all scaling,
correlation filtering (|r| > 0.9) and PCA are fitted inside training folds. AUC with DeLong and
bootstrap 95% CIs; DeLong / paired-bootstrap model comparisons with Holm correction; BH-FDR for
correlation maps; calibration intercept/slope, Brier, ECE; decision-curve net benefit; Harrell and
Uno C with bootstrap CIs, cumulative/dynamic AUC at 2/3/5 years, integrated Brier score vs a
Kaplan-Meier null; log-rank on median out-of-fold risk; label-permutation null; leave-one-site-out
(R01 vs AMC) when each site has enough patients and events.

---

## Step-by-step: from this folder to results on the HPC

### 1. Put the code on GitHub (on your Windows computer, PowerShell)

1. Create an **empty private** repository on <https://github.com/new>, for example
   `nsclc-radiogenomics` (no README, no .gitignore, no licence).
2. In PowerShell:

```powershell
cd "D:\Research\Lung Cancer"
git init -b main
git add .
git commit -m "Radiogenomics pipeline"
git remote add origin https://github.com/<your-user>/nsclc-radiogenomics.git
git push -u origin main
```

Git asks you to sign in to GitHub in the browser the first time. `data/` and `models_cache/` are
in `.gitignore`, so no data are uploaded.

### 2. Get the code on the HPC (login node)

```bash
ssh <you>@<hpc-login-node>
cd $SCRATCH                         # PARAM Shakti: jobs MUST be submitted from scratch (/scratch/scratchNN/$USER), not /home
git clone https://github.com/<your-user>/nsclc-radiogenomics.git
cd nsclc-radiogenomics
```

PARAM Shakti (IIT Kharagpur) rules this pipeline follows: submit jobs from `/scratch/$USER`
(scratch files are deleted after 30-60 days, so push results to GitHub), partition `shared`
(max 36 cores per job; jobs ask for 16-32), nothing heavy on the login node, no job e-mails.

For a private repository, use a GitHub personal access token as the password
(GitHub -> Settings -> Developer settings -> Personal access tokens -> fine-grained, read/write
"Contents" for this repo), or set up an SSH key on the HPC.

### 3. Create the environments (login node, once, ~15-30 min)

If your HPC uses modules, first check `module avail` and edit the `MODULES=` line at the top of
`slurm/common.sh` (for example `MODULES="anaconda3 gcc"`). Then:

```bash
bash slurm/setup_env.sh
```

This creates two bare Python 3.10 conda environments and fills them with pip (no heavy conda solve): `nsclc-rg` (main) and `nsclc-fmcib` (optional FMCIB model in its own environment
because its pinned dependencies clash). If you have no conda, install Miniforge in your home folder
first: `wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && bash Miniforge3-Linux-x86_64.sh -b`.

### 4. Download the data and model weights (login node, ~1-3 h)

Compute nodes are often offline, so download on the login node. First see the size:

```bash
conda activate nsclc-rg
python scripts/00_download.py --dry-run
```

Then start the download so it survives logout:

```bash
nohup bash slurm/download_login.sh > logs/download.log 2>&1 &
tail -f logs/download.log
```

Only CT series that have a tumour segmentation are downloaded (expected 10-20 GB of DICOM; after
preprocessing you can delete the DICOM with `python scripts/01_preprocess.py --cleanup-dicom`,
leaving <1 GB of NIfTI crops). Re-running the script skips finished series.
If the TCIA API fails, the script writes `data/raw/segmented_ct.tcia`, which the NBIA Data
Retriever can download instead. If the clinical CSV fails, download it by hand from the
[collection page](https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/)
(Data Access -> Clinical Data) and put it into `data/raw/clinical/`.

### 5. Run everything (SLURM)

```bash
bash slurm/submit_all.sh                         # or: PARTITION=cpu ACCOUNT=myproj bash slurm/submit_all.sh
squeue -u $USER
tail -f logs/rg-*.out
```

Chain: preprocess (16 CPU) -> radiomics + BiomedCLIP + ResNet-50 (32 CPU) and FMCIB (optional, in
parallel) -> analyses (32 CPU). Expected wall time on 32 cores: about 1 h features, 4-10 h analyses
(permutation tests dominate; `NPERM=100 bash slurm/submit_all.sh` halves that).
Without SLURM, run the scripts in order: `bash run_all.sh`.

### 6. Bring the results back

```bash
git add results/ && git commit -m "Results" && git push
```

Then on your computer: `git pull`. The numbers for the manuscript are in `results/RESULTS.md`,
`results/results_summary.json` and `results/tables/`; figures in `results/figures/`.

---

## Smoke test without downloads

```bash
python scripts/make_synthetic.py --config smoke.yaml --n 60 --fake-radiomics --fake-fmcib
```
with a copy of `config.yaml` whose `paths` point to an empty folder and `repeats: 2`, then run
scripts 01, 04, 03, 05-09 with `--config smoke.yaml`. Results on synthetic data are meaningless;
the test only checks that the pipeline runs.

## Known limitations (state them in the paper)

- RNA-seq exists only for the R01 (Stanford) part of the cohort and most segmentations are R01, so
  the leave-one-site-out analysis is run only if both sites qualify (`results/*/..._loso.json`
  records why it was or was not feasible).
- The %GG field and AIM annotations are the radiologist reference for the concept scores; concepts
  without a matching reference (e.g. calcification) are reported as exploratory.
- FMCIB is optional; when it fails to install, every "R+F" set silently becomes "R" and this is logged.

## Citation of data

Bakr S, et al. A radiogenomic dataset of non-small cell lung cancer. *Sci Data* 5, 180202 (2018).
Gevaert O, et al. Non-small cell lung cancer: identifying prognostic imaging biomarkers by
leveraging public gene expression microarray data. *Radiology* 264, 387-396 (2012).
Clark K, et al. The Cancer Imaging Archive (TCIA). *J Digit Imaging* 26, 1045-1057 (2013).
