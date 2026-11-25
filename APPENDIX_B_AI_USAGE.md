# Appendix B (Mandatory) — AI Models, Pretrained Weights & External Tools Audit Log

> **Living Document Protocol**: This file tracks the **exact names, versions, and usage scope** of every AI coding assistant, pretrained model, software library, and external platform used by **Team `TheRegressors`** in `AN2DL [2026-2027]: Image Classification` (`an2dl2627`).
> **It MUST be updated (locally, on Google Drive via `gdrive mutate update`, and on GitHub `origin/main`) after every experiment, new backbone, library upgrade, or AI-assisted session.**

---

## 1. AI Coding & Research Assistants

- **`Google Antigravity`** *(Google DeepMind agentic coding & research assistant, powered by Gemini model family; exact IDE/model build version to be verified and pinned prior to final Overleaf PDF submission)*:
  - **Active Dates**: `2026-11-25` – ongoing.
  - **Usage Scope**:
    - Designing and scaffolding forensic EDA notebooks (`01_eda_forensic.ipynb`, `02_eda_deep_dive.ipynb`) and summarizing statistical domain shifts and near-duplicate diagnostics.
    - Writing reproducible frozen CV split logic (`src/build_frozen_folds.py`, `StratifiedGroupKFold` at cosine similarity `>= 0.990`).
    - Authoring modular PyTorch package code (`src/config.py`, `src/dataset.py`, `src/augmentations.py`, `src/metrics.py`) and experiment notebooks (`03_E01_splits_and_baseline.ipynb`, `04_E02_data_cleaning.ipynb`, `05_E03_domain_augmentations.ipynb`).
    - Maintaining project documentation (`README.md`, `PROJECT_CONTEXT.md`, `APPENDIX_B_AI_USAGE.md`) and synchronizing artifacts across Google Drive, Google Sheets (`experiment_log`), and private GitHub (`AN2DL_TheRegressors_26-27`).
  - **Human Ownership & Verification** *(aligned with AN2DL Lecture 00 & Prof. Lomurno's Logbook `25/11` policy)*:
    - All GPU training executions, Kaggle submissions, hyperparameter approvals, experimental decisions (`E01`, `E02a`, `E02b`, `E03`), code understanding/oral defense readiness, and final PDF report authorship are performed and verified directly by **Team `TheRegressors`** (`Gabriele Martorano`, `Ludovico Odoardi`, `Luca Lorusso`, `Daria Mangia`).

---

## 2. Pretrained Vision Models (`timm` Hub — Permitted Under Competition Rules)

> *Note: Strictly zero external datasets or test/validation pseudo-labels from outside the competition dataset were used.*

- **`vit_base_patch14_dinov2.lvd142m`** *(DINOv2 ViT-B/14, `timm` ImageNet/LVD-142M self-supervised weights)*:
  - **Usage**: Used exclusively in `02_eda_deep_dive.ipynb` and `src/build_frozen_folds.py` as a **frozen unsupervised visual embedding extractor** (518×518 / 224×224 inference) to compute pairwise cosine similarity on the `4,328` train + `14,736` test images, detect the `332` out-of-distribution alien training images (`mean cos <= 0.65` to normal cluster), and group near-duplicate training images (`cos >= 0.990`) into leakage-free cross-validation groups.
- **`convnext_small.fb_in22k_ft_in1k`** *(ConvNeXt-Small, pretrained on ImageNet-22k and fine-tuned on ImageNet-1k via `timm`)*:
  - **Usage**: Primary 10-class supervised galaxy morphology classifier fine-tuned at `256 x 256` across 5 frozen folds in **`E01`** (raw baseline, `0.8377` OOF / `0.8289` LB), **`E02a`** (clean uniform weights, `0.8441` OOF / `0.8301` LB), **`E02b`** (clean + `1/dup_group_size` negative ablation, `0.8395` OOF / `0.8274` LB), and **`E03`** (clean + `domain_shift_v2` + `EMA(0.990)` + `LS=0.05` + 8-view $D_4$ TTA, **`0.8549` Clean OOF / `0.8491` Shifted OOF / `0.8619` Public LB**).

---

## 3. Open-Source Software Libraries, Infrastructure & External Tools

### Core Python & Deep Learning Stack
> *Minimum constraints pinned in [`requirements.txt`](requirements.txt). `src.config.log_runtime_versions()` is now implemented and automatically prints/saves exact `pip`/runtime `X.Y.Z` versions in `E04+` (as well as capturing the current Colab Pro `NVIDIA L4` runtime stack for Appendix B).*

- **`Python 3`** (Google Colab Python 3 runtime)
- **`PyTorch`** (`torch>=2.2.0`) & **`torchvision`** (`torchvision>=0.17.0`): Model training, mixed-precision `bfloat16` (`torch.amp.autocast`), AdamW, cosine LR scheduling, transforms (`ColorJitter`, `GaussianBlur`, `RandomErasing`, functional transforms).
- **`timm`** (`timm>=1.0.0`): Pretrained vision model loading (`vit_base_patch14_dinov2.lvd142m`, `convnext_small.fb_in22k_ft_in1k`) with `drop_path_rate`.
- **`OpenCV`** (`opencv-python-headless>=4.9.0`, `cv2`): Reflect-padded affine transformations (`cv2.warpAffine` with `cv2.BORDER_REFLECT_101` in `RandomReflectAffine` to eliminate black corner artifacts) and Laplacian sharpness / color-spread regime diagnostics.
- **`scikit-learn`** (`>=1.4.0`): Weighted F1 metric (`f1_score(..., average='weighted')`), `StratifiedGroupKFold`, confusion matrices, accuracy checks.
- **`NumPy`** (`>=1.26.0`), **`pandas`** (`>=2.1.0`), **`SciPy`** (`>=1.11.0`), **`Pillow`** (`>=10.0.0`): Numerical computation, tabular splits/submissions, PNG I/O.
- **`Matplotlib`** (`>=3.8.0`), **`Seaborn`** (`>=0.13.0`), **`tqdm`** (`>=4.66.0`): Diagnostic visualization, confusion matrices, training progress bars.

### Compute, Collaboration & Authoring Platforms
- **`Google Colab Pro`** (`NVIDIA L4` GPU with `torch.bfloat16` AMP): Cloud GPU execution environment for EDA and 5-fold training/inference.
- **`Google Drive`** & **`Google Sheets`** (`experiment_log`): Shared team artifact store and experiment tracking ledger.
- **`GitHub`** (Private repository `gabrielemartorano04/AN2DL_TheRegressors_26-27`): Version control for `src/`, `splits/`, `notebooks/`, lightweight `results/`, and documentation.
- **`Kaggle`** (`an2dl2627`): Competition data download, Public/Private Leaderboard evaluation.
- **`Overleaf`** *(planned for final delivery)*: Official AN2DL LaTeX 3-page report template (`an2dl.sty`).

---

## 4. Chronological Experiment-by-Experiment AI & Tool Audit Log

- **`2026-11-25` — `01_eda_forensic.ipynb` & `02_eda_deep_dive.ipynb` (Forensic EDA & Duplicate/Alien Discovery)**:
  - *Executed by*: `Gabriele Martorano` | *AI Assistant*: `Google Antigravity`
  - *Models / Tools Used*: `PyTorch`, `timm` (`vit_base_patch14_dinov2.lvd142m` frozen embeddings), `scikit-learn`, `pandas`, `Pillow`, `Matplotlib`, `Seaborn`, `Google Colab`.
- **`2026-11-25` — `src/build_frozen_folds.py` -> `02_splits/folds.csv` (Frozen 5-Fold CV Split)**:
  - *AI Assistant*: `Google Antigravity` (code & leakage verification assertions; reviewed by team)
  - *Models / Tools Used*: `scikit-learn` (`StratifiedGroupKFold`), `numpy`, `pandas`, DINOv2 cosine distance matrix (`cos >= 0.990`).
- **`2026-11-25` — `E01` (`03_E01_splits_and_baseline.ipynb`, Public LB = `0.8289`)**:
  - *Executed & Submitted by*: `Gabriele Martorano` | *AI Assistant*: `Google Antigravity` (notebook scaffolding & diagnostics)
  - *Models / Tools Used*: `convnext_small.fb_in22k_ft_in1k` (`timm`), `PyTorch` (`bfloat16`), `torchvision` (`D4` flips+rot90), `Google Colab` (`L4`).
- **`2026-11-25` — GitHub Private Repo Init & Modular `src/` Package**:
  - *Maintained by*: `Gabriele Martorano` | *AI Assistant*: `Google Antigravity` (modularization, smoke tests, PAT workflow docs)
  - *Tools Used*: `GitHub` (Private repo), `Git`, `Python` `ast`/unit smoke checks, `Google Drive`, `Google Sheets`.
- **`2026-11-25` — `E02a` & `E02b` (`04_E02_data_cleaning.ipynb`, Public LB = `0.8301` & `0.8274`)**:
  - *Executed & Submitted by*: `Ludovico Odoardi` | *AI Assistant*: `Google Antigravity` (clean-pool/dup-weight ablation notebook & post-run CV–LB gap diagnosis)
  - *Models / Tools Used*: `convnext_small.fb_in22k_ft_in1k` (`timm`), `PyTorch`, `torchvision`, `Google Colab`.
- **`2026-11-25` — `E03` (`05_E03_domain_augmentations.ipynb`, Clean OOF = `0.8549`, Shifted OOF = `0.8491`, Public LB = `0.8619`)**:
  - *Executed & Submitted by*: `Gabriele Martorano` | *AI Assistant*: `Google Antigravity` (`domain_shift_v2`, `RandomReflectAffine`, `DeterministicShiftedTransform`, `ModelEMA`, 8-view $D_4$ TTA implementation & result sync)
  - *Models / Tools Used*: `convnext_small.fb_in22k_ft_in1k` (`timm`), `PyTorch` (`bfloat16`), `OpenCV` (`cv2.BORDER_REFLECT_101`), `torchvision`, `Google Colab` (`NVIDIA L4`).
- **`2026-11-25` — Shared Logging Utilities (`log_runtime_versions`, `plot_training_curves`), `ORAL_STUDY_GUIDE.md` & Living-Files Sync Protocol**:
  - *Maintained by*: `Gabriele Martorano` | *AI Assistant*: `Google Antigravity`
  - *Tools Used*: Added `log_runtime_versions()` (`src/config.py`) and `plot_training_curves()` (`src/metrics.py`), created `ORAL_STUDY_GUIDE.md` for team exam readiness, and enforced the 6-item Mandatory Living Files Sync Checklist across `PROJECT_CONTEXT.md` & `README.md`.
