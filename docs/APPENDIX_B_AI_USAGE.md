# Appendix B (Mandatory) — AI Models, Pretrained Weights & External Tools Audit Log

> **Living Document Protocol**: This file tracks the **exact names, versions, and usage scope** of every AI coding assistant, pretrained model, software library, and external platform used by **Team `TheRegressors`** in `AN2DL [2026-2027]: Image Classification` (`an2dl2627`).
> **It MUST be updated (locally, on Google Drive via `gdrive mutate update`, and on GitHub `origin/main`) after every experiment, new backbone, library upgrade, or AI-assisted session.**

---

## 1. AI Coding & Research Assistants

- **`Google Antigravity`** *(Google DeepMind agentic coding & research assistant, powered by Gemini model family; exact IDE/model build version to be verified and pinned prior to final Overleaf PDF submission)*:
  - **Active Dates**: `2026-11-25` – ongoing.
  - **Usage Scope**:
    - Designing and scaffolding forensic EDA notebooks (`01_exploratory_data_analysis.ipynb`, `02_data_forensics_outliers_and_duplicates.ipynb`) and summarizing statistical domain shifts and near-duplicate diagnostics.
    - Writing reproducible frozen CV split logic (`src/build_frozen_folds.py`, `StratifiedGroupKFold` at cosine similarity `>= 0.990`).
    - Authoring modular PyTorch package code (`src/config.py`, `src/dataset.py`, `src/augmentations.py`, `src/explainability.py`, `src/ensembling.py`, `src/metrics.py`) and experiment notebooks (`03_E01`–`16_E11d`).
    - Maintaining project documentation (`README.md`, `docs/PROJECT_CONTEXT.md`, `docs/APPENDIX_B_AI_USAGE.md`, `docs/ORAL_STUDY_GUIDE.md`) and synchronizing artifacts across Google Drive, Google Sheets (`experiment_log`), and private GitHub (`AN2DL_TheRegressors_26-27`).
  - **Human Ownership & Verification** *(aligned with AN2DL Lecture 00 & Prof. Lomurno's Logbook `25/11` policy)*:
    - All GPU training executions, Kaggle submissions, hyperparameter approvals, experimental decisions (`E01`–`E11d`), code understanding/oral defense readiness, and final PDF report authorship are performed and verified directly by **Team `TheRegressors`** (`Gabriele Martorano`, `Ludovico Odoardi`, `Luca Lorusso`, `Daria Mangia`).

---

## 2. Pretrained Vision Models (`timm` Hub — Permitted Under Competition Rules)

> *Note: Strictly zero external datasets or test/validation pseudo-labels from outside the competition dataset were used.*

- **`vit_base_patch14_dinov2.lvd142m`** *(DINOv2 ViT-B/14, `timm` ImageNet/LVD-142M self-supervised weights)*:
  - **Usage**: Used exclusively in `02_data_forensics_outliers_and_duplicates.ipynb` and `src/build_frozen_folds.py` as a **frozen unsupervised visual embedding extractor** (518×518 / 224×224 inference) to compute pairwise cosine similarity on the `4,328` train + `14,736` test images, detect the `332` out-of-distribution alien training images (`mean cos <= 0.65` to normal cluster), and group near-duplicate training images (`cos >= 0.990`) into leakage-free cross-validation groups.
- **`convnext_small.fb_in22k_ft_in1k`** *(ConvNeXt-Small, pretrained on ImageNet-22k and fine-tuned on ImageNet-1k via `timm`)*:
  - **Usage**: Primary 10-class supervised galaxy morphology classifier fine-tuned at `256 x 256` across 5 frozen folds in **`E01`** (`0.8377` OOF / `0.8289` LB), **`E02a`** (`0.8441` OOF / `0.8301` LB), **`E02b`** (`0.8395` OOF / `0.8274` LB), and **`E03`** (**`0.8549` Clean OOF / `0.8491` Shifted OOF / `0.8619` Public LB**); audited via 8-view $D_4$ Augmented Grad-CAM & OOF 768-D embeddings in **`E04`**.
- **`eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`** *(EVA-02-Base Vision Transformer with 2D RoPE + SwiGLU, MIM+CLIP pretrained on ImageNet-22k and fine-tuned on ImageNet-1k via `timm`, resized to `336 x 336`)*:
  - **Usage**: Executed in **`E05`** (`07_E05_vision_transformer_eva02_base.ipynb`) on NVIDIA L4 GPU using exact CLIP normalization, `Layer-Wise LR Decay (0.75)`, `MixUp (alpha=0.20, p=0.35)`, `domain_shift_v2`, `EMA(0.990)`, and `8-view D4 TTA`. Achieved **`0.8432` Clean OOF / `0.8533` Public LB** standalone, and **`E05_ens`** achieved **`0.8616` / `0.8635` LB**. Re-trained cleanly in **`E09`** (`11_E09_eva02_base_clean_no_mixup.ipynb`, `done` on NVIDIA L4) with `domain_shift_v4`, `ShiftedVal_v2`, **zero `MixUp`**, `25` epochs, `LLRD=0.80`, and eager NCHW: jumped **`+0.0086` LB standalone (`0.8527` Clean OOF / `0.8619` Public LB, `#1` single on extreme blurry quartile `lap [0,398)` = `0.8824`)**, lifting the **Pure Modern 4-Family Quartet `E09_ens4` (`E06 + E07_tta + E08 + E09`) to `0.8659` Nested Clean OOF / `0.8713` Public LB (`#6 / 111`, NEW TEAM BEST)** while 5-model `E09_ens5` achieved `0.8669` OOF / `0.8709` LB. Also probed across multi-scale center crops without retraining in **`E09b`** (`11b_E09b_error_forensics_fft_and_gating_lab.ipynb`, `done`).
- **`convnextv2_base.fcmae_ft_in22k_in1k_384`** *(ConvNeXtV2-Base with FCMAE self-supervised pretraining and Global Response Normalization, pretrained on ImageNet-22k and fine-tuned on ImageNet-1k via `timm`, trained at `288 x 288`)*:
  - **Usage**: Executed in **`E06`** (`08_E06_convnextv2_base_domain_v3.ipynb`) on NVIDIA L4 (`channels_last` + `torch.compile`, L4 Fast Engine v2) using `domain_shift_v3`, stage-wise LR decay, `LS=0.05`, `EMA(0.988)`, and `D4` TTA. Achieved **`0.8536` Clean OOF / `0.8672` Public LB (#2 / 68 teams)** standalone, and **`E06_ens3` (`E03 + E05 + E06`)** reached **`0.8628` Nested Clean OOF / `0.8659` Public LB**.
- **`caformer_s36.sail_in22k_ft_in1k_384`** *(CAFormer-S36 hybrid MetaFormer combining Depthwise Separable Convolutions in Stages 1–2 and Multi-Head Self-Attention in Stages 3–4, pretrained on ImageNet-22k and fine-tuned on ImageNet-1k at native `384 x 384` via `timm`)*:
  - **Usage**: Executed in **`E07`** (`09_E07_hybrid_caformer_s36_high_res.ipynb`, `done`) on NVIDIA L4 (`channels_last` + `torch.compile`, L4 Fast Engine v2) using `domain_shift_v3`, stage-wise LR decay (`0.40x..2.00x`), `LS=0.05`, `EMA(0.988)`, and `D4` TTA. Achieved **`0.8557` Clean OOF / `0.8574` Public LB** standalone (`notta`), **`0.8683` LB** in pure-`v3` `E07_ens2`, and **`0.8690` LB (#2 / 79 teams)** in 4-model `E07_ens4` (plus cached `E07_tta` achieving `0.8535` Normal-noise single & `0.8647` Nested Clean in zero-retraining NLL-opt blend).
- **`swinv2_base_window12to16_192to256.ms_in22k_ft_in1k`** *(Swin Transformer V2 Base with Hierarchical Shifted-Window Scaled Cosine Attention & Continuous Relative Position Bias `cpb_mlp`, pretrained on ImageNet-22k and fine-tuned on ImageNet-1k at native `256 x 256` via `timm`)*:
  - **Usage**: Executed in **`E08`** (`10_E08_swinv2_base_optical_blur_v4.ipynb`, `done` on NVIDIA L4) using `domain_shift_v4` (`RandomDownscaleBlur` + `RandomChannelPermutation`), `ShiftedVal_v2`, `cpb_mlp`/`logit_scale` no-decay StageLR, `EMA(0.988)`, eager contiguous NCHW execution (`torch.compile=False`, `channels_last=False`), and `8-view D4 TTA`. Achieved **`0.8556` Clean OOF / `0.8622` Public LB** standalone (`#1` single on blurry-mid bin `lap [398,712)` = `0.8498`), and pure-modern Nested-CV NLL-opt blend **`E08_ens3` (`E06 + E07_tta + E08`)** reached **`0.8646` Nested Clean OOF / `0.8709` Public LB (NEW TEAM BEST)** while 5-model `E08_ens5` achieved **`0.8661` Clean OOF / `0.8699` LB**.
- **`convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320`** *(ConvNeXt-Large `200.1M`, CLIP LAION-2B general vision-language pretraining fine-tuned on ImageNet-12k/1k via `timm`, trained at native `256 x 256` — zero external/space data)*:
  - **Usage**: Executed in **`E11a`** (`13_E11a_convnext_large_clip_noisy_student.ipynb`, `done` on NVIDIA L4) as Gen-1 Semi-Supervised Soft Noisy Student (`domain_shift_v5`, 2-Stage Head-Warmup + 13-depth `LLRD=0.88`, `12v MS-D4-TTA`): achieved **`0.8621` Clean OOF (`Full-8v 0.8639`) / `0.8752` Public LB** standalone and **`0.8757` Public LB** in 5-model `E11a_g25`.
- **`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`** *(EVA-02-Large `304.2M`, Masked Image Modeling 38M + CLIP general-domain pretraining fine-tuned on ImageNet-22k/1k via `timm`, trained at `280 x 280` — zero external/space data)*:
  - **Usage**: Executed in **`E11b`** (`14_E11b_eva02_large_noisy_student.ipynb`, `done` on NVIDIA L4) as Gen-2 Soft Noisy Student (`domain_shift_v5b`, `drop_path=0.25`, 26-tier `LLRD=0.90`, `Opt-MS12`): achieved **`0.8746` Clean OOF / `0.8782` Norm / `0.8748` Public LB** standalone (`std=0.0037`) and lifted 6-model `E11b_s6` to **`0.8769` Public LB (`#4 / 149`)**.
- **`vit_large_patch14_reg4_dinov2.lvd142m`** *(DINOv2 ViT-L/14 with 4 Register Tokens `304.4M`, Meta LVD-142M pure self-supervised general-domain pretraining via `timm`, trained at `252 x 252` — zero external/space data)*:
  - **Usage**: Executed in **`E11c`** (`15_E11c_dinov2_large_noisy_student.ipynb`, `done` on NVIDIA L4) as Gen-3 Soft Noisy Student (`domain_shift_v5b`, `L4 Fast Engine v4` + `torch.compile`, `Opt-MS12`): achieved **`0.8663` Clean OOF / `0.8720` Public LB** (`0.9020` on `[0,398)`) standalone and pushed 7-model `E11c_s7` to **`0.8785` Public LB (`#3 / 154` PODIUM)**.
- **`swinv2_large_window12to16_192to256.ms_in22k_ft_in1k`** *(Swin Transformer V2 Large `196.7M`, general-domain ImageNet-22k -> ImageNet-1k via `timm`, trained at native `256 x 256` — zero external/space data)*:
  - **Usage**: Executed in **`E11d`** (`16_E11d_swinv2_large_noisy_student.ipynb`, `done` on NVIDIA L4) as Gen-3 Soft Noisy Student (`domain_shift_v5b`, `L4 Fast Engine v4` eager + `cpb_mlp` FP32 guard): achieved **`0.8621` Clean OOF / `0.8689` Public LB** (`#1` sharp `[2255,inf) = 0.8770`, fixes `66` `E11b_s6` errors) and **`0.8732` Clean OOF / `0.3583 NormNLL` / `0.8775` Public LB (`+0.0006` over `E11b_s6`!)** in 7-model `E11d_s7`.

---

## 3. Open-Source Software Libraries, Infrastructure & External Tools

### Core Python & Deep Learning Stack
> *Exact GPU runtime versions verified on Google Colab Pro (`NVIDIA L4`, CUDA `13.0`) via `src.config.log_runtime_versions()` during `E04`–`E08` (`05_experiments/E08_swinv2_base_256/gpu_runtime_versions.json`).*

- **`Python`**: `3.13.16` (Google Colab Pro GPU runtime)
- **`PyTorch`**: `2.14.1+cu130` (`CUDA 13.0`, `torch.bfloat16` mixed precision on `NVIDIA L4` via `torch.amp.autocast`) & **`torchvision`**: `0.29.1+cu130` — model training, AdamW, cosine LR scheduling, `ColorJitter`, `GaussianBlur`, `RandomErasing`, and functional transforms.
- **`timm`**: `1.0.31` — pretrained vision model loading (`vit_base_patch14_dinov2.lvd142m`, `vit_large_patch14_reg4_dinov2.lvd142m`, `convnext_small.fb_in22k_ft_in1k`, `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320`, `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`, `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`, `convnextv2_base.fcmae_ft_in22k_in1k_384`, `caformer_s36.sail_in22k_ft_in1k_384`, `swinv2_base_window12to16_192to256.ms_in22k_ft_in1k`, `swinv2_large_window12to16_192to256.ms_in22k_ft_in1k`) with `drop_path_rate` and dynamic CLIP/ImageNet data-config resolution.
- **`OpenCV` (`cv2`)**: `4.14.0` (Colab GPU runtime; `5.0.0` on CPU probe) — reflect-padded affine transformations (`cv2.warpAffine` with `cv2.BORDER_REFLECT_101` in `RandomReflectAffine`), `COLORMAP_INFERNO` Grad-CAM overlays, and Laplacian sharpness diagnostics.
- **`scikit-learn`**: `1.6.1` — Weighted F1 metric (`f1_score(..., average='weighted')`), `StratifiedGroupKFold`, confusion matrices, `log_loss`, `TSNE`, `NearestNeighbors`.
- **`NumPy`**: `2.4.6` | **`pandas`**: `2.2.3` | **`SciPy`**: `1.16.3` (`scipy.optimize.minimize`) | **`Pillow` (`PIL`)**: `11.3.0`.
- **`Matplotlib`**: `3.10.0` | **`Seaborn`**: `0.13.2` | **`tqdm`** (`>=4.66.0`) — diagnostic visualization, confusion matrices, learning curves, training progress bars.

### Compute, Collaboration & Authoring Platforms
- **`Google Colab Pro`** (`NVIDIA L4` GPU, CUDA `13.0`, `torch.bfloat16` AMP): Cloud GPU execution environment for EDA and 5-fold training/inference.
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
- **`2026-11-25` — Shared Logging Utilities, `ORAL_STUDY_GUIDE.md` & Living-Files Sync Protocol**:
  - *Maintained by*: `Gabriele Martorano` | *AI Assistant*: `Google Antigravity`
  - *Tools Used*: `log_runtime_versions()` (`src/config.py`), `plot_training_curves()` (`src/metrics.py`), `ORAL_STUDY_GUIDE.md`, and 6-item Mandatory Living Files Sync Checklist across `PROJECT_CONTEXT.md` & `README.md`.
- **`2026-11-25` — Colab Runtime Version Snapshot, Retroactive `learning_curves.png` & Native Google Docs Conversion**:
  - *Executed by*: `Gabriele Martorano` | *AI Assistant*: `Google Antigravity`
  - *Tools Used*: `colab_runtime_versions.json`, `learning_curves.png` (`E01`/`E02a`/`E03`), `pandoc` (`GFM -> DOCX -> Google Doc`).
- **`2026-11-26` — `E04` (`06_E04_explainability_and_error_audit.ipynb`, Executed on NVIDIA L4 — `done`)**:
  - *Executed by*: `Gabriele Martorano` | *AI Assistant*: `Google Antigravity` (`src/explainability.py`, calibration audit, visual Grad-CAM/t-SNE inspection & archive)
  - *Models / Tools Used*: `convnext_small.fb_in22k_ft_in1k` (`timm 1.0.31`, zero retraining), `PyTorch 2.14.1+cu130` (`CUDA 13.0`, `NVIDIA L4`) Grad-CAM + 8-view $D_4$ Augmented Grad-CAM, `SciPy 1.16.3`, `scikit-learn 1.6.1`, `OpenCV 4.14.0`, `Google Colab Pro`.
- **`2026-11-26` — `E05` & `E05_ens` (`07_E05_eva02_base_336.ipynb`, `done` — Public LB = `0.8533` / `0.8635` NEW BEST)**:
  - *Executed by*: `Gabriele Martorano` / `Luca Lorusso` / `Daria Mangia` | *AI Assistant*: `Google Antigravity` (`mixup_batch`, dynamic CLIP mean/std support in `src/augmentations.py`, `E05` ViT+Ensemble notebook & post-run forensic audit)
  - *Models / Tools Used*: `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` (`timm 1.0.31`, `@336`), `PyTorch 2.14.1+cu130` (`CUDA 13.0`, `bfloat16`), `torchvision 0.29.1+cu130`, `OpenCV 4.14.0`, `scikit-learn 1.6.1`, `Google Colab Pro` (`NVIDIA L4`), Nested-CV `E03+E05` geometric log-prob ensemble.
- **`2026-11-26` — `E06` & `E06_ens3` (`08_E06_convnextv2_base_288.ipynb`, `done` — Public LB = **`0.8672`** / `0.8659`, `#2 / 68` teams)**:
  - *Executed by*: `Gabriele Martorano` / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (`RandomChannelPermutation` & `domain_shift_v3` in `src/augmentations.py`, `preload_images_to_ram` in `src/dataset.py`, L4 Fast Engine v2 `channels_last` + `torch.compile`, post-run audit & `E07` plan)
  - *Models / Tools Used*: `convnextv2_base.fcmae_ft_in22k_in1k_384` (`timm 1.0.31`, `@288`), `PyTorch 2.14.1+cu130` (`CUDA 13.0`, `bfloat16`, `torch.compile`), `SciPy 1.16.3` (`minimize_scalar`), `torchvision 0.29.1+cu130`, `OpenCV 4.14.0`, `Google Colab Pro` (`NVIDIA L4`).
- **`2026-11-27` — `E07`, `E07_ens2`, `E07_ens4` & `E07b` (`09_E07_caformer_s36_384.ipynb` & `09b_E07_tta_audit_and_nll_blend.ipynb`, `done` — Public LB = `0.8574` / `0.8683` / **`0.8690`** / `0.8678` / `0.8674`, `#2 / 79` teams)**:
  - *Executed & Submitted by*: `Gabriele Martorano` / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (`E07` L4 Fast Engine v2 notebook, `src/ensembling.py` modular Nested-CV smooth-NLL engine, standalone `09b_E07_tta_audit_and_nll_blend.ipynb` reproducible CPU audit, sharpness-regime `lap < 398` / `< 712` & `NormTPr` correlation forensic diagnosis, & upgraded `E08` `domain_shift_v4` + `ShiftedVal_v2` proposal)
  - *Models / Tools Used*: `caformer_s36.sail_in22k_ft_in1k_384` (`timm 1.0.31`, native `@384`), `PyTorch 2.14.1+cu130` (`CUDA 13.0`, `bfloat16`, `channels_last`, `torch.compile`), `SciPy 1.16.3` (`minimize_scalar`, Pearson/Spearman diagnostics), `domain_shift_v3`, `Google Colab Pro` (`NVIDIA L4`).
- **`2026-11-27` — `E08`, `E08_ens3` & `E08_ens5` (`10_E08_swinv2_base_256.ipynb`, `done` — Public LB = `0.8622` / **`0.8709`** / `0.8699`)**:
  - *Executed & Submitted by*: `Gabriele Martorano` / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (`RandomDownscaleBlur`, `domain_shift_v4`, `ShiftedVal_v2` in `src/augmentations.py`; `compute_test_aligned_sample_weights` & `run_nested_cv_test_aligned_nll_blend` in `src/ensembling.py`; native `CC >= 8.0` BF16 guard in `src/config.py`; eager NCHW `10_E08_swinv2_base_256.ipynb`, post-run forensic audit & `ORAL_STUDY_GUIDE.md` Expected/Why/Obtained study cards)
  - *Models / Tools Used*: `swinv2_base_window12to16_192to256.ms_in22k_ft_in1k` (`timm 1.0.31`, native `@256`), `PyTorch 2.14.1+cu130` (`CUDA 13.0`, native `bfloat16`), `SciPy 1.16.3` (`minimize_scalar`), `domain_shift_v4`, `ShiftedVal_v2`, `Google Colab Pro` (`NVIDIA L4`).
- **`2026-11-28` — `E09`, `E09_ens4`, `E09_ens5` & `E09b` (`11_E09_eva02_base_336_v4.ipynb` & `11b_E09b_forensic_deep_audit_and_lab.ipynb`, `done` — Public LB = `0.8619` / `0.8713` / `0.8709` / `0.8713` / **`0.8720` NEW BEST, `#5 / 116`**)**:
  - *Executed & Submitted by*: `Gabriele Martorano` / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (clean No-MixUp `EVA-02-Base @336 v4` `0.8619` LB & `#1` on `lap [0,398)` = `0.8824`; `E09b` blind/labeled Confident Mistakes audit, 2D Radial FFT `92.7px`/`179.4px` spectrum, zero-retraining Multi-Scale OOF probe `+0.0025` Triad, & `E09b_g2p` **2-Regime Sharpness Gating + De-Biased Bayes Prior Shift `alpha=0.25`** -> **`0.8720` LB**)
  - *Models / Tools Used*: `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` (`timm 1.0.31`, `@336`), `convnextv2_base` (`@288`), `caformer_s36` (`@384`), `swinv2_base` (`@256`), `vit_base_patch14_dinov2.lvd142m` embeddings, `PyTorch 2.14.1+cu130` (`CUDA 13.0`), `SciPy 1.16.3`, `scikit-learn 1.6.1`, `Google Colab Pro` (`NVIDIA L4` / `Tesla T4`).
- **`2026-11-29` — `E10` (`12_E10_multiscale_tta_and_teacher_pool.ipynb`, `done` on NVIDIA L4 — Public LB = **`0.8721` NEW BEST** / `0.8713` / `0.8711`)**:
  - *Prepared by*: `Gabriele Martorano` / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (GPU-batched 12–14-view Multi-Scale `D4` TTA inference engine for `E06–E09` with resumable per-fold Drive caching, Nested-CV per-model scale fusion, 2-Regime Gated Quartet + `alpha=0.25` Prior Shift export, Gold-Standard `E10` Soft Pseudo-Label Teacher Pool & `ADVICE 28/11` train noise weights)
  - *Models / Tools Used*: Saved `E06/E07/E08/E09` checkpoints (`timm 1.0.31`, zero retraining), `PyTorch 2.14.1+cu130` (`F.interpolate` bicubic/bilinear GPU antialiasing), `SciPy 1.16.3`, `scikit-learn 1.6.1`, `Google Colab Pro` (`NVIDIA L4`).

- **`2026-11-30` — `E11a` (`13_E11a_convnext_large_clip_256_student_v5.ipynb`, `done` on NVIDIA L4 — Public LB = **`0.8752` standalone / `0.8755` Static5 / `0.8757` Gated2-5 NEW BEST `#5 / 142`**)**:
  - *Executed & Submitted by*: `Gabriele Martorano` & `Luca Lorusso` / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (`domain_shift_v5` with `RandomSkyPedestalGamma`, `RandomMultiScaleCrop`, `GRB`-biased `RandomChannelPermutation`; clean L4-safe 2-stage Head-Warmup + 13-depth ConvNeXt `LLRD=0.88` + stage gradient checkpointing `5.09 GB` peak VRAM + full `14,731` Soft Pseudo-Label cyclic Noisy Student + 12-view Multi-Scale `D4` TTA & live 5-model Static/Gated2 Nested-CV blend; confirmed 100% rule-compliant per Nov 29–30 `AIRLab Official` Kaggle Discussion rulings `762863`/`762864`/`762930`)
  - *Models / Tools Used*: `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320` (`timm 1.0.31`, `200.1M`, native `@256`, general-domain LAION-2B CLIP + IN12k/1k, zero external/space data), `PyTorch 2.14.1+cu130` (`CUDA 13.0`, `bfloat16`), `OpenCV 4.14.0`, `SciPy 1.16.3`, `scikit-learn 1.6.1`, `Google Colab Pro` (`NVIDIA L4`, `~40 min/fold`).
- **`2026-11-30` — `E11b` (`14_E11b_eva02_large_mim38m_280_student_v5b.ipynb`, `done` on NVIDIA L4 — Public LB = `0.8748` standalone / `0.8767` Gated2-6 / **`0.8769` Static6 NEW BEST `#4 / 149`**)**:
  - *Executed & Submitted by*: `Gabriele Martorano` (Folds 0–2 + Cell 5) & `Ludovico Odoardi` (Folds 3–4 via `L4 Fast Engine v3` `grad_ckpt=0 + torch.compile + fused AdamW + _foreach_ EMA`, cutting epoch time `391s -> 198s` with 100% mathematical parity!) / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (center-galaxy-safe `domain_shift_v5b` honoring `AIRLab Official 762918`, unchained regularization honoring `ADVICE 01/12`, 2-Stage Head-Warmup + 26-Tier `LLRD=0.90` honoring `ADVICE 30/11`, Gen-2 Cross-Architecture Distillation from `0.8757 / 0.3717 NormNLL` Teacher, 12-view MS-TTA + Nested-CV learned scale fusion on `E11a`/`E11b` + continuous BFGS 6-model Static & Gated2 ensembling; rule compliance re-confirmed via `AIRLab Official 763281`)
  - *Models / Tools Used*: `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` (`timm 1.0.31`, `304M`, near-native `@280`, general-domain MIM-38M + IN22k/1k, zero external/space data), `PyTorch 2.14.1+cu130` (`CUDA 13.0`, `bfloat16`, `torch.compile`), `OpenCV 4.14.0`, `SciPy 1.16.3`, `scikit-learn 1.6.1`, `Google Colab Pro` (`NVIDIA L4`).
- **`2026-12-01` — `E11c` & `E11d` (`15_E11c_dinov2_large_noisy_student.ipynb` & `16_E11d_swinv2_large_noisy_student.ipynb`, `done` — Public LB = `0.8720` `E11c` solo / **`0.8785` `E11c_s7` PODIUM `#3 / 154`!**; `E11d` `0.8689` solo / `0.8775` `E11d_s7`) + Pre-Delivery Code/Docs Polish**:
  - *Executed & Verified by*: `Ludovico Odoardi` (`E11c`, `E11d`), `Daria Mangia` (`E11d`/`E11d_s7` submissions) & `Gabriele Martorano` (cleanup, renaming, docs & `README`/`ORAL_STUDY_GUIDE` overhaul) / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (`L4 Fast Engine v4` execution, `E11c`+`E11d` archival, sanitization & human-readable renaming of all `18` canonical notebooks across GitHub & Drive preserving executed outputs, visual `README.md` diagrams/tables, and rewritten Italian `docs/ORAL_STUDY_GUIDE.md`)
  - *Models / Tools Used*: `vit_large_patch14_reg4_dinov2.lvd142m` (`timm 1.0.31`, `304M`, `@252`, Meta LVD-142M self-supervised with 4 register tokens) and `swinv2_large_window12to16_192to256.ms_in22k_ft_in1k` (`timm 1.0.31`, `197M`, `@256`, general-domain IN22k/1k, zero external/space data), `PyTorch 2.14.1+cu130` (`CUDA 13.0`, `bfloat16`), `SciPy 1.16.3`, `scikit-learn 1.6.1`, `Matplotlib 3.10.0`, `Google Colab Pro` (`NVIDIA L4`).
- **`2026-12-01` — `E12a` (`17_E12a_super_ensemble_gating_and_calibration.ipynb`, `ready` for Colab execution)**:
  - *Prepared by*: `Gabriele Martorano` / `Team TheRegressors` | *AI Assistant*: `Google Antigravity` (zero-retraining Nested 5-Fold CV + `ShiftedVal_v2` meta-ensemble lab combining all 4 `Large` families `E11a–E11d` and full 8-model pool `E06–E09 + E11a–E11d` via regularized `GRB/Non-GRB` regime gating, zero-bias Per-Class `W`-only calibration, controlled negative ablations, 3 submission CSV exports, & Gen-4 Super-Teacher pool; E2E-tested locally in both `src/` and standalone fallback modes with `pyflakes=0`)
  - *Models / Tools Used*: Cached `E06..E11d` OOF/test/shifted probability tensors, `SciPy 1.16.3` (`BFGS`, `L-BFGS-B`, `minimize_scalar`), `scikit-learn 1.6.1` (`f1_score`, `log_loss`, `LogisticRegression` negative ablation), `Matplotlib 3.10.0`.
