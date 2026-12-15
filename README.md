# 🌌 Galaxy Morphology Classification — AN2DL Challenge (A.Y. 2026-2027)


[![Portfolio](https://img.shields.io/badge/Portfolio-gabrielemartorano04.github.io-d95d16?style=flat-square)](https://gabrielemartorano04.github.io/)
[![Rank](https://img.shields.io/badge/Rank-2nd_%2F_176_Teams-111318?style=flat-square)](#)
[![Weighted F1](https://img.shields.io/badge/Weighted_F1-0.8895-262a34?style=flat-square)](#)
[![Stack](https://img.shields.io/badge/Stack-PyTorch_%7C_timm-3f4654?style=flat-square)](#)

> **Course:** Artificial Neural Networks and Deep Learning (AN2DL, A.Y. 2026–2027) · **Institution:** Politecnico di Milano (DEIB) · **Team:** TheRegressors · **Result:** **#2 / 176 teams** (`0.8895` Private LB Weighted F1)

This repository contains the official technical report [`AN2DL_TheRegressors_Report.pdf`](AN2DL_TheRegressors_Report.pdf), modular PyTorch codebase, and 35 executed notebooks developed by **Team TheRegressors** for the **Artificial Neural Networks and Deep Learning (AN2DL) 2026–2027 Image Classification Challenge** at Politecnico di Milano. The task classifies `256×256` RGB telescope captures into **10 galaxy morphology classes** from 4,328 labeled training images and 14,736 unlabeled test images evaluated by **Support-Weighted F1**.

By pairing DINOv2 embedding forensics and domain-shift augmentation with **Warmup–Stable–Decay (WSD)** multi-layer fine-tuning, iterative **Noisy Student** self-training across seven distinct vision and vision-language paradigms (`ConvNeXt-Large CLIP`, `SigLIP 2`, `DINOv3 ConvNeXt-L & ViT-L`, `EVA-02-Large @448`, `PE-Core-Large @336`, and Apple `AIMv2-Large @336`), Pareto-constrained **24-view $D_4+D_8$ Test-Time Augmentation**, calibrated stacking (`StackerV2`), and zero-parameter **Bayes-optimal Weighted-F1 inference**, our final dual-slot **E16** selection achieved **0.8895 Private LB** (**#2 / 176 teams**, `0.8888` Public LB, zero rank shakeup).

* **University:** Politecnico di Milano — Department of Electronics, Information and Bioengineering (DEIB)
* **Course:** Artificial Neural Networks and Deep Learning (AN2DL)
* **Professors:** Prof. Matteo Matteucci, Prof. Giacomo Boracchi, Dr. Eugenio Lomurno, Dr. Alberto Archetti
* **Team:** TheRegressors
* **Authors:** [Luca Lorusso](https://github.com/Luc4Lo), [Daria Mangia](https://github.com/dariamangia), [Gabriele Martorano](https://github.com/gabrielemartorano04), and [Ludovico Odoardi](https://github.com/LudovicoOdo)
* **Technical Report:** [`AN2DL_TheRegressors_Report.pdf`](AN2DL_TheRegressors_Report.pdf)
* **Best Result:** **0.8895** Kaggle Private LB (**#2 / 176 teams**, `0.8888` Public LB, `+0.0007` generalization lift, `JointNLL = 0.33929`, `ECE = 0.0158`)

---

## 🎯 Project Overview

Severe distribution shifts between the training archive and the test stream (heavy optical defocus, color/channel shifts, and training-only speckle/outlier artifacts) caused standard ImageNet fine-tuning (`E01`, `0.8289` LB) to rely on spurious background and color cues. Our solution pairs the full empirical narrative in [`AN2DL_TheRegressors_Report.pdf`](AN2DL_TheRegressors_Report.pdf) with reproducible code organized across three core pillars:

1. **Forensic Cleaning & Leakage-Free Validation (`01`–`02`, `src/build_frozen_folds.py`):** Identifies out-of-distribution training aliens, blank frames, near-duplicate clusters ($\cos \ge 0.990$), and train–test covariate shifts (`splits/folds.csv`).
2. **Domain-Shift Training & Multi-Family Noisy Students (`E03`–`E15c`):** Suppresses color and noise shortcuts via calibrated optical augmentations (`+0.0318` LB in `E03`), then scales self-training across seven complementary CNN, ViT, MIM, contrastive, and autoregressive backbones strictly using general-domain `timm` pretraining (zero external astronomy datasets or space-pretrained weights).
3. **Pareto 24-View $D_4+D_8$ Stacking & Private-LB Two-Slot Hedging (`E15a`–`E16`):** Fuses 16 multiscale $D_4$ and 8 diagonal $D_8$ views under Pareto `JointNLL` gating, winsorized `StackerV2`, Bayes-optimal Weighted-F1 decoding, and an orthogonal zero-forensic hedge (`NoFor`) for robustness across the 40%→60% Public/Private test split.

### Dataset Forensics & Domain Shift

Exploratory analysis and DINOv2 embedding clustering (`notebooks/01_eda_and_forensics/`) uncovered five critical anomalies shaping our validation protocol:

1. **Out-of-Distribution Outliers (`332` training frames):** Visual outliers absent from the test set with near-random label accuracy (`~9.3%–9.9%`), disproportionately affecting rare Class 4 (`32.5%`). Excluded alongside `1` blank frame to establish a fixed **3,995-image clean validation pool**.
2. **Near-Duplicate Clusters & Conflicts:** Identified `190` near-duplicate connected components ($\cos \ge 0.990$), including `3` pairs with conflicting labels dropped from training only (`3,989` clean training images).
3. **Training-Only Speckle Noise Shortcut:** High-speckle images (`hotpixel_mean > 12`, `734` training frames) concentrate (`99.7%`) in `{C2, C3, C5, C6}` yet represent only `0.13%` of test images. We tracked both the `3,995` clean pool and its **3,261-image normal-noise validation subset** (`NormNLL`) paired with a synthetic shifted twin (`ShiftedVal_v2`).
4. **Channel Permutations & Color Shifts (`40.6%`):** Test frames frequently exhibit magenta/green/cyan casts and channel swaps, causing baseline `E02a` models to attend to peripheral color artifacts rather than galactic structure.
5. **Optical Defocus (`48×` Ratio) & Background Drift:** Test images are significantly blurrier with a $-3.58\sigma$ shift in raw sky background intensity (`bg_r_med`), prompting physical downscale blur training and exclusion of raw background intensity from `StackerV2`.

![Grad-CAM Domain-Shift Comparison](results/figures/fig_gradcam_e02a_vs_e03.jpg)
*Augmented $D_4$ Grad-CAM comparison on color-shifted test galaxies (`E02a` middle vs. `E03` right): domain-shift training redirects attention from color tint onto twin nuclei (`test_01047`) and central galactic bars (`test_10750`, `test_09255`).*

---

## 🛠️ Tech Stack & Compute Setup

| Component | Tools & Versions |
| :--- | :--- |
| **Deep Learning** | `PyTorch 2.14.1+cu130` (CUDA `13.0`), `torchvision 0.29.1+cu130`, `timm 1.0.31` |
| **Language & Vision** | `Python 3.13.16` (`3.13.18` CPU meta-selection), `OpenCV 4.14.0`, `Pillow 11.3.0` |
| **Scientific & ML** | `NumPy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.6.1`, `SciPy 1.16.3` |
| **Visualization** | `Matplotlib 3.10.0`, `Seaborn 0.13.2` |
| **Compute & Workflow** | Google Colab Pro (`NVIDIA L4`, `A100`, `Tesla T4`), Google Drive, Google Sheets, GitHub, Kaggle, Overleaf |

---

## 📂 Repository Structure

```text
.
├── AN2DL_TheRegressors_Report.pdf                       # Final 3-page (+ references & appendices) IEEE/LaTeX technical report
├── README.md
├── requirements.txt
├── src/                                                 # Shared modular PyTorch training, TTA & evaluation package
│   ├── config.py                                        # Seeding, AMP/bfloat16 GPU tiering, Drive SSD unpacking & GitHub sync
│   ├── dataset.py                                       # Contiguous RAM image preloading & leakage-checked fold loaders
│   ├── augmentations.py                                 # Domain-shift transforms (v2–v6), ShiftedVal_v2 & D4 TTA
│   ├── explainability.py                                # Augmented D4 Grad-CAM & Nested-CV temperature scaling
│   ├── ensembling.py                                    # BFGS NLL calibration & gating/blending helpers
│   ├── metrics.py                                       # Support-Weighted F1, OOF diagnostics & confusion matrices
│   └── build_frozen_folds.py                            # Leakage-free 5-fold StratifiedGroupKFold split generator
├── splits/
│   └── folds.csv                                        # Fixed 5-fold split keeping near-duplicate clusters grouped
├── notebooks/                                           # 35 fully executed Colab/Jupyter notebooks grouped by phase
│   ├── 01_eda_and_forensics/                            # 01–02: EDA, anomaly discovery & DINOv2 duplicate forensics
│   ├── 02_baselines_and_base_quartet/                   # 03–12: E01–E03 baselines, E04 Grad-CAM, E05–E09 quartet & E10 teacher
│   ├── 03_large_noisy_students/                         # 13–23: E11–E13c Large Noisy Students & E13a Bayes-optimal W-F1
│   ├── 04_dense_wsd_students/                           # 24–29: E13d–E14e WSD + MultiLayerDenseHead Core6 pillars
│   └── 05_d8_tta_aimv2_and_final_selection/             # 30–33: E15a–E15c diagonal D8 / AIMv2 & E16 final two-slot tournament
└── results/
    ├── eda/                                             # KS domain-shift table & forensic JSON summaries
    ├── experiments/                                     # Per-experiment config.json, metrics.json & runtime logs (E01–E16)
    └── figures/                                         # Report figures (Grad-CAM, pipeline, progression & confusion matrix)
```

### How to Read This Codebase

* **Start with [`AN2DL_TheRegressors_Report.pdf`](AN2DL_TheRegressors_Report.pdf)** at the repository root for the concise experimental narrative, Tables 8–9, and visual diagnostics.
* **Shared Utilities (`src/`):** All training and evaluation notebooks import directly from `src/` so dataset loading, fold invariants (`splits/folds.csv`), domain-shift augmentations, and OOF Weighted-F1 / JointNLL calculations remain identical across stages.
* **Chronological Notebooks (`notebooks/01_...`–`05_...`):** Every notebook retains full cell execution outputs (training logs, calibration curves, OOF scores, and plots). Checkpoints and `.npy` probability caches are archived on Google Drive (`05_experiments/`), while all training, TTA, and meta-stacking code is self-contained across `notebooks/` and `src/`.

---

## 🧠 How It Works (Methodology & Pipeline)

![Pipeline Overview](results/figures/fig_pipeline_overview.png)

* **Leakage-Free 5-Fold CV (`splits/folds.csv`):** Groups every near-duplicate cluster ($\cos \ge 0.990$) inside a single fold and optimizes model selection via $\mathrm{JointNLL} = 0.5\,\mathrm{NLL}_{\mathrm{norm}} + 0.5\,\mathrm{NLL}_{\mathrm{shift}}$ across the `3,261`-image normal-noise subset and synthetic `ShiftedVal_v2`.
* **Domain-Shift Recipe (`E03+`):** Applies reflect-padded affine geometry, center-preserving multiscale crops, physical downscale blur, channel permutations, full hue rotation, additive noise, label smoothing, and `EMA` weight averaging.
* **WSD Schedule & Noisy-Label Defenses (`E13d–E15c`):** Pairs `MultiLayerDenseHead` (fusing intermediate transformer/CNN stages with final embeddings) with Warmup–Stable–Decay (`WSD`) scheduling, `JointNLL`-triggered 3-epoch cosine cooldown, greedy top-4 EMA weight soups, confident-learning sample down-weighting, and smoothed soft pseudo-labels (`14,731` unlabeled test targets).
* **Pareto 24-View $D_4+D_8$ Fusion & Dual-Slot Hedging (`E15a–E16`):** Combines 16 multiscale $D_4$ views with 8 reflection-padded diagonal $D_8$ views under Pareto `JointNLL` gating (adopted on `7/7` models), `StackerV2` with Winsorized (`5th–95th` percentile) $\log(1+\mathrm{lap})$ covariates (`zero bg_r_med`), Bayes-optimal Weighted-F1 inference (`d = 1.00`), and a 44-candidate meta-tournament pairing `E16 Slot 1` (`Core6 LR WinLap`) with `E16 Slot 2` (`Core6 LR NoFor`, zero forensic covariates).

---

## 🏆 Key Results & Benchmarks

### Core7 High-Resolution Backbones (E12d–E15c)

| ID | Backbone (`timm`) | Res. | Params | Pretraining | Clean OOF | NormNLL ($D_4 \to D_8$) | Solo Public LB |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`E12d`** | `convnext_large_mlp.clip_laion2b...` | `384` | `199M` | `LAION-2B CLIP` | `0.8716` | `0.3573 → 0.3549` | `0.8772` |
| **`E13d`** | `vit_so400m_patch16_siglip_384.v2_webli` | `384` | `428M` | `WebLI-10B` | `0.8790` | `0.3591 → 0.3596` | `0.8818` |
| **`E14b`** | `convnext_large.dinov3_lvd1689m` | `384` | `196M` | `LVD-1689M (7B)` | `0.8806` | `0.3602 → 0.3575` | `0.8843` |
| **`E14c`** | `vit_large_patch16_dinov3.lvd1689m` | `384` | `303M` | `LVD-1689M SSL` | `0.8775` | `0.3570 → 0.3547` | `0.8809` |
| **`E14d`** | `eva02_large_patch14_448.mim_m38m...` | `448` | `304M` | `MIM-38M + CLIP` | **`0.8823`** | `0.3585 → 0.3576` | `0.8820` |
| **`E14e`** | `vit_pe_core_large_patch14_336.fb` | `336` | `316M` | `Meta PE-Core` | `0.8798` | **`0.3506 → 0.3492`** | **`0.8877`** |
| **`E15c`** | `aimv2_large_patch14_336.apple_pt_dist` | `336` | `310M` | `Autoreg. AIMv2` | `0.8731` | `0.3668 → 0.3667` | `0.8818` |

### Experimental Progression (E01 → E16)

| Milestone | Description | Offline Clean W-F1 | Public LB | Private LB |
| :--- | :--- | :---: | :---: | :---: |
| **`E01`** | Baseline `ConvNeXt-Small @256` on unfiltered training folds | `0.8376 ± 0.0115` | `0.8289` | `0.8340` |
| **`E02a`** | Cleaned training folds (`3,989` images, uniform weights) | `0.8436 ± 0.0132` | `0.8301` | `0.8270` |
| **`E02b`** | Inverse duplicate-group weighting *(rejected ablation)* | `0.8391 ± 0.0094` | `0.8274` | `0.8267` |
| **`E03`** | Domain-shift recipe + EMA + 8-view $D_4$ TTA | `0.8549 ± 0.0088` | `0.8619` | `0.8645` |
| **`E05 / E09`** | `EVA-02-Base @336` (MixUp removed in `E09`) | `0.8434 → 0.8528` | `0.8533 → 0.8619` | `0.8563 → 0.8654` |
| **`E09 ens4`** | Four-architecture base quartet (`E06 + E07 + E08 + E09`) | `0.8658 ± 0.0117` | `0.8713` | `0.8715` |
| **`E10`** | Multiscale teacher exporting `14,731` soft pseudo-labels | `0.8634` | `0.8721` | `0.8716` |
| **`E12a / E12d`** | Four-Large Noisy Student quartet (`384 px` CLIP upgrade) | `0.8757 → 0.8770` | `0.8789 → 0.8793` | `0.8801 → 0.8829` |
| **`E13a`** | Zero-parameter Bayes-optimal Weighted-F1 decision rule | `0.8801` | `0.8811` | `0.8835` |
| **`E13d`** | Regularized quartet (`SigLIP 2 @384`, DenseHead, WSD) | `0.8841` | `0.8840` | `0.8861` |
| **`E14a / E14d`** | Linear Prob-BMA + calibrated logistic `StackerV2` (7 models) | `0.8830 → 0.8856` | `0.8865 → 0.8866` | `0.8867 → 0.8876` |
| **`E15a`** | Zero-retrain 4-view diagonal $D_8$ TTA on 5 backbones | `0.8842` | `0.8876` | `0.8883` |
| **`E14e`** | `PE-Core-Large @336` (`0.8877` solo) + `Core6` $D_4$ `StackerV2` | `0.8829` | `0.8881` | `0.8883` |
| **`E15b Core6`** | `Core6` `24v D4+D8` linear blend + `StackerV2` + Bayes-Opt W-F1 | `0.8827` | `0.8887` | `0.8896` |
| **`E15c Core7`** | `AIMv2-Large @336` Gen-10 student (`Core7` `24v` `StackerV2`) | `0.8826` | `0.8887` | `0.8890` |
| **`E16 Slot 1`** | **`Core6` Pareto-`24v` `LR WinLap` ($C=0.03, a=0.30$) + BO ($d=1.00$)** | `0.8813` | **`0.8888`** | **`0.8895`** |
| **`E16 Slot 2`** | **`Core6` Pareto-`24v` Zero-Forensic `LR NoFor` Hedge + BO ($d=1.00$)** | `0.8816` | **`0.8888`** | **`0.8895`** |

> **Final Private Leaderboard Outcome (`60%` held-out test split):** Team **TheRegressors** finished **#2 / 176 teams** with **`0.8895` Private LB** (unchanged rank vs Public LB, `+0.0007` over `0.8888` Public LB on **both** `E16 Slot 1` and `E16 Slot 2`, leading `#3` `0.8877` by `+0.0018` and trailing `#1` `0.8903` by `-0.0008`). *(An unselected tournament variant, `E16 Slot 3 LR WinLap MultiC123`, scored `0.8899` Private / `0.8884` Public, still `#2` overall.)*

![Validation and Leaderboard Progression](results/figures/fig_progression_e01_e16.png)

### Error Analysis (E16 Slot 1)

Clean out-of-fold analysis of `E16 Slot 1` (`Core6 LR WinLap`, `n = 3,995`, `0.8813` Weighted F1, `0.8643` Macro F1) shows **463 total errors (11.59%)**, of which **426 (92.01%)** occur within the visually overlapping Hard-4 spiral subgroup `{C0, C5, C6, C7}` (`C6 → C5`: 57, `C0 → C7`: 41, `C5 → C6`: 37, `C6 → C7`: 35). All six remaining morphology classes exceed `0.875` F1 (`0.934`–`0.957` across C1, C2, C3, C8, and C9).

![Confusion Matrix and Per-Class F1](results/figures/fig_confusion_perclass_e16.png)

---

## 🚀 Getting Started (Setup & Reproducibility)

### 1. Check Python version

Ensure **Python 3.10+** (tested on `3.13.16` / `3.13.18`) is installed:

```bash
python3 --version
```

### 2. Clone the repository

```bash
git clone https://github.com/gabrielemartorano04/AN2DL_TheRegressors_26-27.git
cd AN2DL_TheRegressors_26-27
```

### 3. Create a virtual environment (Recommended)

* **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
* **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```

### 4. Install dependencies and verify package

```bash
pip install -r requirements.txt
python3 -m py_compile src/*.py
```

### 5. Running the Notebooks

1. Place the official competition archive (`an2dl2627.zip`) inside `01_data/` on Google Drive (or unpack to `LOCAL_DATA_DIR`).
2. Run training notebooks (`03_E01`–`32_E15c`) on Google Colab Pro (`L4` / `A100`), or inspect all pre-executed outputs directly inside `notebooks/01_...`–`05_...`.
3. Run [`33_E16_final_ensemble_selection_and_two_slot_hedging.ipynb`](notebooks/05_d8_tta_aimv2_and_final_selection/33_E16_final_ensemble_selection_and_two_slot_hedging.ipynb) on standard CPU to reproduce the 44-candidate meta-tournament and final two-slot test predictions.

---

## 📚 References

* Liu et al. (2022), *A ConvNet for the 2020s*, CVPR (`ConvNeXt`)
* Woo et al. (2023), *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders*, CVPR
* Liu et al. (2022), *Swin Transformer V2: Scaling Up Capacity and Resolution*, CVPR
* Fang et al. (2024), *EVA-02: A Visual Representation for Neon Genesis*, Image and Vision Computing
* Oquab et al. (2023), *DINOv2: Learning Robust Visual Features without Supervision*, arXiv:2304.07193
* Siméoni et al. (2025), *DINOv3*, arXiv:2508.10104
* Tschannen et al. (2025), *SigLIP 2: Multilingual Vision-Language Encoders*, arXiv:2502.14786
* Bolya et al. (2025), *Perception Encoder (`PE-Core`)*, arXiv:2504.13181
* Fini et al. (2025), *Multimodal Autoregressive Pre-training (`AIMv2`)*, CVPR
* Xie et al. (2020), *Self-Training with Noisy Student Improves ImageNet Classification*, CVPR
* Wortsman et al. (2022), *Model Soups*, ICML · Hu et al. (2024), *MiniCPM (WSD Schedule)* · Guo et al. (2017), *Calibration* · Selvaraju et al. (2017), *Grad-CAM*


---

<p align="center">
  Featured in <a href="https://gabrielemartorano04.github.io/"><strong>Gabriele Martorano's Engineering Portfolio</strong></a> ·
  <a href="https://www.linkedin.com/in/gabrielemartorano/">LinkedIn</a> ·
  <a href="https://github.com/gabrielemartorano04">GitHub</a>
</p>
