# Galaxy Morphology Classification — AN2DL Challenge (A.Y. 2026–2027)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-1.0.31-blue)](https://github.com/huggingface/pytorch-image-models)
[![Public LB](https://img.shields.io/badge/Kaggle%20Public%20LB-0.8888-1f4e79)](report/AN2DL_TheRegressors_Report.pdf)
[![Report](https://img.shields.io/badge/Technical%20Report-PDF-166534)](report/AN2DL_TheRegressors_Report.pdf)

End-to-end deep learning pipeline for 10-class galaxy morphology classification (`256×256` RGB images) developed for the **Artificial Neural Networks and Deep Learning (AN2DL) 2026–2027 Challenge** at Politecnico di Milano (DEIB). Combining forensic data cleaning, domain-shift augmentation, **Warmup–Stable–Decay (WSD)** multi-layer fine-tuning, iterative **Noisy Student** self-training across seven diverse vision and vision-language paradigms (`ConvNeXt-Large CLIP`, `SigLIP 2`, `DINOv3 ConvNeXt-L & ViT-L`, `EVA-02-Large @448`, `PE-Core-Large @336`, and Apple `AIMv2-Large @336`), Pareto-constrained **24-view $D_4+D_8$ Test-Time Augmentation**, calibrated stacking (**StackerV2**), and **zero-parameter Bayes-optimal Weighted-F1 decision inference**, our final two-slot **E16** selection reached **0.8888 Public LB** (`JointNLL = 0.33929`, `ECE = 0.0158`) alongside a **0.8888 Public LB** zero-forensic orthogonal hedge.

- **Institution:** Politecnico di Milano — Department of Electronics, Information and Bioengineering (DEIB)
- **Course:** Artificial Neural Networks and Deep Learning (A.Y. 2026–2027)
- **Team (`TheRegressors`):** Luca Lorusso, Daria Mangia, Gabriele Martorano, Ludovico Odoardi
- **Technical Report:** **[AN2DL_TheRegressors_Report.pdf](report/AN2DL_TheRegressors_Report.pdf)**

---

## Problem Overview & Forensic Data Analysis

The task classifies **14,736 test images** into **10 galaxy morphology classes** from a **4,328-image training set** evaluated by **Support-Weighted F1**:

$$\mathrm{F1}_{\mathrm{weighted}} = \sum_{c=0}^{9} \frac{n_c}{N} \cdot \mathrm{F1}_c$$

Exploratory visual analysis and DINOv2 embedding forensics (`01`–`02` notebooks) identified five dataset anomalies and train–test distribution shifts:

1. **Out-of-Distribution Outliers (`332` training frames):** Visual outliers absent from the test distribution with near-random label accuracy (~9.3%–9.9%), disproportionately corrupting rare Class 4 (`32.5%`). Excluded from both training and clean validation, yielding a fixed **3,995-image clean validation pool**.
2. **Blank Frames & Near-Duplicate Conflicts:** One uniform gray training frame, two blank test frames, and 190 visual near-duplicate groups ($\cos \ge 0.990$ in DINOv2 space), including 3 pairs with conflicting labels (removed from training only → **3,989 training images**).
3. **Training-Only Speckle Noise Shortcut:** High-speckle images (`hotpixel_mean > 12`, `734` training frames) concentrate (`99.7%`) in classes `{2, 3, 5, 6}` while accounting for only `0.13%` of test frames. We therefore evaluated models on both the full clean pool (`3,995`) and its **3,261-image normal-noise validation subset** (`Normal-noise Clean`).
4. **Channel Permutations & Color Shifts (`40.6%`):** Test frames show frequent magenta/green/cyan casts and non-RGB channel permutations, causing unaugmented models (`E02a`) to rely on peripheral color shortcuts rather than galaxy morphology.
5. **Optical Defocus (`48×` Ratio):** Sharpness distributions diverge strongly between normal-noise training images and blurred test images, paired with shifted sky background intensities (`bg_r_med`, $-3.58\sigma$ test shift).

![Grad-CAM Domain-Shift Comparison](docs/figures/fig_gradcam_e02a_vs_e03.jpg)
*Augmented $D_4$ Grad-CAM maps comparing `E02a` (center) against `E03` (right) on color-shifted test galaxies: domain-shift training redirects attention from color casts onto twin nuclei (`test_01047`) and central galactic bars (`test_10750`, `test_09255`).*

---

## End-to-End Methodology

![Pipeline Overview](docs/figures/fig_pipeline_overview.png)

- **Leakage-Free 5-Fold Stratified Group CV ([`splits/folds.csv`](splits/folds.csv)):** Keeps every visual near-duplicate cluster ($\cos \ge 0.990$) strictly inside one fold and evaluates calibration via $\mathrm{JointNLL} = 0.5\,\mathrm{NLL}_{\mathrm{norm}} + 0.5\,\mathrm{NLL}_{\mathrm{shift}}$ across the `3,261`-image normal-noise subset and synthetic shifted validation (`ShiftedVal_v2`).
- **Domain-Shift Training (`E03+`):** Reflect-padded affine transforms, center-preserving multiscale crops, physical bilinear/bicubic downscale blur, channel permutations, full-wheel hue shifts, sky-pedestal gamma jitter, additive noise, label smoothing, and exponential moving average (`EMA`) weights.
- **Architectural & Pretraining Diversity:** Combined CNNs, hierarchical Transformers, masked-image-modeling ViTs, and general-purpose contrastive VLMs using strictly general-domain `timm` pretraining (zero external astronomy datasets or space-specific weights).
- **WSD Schedule & Noisy-Label Defenses (`E13d–E14e`):** `MultiLayerDenseHead` fusing intermediate blocks with final features, Warmup–Stable–Decay (`WSD`) learning rate schedule with `JointNLL`-triggered 3-epoch cosine cooldown (`23–26` epochs), top-4 greedy EMA weight soups, confident-learning sample down-weighting, and smoothed soft pseudo-labels (`14,731` unlabeled test images, excluding five blank/extreme frames).
- **24-View $D_4+D_8$ TTA, Pareto Fusion & Two-Slot Selection (`E15a–E16`):** Combines 16 multiscale dihedral ($D_4$) views with 8 full diagonal ($D_8$) views under fold-wise Pareto `JointNLL` gating (`7/7` backbones adopted), temperature scaling, Winsorized (`5th–95th` percentile) $\log(1+\mathrm{lap})$ covariates in `StackerV2` (dropping OOD `bg_r_med`), zero-parameter Bayes-optimal Weighted-F1 inference (`d = 1.00`), and a 44-candidate 4-family meta-tournament selecting complementary primary (`WinLap`) and zero-forensic hedge (`NoFor`) Private-LB slots.

---

## Core7 High-Resolution Backbones (`E15b–E16`)

| ID | Backbone (`timm`) | Res. | Params | Pretraining | Clean OOF | NormNLL ($D_4 \to D_8$) | Solo LB |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`E12d`** | `convnext_large_mlp.clip_laion2b...` | `384` | `199M` | `LAION-2B CLIP` | `0.8716` | `0.3573 → 0.3549` | `0.8772` |
| **`E13d`** | `vit_so400m_patch16_siglip_384.v2_webli` | `384` | `428M` | `WebLI-10B` | `0.8790` | `0.3591 → 0.3596` | `0.8818` |
| **`E14b`** | `convnext_large.dinov3_lvd1689m` | `384` | `196M` | `LVD-1689M (7B)` | `0.8806` | `0.3602 → 0.3575` | `0.8843` |
| **`E14c`** | `vit_large_patch16_dinov3.lvd1689m` | `384` | `303M` | `LVD-1689M SSL` | `0.8775` | `0.3570 → 0.3547` | `0.8809` |
| **`E14d`** | `eva02_large_patch14_448.mim_m38m...` | `448` | `304M` | `MIM-38M + CLIP` | **`0.8823`** | `0.3585 → 0.3576` | `0.8820` |
| **`E14e`** | `vit_pe_core_large_patch14_336.fb` | `336` | `316M` | `Meta PE-Core` | `0.8798` | **`0.3506 → 0.3492`** | **`0.8877`** |
| **`E15c`** | `aimv2_large_patch14_336.apple_pt_dist` | `336` | `310M` | `Autoreg. AIMv2` | `0.8731` | `0.3668 → 0.3667` | `0.8818` |

---

## Key Experimental Milestones (`E01 → E16`)

| Milestone | Description | Offline Clean W-F1 | Public LB |
| :--- | :--- | :---: | :---: |
| **`E01`** | Baseline `ConvNeXt-Small @256` on unfiltered train | `0.8376 ± 0.0115` | `0.8289` |
| **`E02a`** | Cleaned training folds (`3,989` images, uniform weights) | `0.8436 ± 0.0132` | `0.8301` |
| **`E02b`** | Inverse duplicate-group weighting *(rejected ablation)* | `0.8391 ± 0.0094` | `0.8274` |
| **`E03`** | Domain-shift augmentations + EMA + 8-view $D_4$ TTA | `0.8549 ± 0.0088` | `0.8619` |
| **`E05 / E09`** | `EVA-02-Base @336` (MixUp removed in `E09`) | `0.8434 → 0.8528` | `0.8533 → 0.8619` |
| **`E09 ens4`** | Four-architecture base quartet | `0.8658 ± 0.0117` | `0.8713` |
| **`E10`** | Multiscale teacher + 14,731 soft pseudo-labels | `0.8634` | `0.8721` |
| **`E12a / E12d`** | Four-Large Noisy Student quartet (static 384 px CLIP upgrade) | `0.8757 → 0.8770` | `0.8789 → 0.8793` |
| **`E13a`** | Zero-parameter Bayes-optimal Weighted-F1 decision rule | `0.8801` | `0.8811` |
| **`E13d`** | Regularized quartet (`SigLIP 2 @384`, DenseHead, WSD) | `0.8841` | `0.8840` |
| **`E14a / E14d`** | Linear Prob-BMA + calibrated logistic `StackerV2` (7 models) | `0.8830 → 0.8856` | `0.8865 → 0.8866` |
| **`E15a`** | Zero-retrain 4-view diagonal $D_8$ TTA on 5 backbones | `0.8842` | `0.8876` |
| **`E14e`** | `PE-Core-Large @336` + `Core6` $D_4$ `StackerV2` | `0.8829` (`0.8798` solo) | `0.8881` (`0.8877` solo) |
| **`E15b Core6`** | `Core6` `24v D4+D8` Linear Blend + `StackerV2` + Bayes-Opt W-F1 | `0.8827` | `0.8887` |
| **`E15c Core7`** | `AIMv2-Large @336` Gen-10 student (`Core7` `24v` `StackerV2`) | `0.8826` (`0.8731` solo) | `0.8887` (`0.8818` solo) |
| **`E16 Slot 1`** | **`Core6` Pareto-`24v` `LR WinLap` ($C=0.03, a=0.30$) + BO ($d=1.00$)** | `0.8813` | **`0.8888`** |
| **`E16 Slot 2`** | **`Core6` Pareto-`24v` Zero-Forensic `LR NoFor` Hedge + BO ($d=1.00$)** | `0.8816` | **`0.8888`** |

![Validation and Leaderboard Progression](docs/figures/fig_progression_e01_e16.png)

---

## Error Analysis

Out-of-fold error analysis of `E16 Slot 1` (`Core6 LR WinLap`) on the `3,995`-image clean validation pool (`0.8813` Weighted F1, `0.8643` Macro F1) shows **463 total errors (11.59%)**, of which **426 (92.01%)** involve the ambiguous Hard-4 spiral subgroup `{C0, C5, C6, C7}` (`C6 → C5`: 57, `C0 → C7`: 41, `C5 → C6`: 37, `C6 → C7`: 35). All six remaining morphology classes achieve at least `0.875` F1 (`0.934`–`0.957` across C1, C2, C3, C8, and C9).

![Confusion Matrix and Per-Class F1](docs/figures/fig_confusion_perclass_e16.png)

---

## How to Read This Codebase

- **Shared Python Package (`src/`):** Contains all reusable logic imported by the notebooks: [`config.py`](src/config.py) (seeding, AMP/`bfloat16` & GPU tier detection, local SSD dataset unpacking), [`dataset.py`](src/dataset.py) (RAM image preloading & `folds.csv` leakage validation), [`augmentations.py`](src/augmentations.py) (domain-shift transforms, `ShiftedVal_v2`, and $D_4$ TTA), [`explainability.py`](src/explainability.py) (Augmented $D_4$ Grad-CAM & Nested-CV temperature scaling), [`ensembling.py`](src/ensembling.py) (BFGS NLL optimization & gating/blending helpers), [`metrics.py`](src/metrics.py) (Weighted F1, OOF diagnostics & confusion matrices), and [`build_frozen_folds.py`](src/build_frozen_folds.py) (generates [`splits/folds.csv`](splits/folds.csv)).
- **Chronological Notebook Roadmap (`notebooks/01..33`, 35 fully executed notebooks):**
  1. **EDA & Forensics (`01`–`02`):** Exploratory visual/statistical domain-shift analysis and DINOv2 embedding forensics (`332` outlier exclusion, duplicate clustering at $\cos \ge 0.990$).
  2. **Baselines, Domain Shift & Base Quartet (`03_E01`–`12_E10`):** Unfiltered/cleaned ConvNeXt-Small (`E01`–`E03`), Grad-CAM audit (`E04`), base-scale diverse backbones (`E05`–`E09b`), and multiscale teacher pseudo-label generation (`E10`).
  3. **Large Noisy Students, WSD & Stacking (`13_E11a`–`25_E14a`):** Iterative self-training across Large backbones (`E11`–`E12`), Bayes-optimal Weighted-F1 inference (`E13a`), `MultiLayerDenseHead` + WSD training (`E13d`), and calibrated logistic stacking (`E14a`).
  4. **Final `Core6` & `AIMv2` Pillar Training (`20_E12d`, `24_E13d`, `26_E14b`–`29_E14e`, `32_E15c`):** Training notebooks for the seven high-resolution student models feeding the final ensemble.
  5. **Diagonal $D_8$ Fusion & Final Two-Slot Selection (`30_E15a`, `31_E15b`, `33_E16`):** 24-view $D_4+D_8$ inference, meta-stacking (`StackerV2`), and final Private-LB two-slot hedging (`E16`).
- **Reproducibility & Artifact Loading:** All 35 notebooks retain full cell execution outputs (training curves, OOF Weighted-F1/NLL tables, and diagnostic plots). Saved per-fold checkpoints and `.npy` probability caches live on Google Drive (`05_experiments/`), while every training and inference script needed to reproduce them from scratch is included in `notebooks/` and `src/`.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── report/
│   └── AN2DL_TheRegressors_Report.pdf                    # Compiled challenge technical report
├── docs/
│   └── figures/                                          # Diagnostic, progression & pipeline figures
├── src/                                                  # Modular PyTorch training, TTA & evaluation package
│   ├── config.py                                         # Seeding, AMP/bfloat16 hardware setup, SSD unpack
│   ├── dataset.py                                        # RAM preloading & frozen fold datasets
│   ├── augmentations.py                                  # Domain-shift transforms, ShiftedVal_v2 & D4 TTA
│   ├── explainability.py                                 # Augmented D4 Grad-CAM & Nested-CV calibration
│   ├── ensembling.py                                     # BFGS NLL optimization & gating/blending helpers
│   ├── metrics.py                                        # Weighted F1, OOF reporting & confusion matrices
│   └── build_frozen_folds.py                             # StratifiedGroupKFold split generator
├── splits/
│   └── folds.csv                                         # Leakage-free 5-fold CV split
├── results/
│   ├── auto_runs_log.csv                                 # Chronological E01..E16 experiment ledger
│   ├── eda/                                              # KS drift tables & forensic JSON summaries
│   └── E*/                                               # Per-experiment config.json & metrics.json
└── notebooks/                                            # 35 executed Colab/Jupyter notebooks (01..33)
```

---

## Reproducibility & Usage

1. **Local package check:**
   ```bash
   git clone https://github.com/gabrielemartorano04/AN2DL_TheRegressors_26-27.git
   cd AN2DL_TheRegressors_26-27
   pip install -r requirements.txt
   python3 -m py_compile src/*.py
   ```
2. **Executed Notebooks (`notebooks/01..33`):** All 35 notebooks preserve full cell execution outputs (training curves, OOF Weighted-F1/NLL tables, Grad-CAM maps, confusion matrices, and the pure-CPU `E16` two-slot selection tournament) and can be re-run end-to-end on Google Colab (`L4` / `A100` for training, standard `CPU` for `33_E16`) with the competition archive placed in `01_data/`.
