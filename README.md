# 🌌 Galaxy Morphology Classification — AN2DL Challenge (A.Y. 2026-2027)

Deep learning pipeline for multi-class astronomical image classification (**10 galaxy morphology classes**, `256 × 256` RGB PNGs) built for the **AN2DL [2026-2027] Kaggle Challenge**. Starting from forensic data cleaning and domain-shift modeling up to **`v6.1/v7.3` high-res (`336–448 px`) semi-supervised `Large`, `DINOv3`, and `PE-Core` backbones** (`MultiStage/Layer DenseHead` + `WSD Dynamic Cooldown`), **Full 8-View $D_8$ Diagonal TTA (`24v`)**, **Nested-CV Linear `Prob-BMA` + Forensic Meta-Stacker v2**, and **Zero-Parameter Bayes-Optimal Weighted-F1**, our solution reached **`0.8887` Public LB (New All-Time Best via `E15b_Core6_Top_MultiC123_a35_FullD8_StackerV2_BO`)**, **`0.8868`** Pure Zero-Extra-Param `ProbBMA_NoSW_BO` (`E15b_Pure5_V7_Elite_FullD8`), and **`0.8877` (`E14e PE-Core-L @336`) `#1` Single Model Ever (`NormNLL 0.35061 -> 0.34856` w/ $D_8$)**!

- **University:** Politecnico di Milano — Department of Electronics, Information and Bioengineering (DEIB)
- **Course:** Artificial Neural Networks and Deep Learning (AN2DL)
- **Professors:** Prof. Giacomo Boracchi, Prof. Matteo Matteucci, Eugenio Lomurno, Alberto Archetti
- **Team (`TheRegressors`):** [Gabriele Martorano](https://github.com/gabrielemartorano04), Ludovico Odoardi, Luca Lorusso, Daria Mangia
- **Competition Standing:** **`0.8887` Public LB (New All-Time Best!)** via `E15b_Core6_Top_MultiC123_a35_FullD8_StackerV2_BO` (`NormNLL=0.33418`, `JointNLL=0.33944`, `BO_Norm=0.88672`, `BO_ShV2=0.88467`, `4/5` fold wins), **`0.8881`** `E14e_Core6_Top D4` (`NormNLL=0.33373`), **`0.8879`** `E15b_Grand8_AllHiRes FullD8`, **`0.8868`** Pure Zero-Extra-Param `E15b_Pure5_V7_Elite_FullD8_ProbBMA_NoSW_BO` (`BO_Clean=0.88368`, `Oracle=91.79%`), and **`0.8877` (`E14e`) `#1` Single Model Ever** (beating 7-model `E15a 0.8876` solo)!
- **Main Technologies:** PyTorch, `timm`, `torchvision`, OpenCV, scikit-learn, SciPy, Google Colab Pro (`NVIDIA L4` / `A100`)

---

## 📋 Problem Overview & Forensic Data Analysis

The competition asks to classify **`14,736` test images** (3.4× larger than the `4,328`-image training set) into **10 galaxy morphology classes** evaluated by **Weighted F1-Score**:

$$\text{F1}_{\text{weighted}} = \sum_{c=0}^{9} \frac{n_c}{N} \cdot \text{F1}_c$$

Exploratory visual inspection and DINOv2 embedding forensics (`01`–`02` notebooks) uncovered five structural anomalies and domain shifts between train and test:

1. **Out-of-Distribution Poison Samples (`332` Train Images):** Visual outliers with zero test-set presence and exact random labels (`9.3%–9.9%` CV accuracy), disproportionately corrupting rare Class `4` (`32.5%`). Excluded from both training and clean validation.
2. **Blank Frames & Conflicting Duplicates:** `1` uniform gray training frame (`train_03848`), `2` test blank frames, and `190` near-duplicate groups (`cos >= 0.990`), including `3` pairs with conflicting labels.
3. **Training Noise Shortcut (`{2, 3, 5, 6}`):** `99.7%` of extreme RGB-speckle training images (`hotpixel_mean > 12`, `734` rows) belong to classes `{2, 3, 5, 6}`, whereas this regime accounts for `0.13%` of test images.
4. **Test-Time Color & Channel-Permutation Shift (`~25.6%` / `40.6%`):** Strong magenta, green, and cyan color casts plus `8×` higher non-RGB channel orderings (`RBG`, `BRG`, `GRB`, `GBR`, `BGR`) degrade unaugmented classifiers by collapsing Class `6` into Class `0`.
5. **Optical Defocus / Sharpness Shift (`48×` Ratio):** `25%` of test images have Laplacian variance `< 398` (`0.5%` in normal-noise train) and `50%` sit below `712`, paired with dark-sky pedestals (`bg_r < 28`, `11.8%` of test vs `0%` train).

![Grad-CAM Clever-Hans Removal Proof](docs/figures/gradcam_clever_hans_removal.png)
*D4 Augmented Grad-CAM comparison (`E02a` vs `E03`): breaking color shortcuts redirects model attention from channel tint onto twin galactic nuclei (`Class 1`) and central bars (`Class 5`).*

---

## ⚙️ End-to-End Methodology

![End-to-End Pipeline](docs/figures/pipeline_overview.png)

### Core Pipeline Components
- **Leakage-Free 5-Fold Cross-Validation (`splits/folds.csv`):** `StratifiedGroupKFold` grouped by visual duplicate clusters (`cos >= 0.990`), evaluated across both `Clean-Val` (`3,995` rows) and test-aligned `Normal-Noise` / `ShiftedVal_v2`.
- **Center-Galaxy Domain-Shift Pipeline (`domain_shift_v5b`):** Reflect-padded continuous affine transforms (`cv2.BORDER_REFLECT_101`), center-preserving `RandomMultiScaleCrop` (`200–244 px`), physical bilinear/bicubic `RandomDownscaleBlur`, `GRB`-biased `RandomChannelPermutation`, full-wheel hue shifts, `RandomSkyPedestalGamma`, and uniform additive RGB noise.
- **2-Stage Fine-Tuning + Differential `LLRD`:** Stage `1` freezes the pretrained backbone for 1 epoch (`head + final norm` warmup), then Stage `2` unfreezes all weights with smooth **Layer-Wise Learning Rate Decay** (`0.88–0.90` per depth tier) and vectorized `FastModelEMA` (`decay = 0.990`).
- **Iterative Self-Training (Gen-1 → Gen-2 → Gen-3 Noisy Students):** Calibrated soft pseudo-labels (`14,731` valid test images, excluding `5` extreme OOD frames, strictly outside validation folds) are interleaved `1:1` cyclically per epoch alongside ground-truth clean samples weighted against label noise (`train_sample_weights_E10.csv`).
- **12-View Multi-Scale `D4` TTA & Nested-CV Ensembling:** Combines `8` dihedral `D4` full-frame views with `2` center-crop `224 px` and `2` center-crop `200 px` views (`Opt-MS12`), fused via out-of-fold continuous BFGS Negative Log-Likelihood optimization and per-model temperature scaling.

### Pretrained Models & Compliance Management
- **General-Purpose Pretraining Only:** All backbones are loaded exclusively via `timm` (`1.0.31`) using general-purpose vision or vision-language weights (ImageNet-1k/22k, LAION-2B CLIP, MIM-38M, Meta LVD-142M). Strictly **zero external astronomy datasets and zero space-specific pretrained weights** are used, in full compliance with competition rules.
- **Exact Preprocessing & Native Scales:** Every model uses its exact checkpoint normalization statistics (`timm.data.resolve_model_data_config`) and near-native input resolution (`252–288 px` for Large models, `@384` for native `CAFormer-S36`), avoiding upscaling artifacts on defocused telescope frames.

---

## 🧠 Pretrained Model Architectures

| Exp | Model & `timm` Checkpoint | Family | Pretraining Paradigm | Res | Params | Depth / Structure | Clean OOF | Public LB |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **`E01–E03`** | `convnext_small.fb_in22k_ft_in1k` | Pure CNN (`7×7` DW) | Supervised (`IN22k → IN1k`) | `256` | `50.2M` | `4` stages `[3, 3, 27, 3]` (`36` blocks) | `0.8549` | `0.8619` |
| **`E06`** | `convnextv2_base.fcmae_ft_in22k_in1k_384` | Pure CNN + GRN | Self-Sup `FCMAE` (`IN22k → IN1k`) | `288` | `88.7M` | `4` stages `[3, 3, 27, 3]` (`36` blocks) | `0.8536` | `0.8672` |
| **`E07`** | `caformer_s36.sail_in22k_ft_in1k_384` | Hybrid Conv+Attn | Supervised MetaFormer (`IN22k → 1k`) | `384` | `39.2M` | `4` stages `[3, 3, 18, 12]` (`36` blocks) | `0.8557` | `0.8574` |
| **`E08`** | `swinv2_base_window12to16_192to256.ms_in22k_ft_in1k` | Hierarchical ViT | Shifted-Window Cosine (`IN22k → 1k`) | `256` | `87.9M` | `4` stages `[2, 2, 18, 2]` (`24` blocks) | `0.8556` | `0.8622` |
| **`E05/E09`** | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | Global ViT (`RoPE+SwiGLU`) | `MIM` + CLIP Distill (`IN22k → 1k`) | `336` | `85.8M` | `12` global Transformer blocks (`dim=768`) | `0.8527` | `0.8619` |
| **`E11a`** | `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320` | Pure CNN (`Large`) | `LAION-2B` CLIP (`IN12k → IN1k`) | `256` | `200.1M` | `4` stages `[3, 3, 27, 3]` (`36` blocks) | `0.8621` | **`0.8752`** |
| **`E11b`** | `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` | Global ViT (`Large`) | `MIM-38M` + CLIP (`IN22k → IN1k`) | `280` | `304.2M` | `24` global `RoPE+SwiGLU` blocks (`dim=1024`) | **`0.8746`** | `0.8748` |
| **`E11c`** | `vit_large_patch14_reg4_dinov2.lvd142m` | Register ViT (`SSL`) | Pure Self-Sup (`Meta LVD-142M`) | `252` | `304.4M` | `24` global blocks + `4` register tokens | `0.8663` | `0.8720` |
| **`E11d`** | `swinv2_large_window12to16_192to256.ms_in22k_ft_in1k` | Hierarchical ViT (`Large`) | Scaled-Cosine `cpb_mlp` (`IN22k → 1k`) | `256` | `196.7M` | `4` stages `[2, 2, 18, 2]` (`24` blocks) | `0.8621` | `0.8689` |
| **`E12b`** | `convnextv2_large.fcmae_ft_in22k_in1k_384` | Pure CNN + `GRN` (`Large`) | Self-Sup `FCMAE` (`IN22k → IN1k`) | `288` | `198.0M` | `4` stages `[3, 3, 27, 3]` (`36` blocks) | `0.8648` | **`0.8730`** |
| **`E12c`** | `vit_so400m_patch16_siglip_256.v2_webli` | SigLIP 2 ViT + `MAP` Pool | Sigmoid Contrastive (`WebLI-10B`) | `256` | `412.9M` | `27` global blocks (`embed=1152`) + `attn_pool` | `0.8644` | **`0.8734`** |
| **`E12d`** | `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384` | Pure CNN (`Large` Native `384`) | `LAION-2B` CLIP Soup (`IN12k → IN1k`) | `384` | `199.9M` | `4` stages `[3, 3, 27, 3]` (`36` blocks) | `0.8716` | `0.8772` |
| **`E13b`** | `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` (`v6.1`) | Global ViT (`RoPE+SwiGLU`) | `MIM-38M` + CLIP (`IN22k → 1k`) | `336` | `304.2M` | `24` global blocks (`24×24=576` tokens) | `0.8765` | `0.8815` |
| **`E13c`** | `vit_large_patch14_reg4_dinov2.lvd142m` (`v6.1`) | Register ViT (`SSL`) | Pure Self-Sup (`Meta LVD-142M`) | `336` | `304.4M` | `24` global blocks (`24×24=576` tokens) | `0.8754` | `0.8811` |
| **`E13d`** | `vit_so400m_patch16_siglip_384.v2_webli` + `DenseHead` | SigLIP 2 ViT + `Dense+MAP` | Sigmoid Contrastive (`WebLI-10B`) | `384` | `413.0M` | `27` blocks + `4`-blk DenseConcat (`5×1152`) | `0.8790` (`Full-8v 0.8810`) | `0.8818` |
| **`E14b`** | `convnext_large.dinov3_lvd1689m` + `DenseHead` | Pure CNN (`7×7` DW) | Self-Sup `DINOv3 ViT-7B` Distill (`LVD-1689M`) | `384` | `198M+` | `4` stages `[3, 3, 27, 3]` + Multi-Stage `2688-d` | **`0.8806`** (`[0,398) 0.9608`) | **`0.8843`** |
| **`E14c`** | `vit_large_patch16_dinov3.lvd1689m` + `DenseHead` | RoPE+Reg ViT (`SSL`) | Self-Sup `DINOv3` (`LVD-1689M`) | `384` | `303M+` | `24` RoPE + `4` Reg + `4`-blk Dense (`5120-d`) | `0.8775` (`NormNLL 0.3570`) | `0.8809` |
| **`E14d`** | `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` + `DenseHead` | Global ViT (`RoPE+SwiGLU`, Native `448`) | `MIM-38M` + CLIP (`IN22k → 1k`) | `448` | `304M+` | `24` global blocks (`1,024` tokens) + `4`-blk Dense (`5120-d`) | **`0.8823`** (`Norm 0.8867` / `Hard4 0.8022`) | `0.8820` |
| **`E14e`** | `vit_pe_core_large_patch14_336.fb` + `DenseHead` | Contrastive VLM (`Meta PE-Core`, Native `336`) | Contrastive VLM (`Meta Perception Encoder`) | `336` | `316.16M` | `24` RoPE blocks + `8`-head `attn_pool` + `4`-blk Dense (`5120-d`) | `0.8798` (**`NormNLL 0.35061`** -> `0.34856` w/ $D_8$) | **`0.8877` (`#1` Solo!)** |

![Model Comparison](docs/figures/architectures_comparison.png)

---

## 🏆 Experimental Progression & Results

| Milestone | Description | Offline Clean OOF | OOF / Norm NLL | Public LB |
| :--- | :--- | :---: | :---: | :---: |
| **`E01`** | Baseline `ConvNeXt-Small @256`, raw train (`4,328` rows), `D4` augs | `0.8377` | `—` | `0.8289` |
| **`E02a`** | Cleaned train (`-332` aliens, `-1` blank, `-6` conflicts -> `3,989` rows) | `0.8441` | `—` | `0.8301` |
| **`E03`** | Added `domain_shift_v2` (ReflectAffine, hue, blur, noise) + EMA + `D4` TTA | `0.8549` | `0.4187` | `0.8619` |
| **`E06`** | `ConvNeXtV2-Base @288` with `domain_shift_v3` (`ChannelPerm` + stronger blur) | `0.8536` | `0.4425` | `0.8672` |
| **`E07_ens4`** | 4-architecture Nested-CV blend (`E03 + E05 + E06 + E07`) | `0.8630` | `—` | `0.8690` |
| **`E08_ens3`** | Pure modern triad (`ConvNeXtV2 + CAFormer + SwinV2-B`) | `0.8646` | `0.4016` | `0.8709` |
| **`E09_ens4`** | Pure modern 4-family quartet (`+ EVA-02-Base No-MixUp`) | `0.8659` | `0.3999` | `0.8713` |
| **`E09b_g2p`** | 2-regime sharpness gating (`lap < 712`) + de-biased Bayes prior (`0.25`) | `0.8675` | `0.4057` | `0.8720` |
| **`E10_g2`** | Multi-scale `12v D4` TTA upgrade across `E06–E09` + Gen-1 Soft Teacher Pool | `0.8634` | `0.4026` | `0.8721` |
| **`E11a_g25`** | Gen-1 `ConvNeXt-Large CLIP @256` Noisy Student (`0.8752` solo) + 5M Gated | `0.8690` | `0.3721` | `0.8757` |
| **`E11b_s6`** | Gen-2 `EVA-02-Large MIM-38M @280` Student (`44% E11a + 49% E11b + 6% E08`) | `0.8751` | `0.3586` | `0.8769` |
| **`E11c_s7`** | Gen-3 `DINOv2-Large reg4 @252` Student (`24.8%` blend weight, **Oracle `93.04%`**) | **`0.8758`** | **`0.3557`** | **`0.8785`** |
| **`E11d_s7`** | Gen-3 `SwinV2-Large @256` Student (`15.8%` blend weight, `0.3583` NLL) | `0.8732` | `0.3583` | `0.8775` |
| **`E12a`** | 4-Large `GRB/Non-GRB` Gating + Per-Class `W` Calibration (`0.8787` Static Anchor) | `0.8757` | **`0.3535`** | `0.8789` |
| **`E12b`** | Gen-4 `ConvNeXtV2-Large FCMAE @288` (`0.8730` solo `#3`!) + 5-Large Blend | `0.8648` / `0.8762` | `0.3855` / `0.3541` | `0.8785` |
| **`E12c`** | Gen-4 `SigLIP 2 SO400M @256` (`0.8734` solo `#3`!) + 6L/5L Blends | `0.8644` / `0.8760` | `0.3831` / `0.3531` | `0.8785` |
| **`E12d_s4`** | **`v6` Native `@384` `ConvNeXt-L CLIP` (`0.8772` `#1` solo!) + `Swap_4L_static` (`56.7% E12d`)** | **`0.8770`** (`Norm 0.8797`) | **`0.3486`** | **`0.8793`** |
| **`E13a_s4_bo`** | **Zero-Param Bayes-Optimal Weighted-F1 (`d=1.0`, `5/5` folds) on `Swap_4L_static` (`88` test flips)** | `0.8801` (`Norm 0.8831`) | `0.3486` | `0.8811` |
| **`E13c`** | **`v6.1` `DINOv2-Large @336` (`0.8811` `#2` solo!) + `Swap4_E13c` (`0.8791` argmax / `0.8813` BO)** | `0.8754` / `0.8827` | `0.3668` / `0.3488` | **`0.8813`** |
| **`E13b`** | **`v6.1` `EVA-02-Large @336` (`0.8815` `#2` solo!) + `Add5_E13b` (`0.8804` argmax / `0.8826` BO)** | `0.8795` / `0.8810` | `0.3451` | `0.8826` |
| **`E13d`** | **`SigLIP 2 SO400M @384 + DenseHead` (`0.8818` `#1` solo!) + `Quartet_v6_Pure_reg` (`0.8812` argmax / `0.8840` BO `#2/167`!)** | **`0.8834` / `0.8841`** | **`0.3440`** | **`0.8840`** |
| **`E14a_bma`** | **Zero-Retraining `Linear Prob-BMA_NoSW + Post-T=0.9635` (`0.8826` Argmax Record / `0.8845` Pure BO Record)** | `0.8821` / `0.8841` | `0.3418` | **`0.8845`** |
| **`E14a_stack`** | **Forensic Meta-Stacker (`70% ProbBMA_NoSW + 30% L2-LogReg C=0.02`, `Full-8v + TidalSafe`) + BO `#2/167`!** | `0.8814` / `0.8830` | `0.3406` | **`0.8865`** |
| **`E14b`** | **`v7.1` `ConvNeXt-Large DINOv3 @384 + DenseHead + WSD` (`[0,398)=0.9608`, `C4=0.9044`)** | `0.8806` (`Norm 0.8830`) | `0.3602` | **`0.8843` (`#1` Solo!)** |
| **`E14b_bma_bo`** | **5-Model `Add5_PlusE14b` Pure `ProbBMA_NoSW + BO` (Zero Extra Params, `Oracle=91.97%`)** | `0.8850` (`Norm 0.8881`) | `0.3414` | **`0.8853` (`#1` Pure!)** |
| **`E14b_stack_bo`** | **5-Model `Add5_PlusE14b_Stacker_C002 + BO` (`NormNLL=0.3386`; covariate OOD audit)** | **`0.8858`** (`Norm 0.8885`) | `0.3386` | `0.8859` |
| **`E14c`** | **`v7.1` `ViT-Large DINOv3 @384 + DenseHead + WSD` (`#1` Solo `NormNLL 0.3570`, `C6=0.8128`)** | `0.8775` (`Norm 0.8801`) | `0.3570` | `0.8809` |
| **`E14c_bma_bo`** | **5-Model `Core5_NoE13c` Pure `ProbBMA_NoSW + BO` (`ShV2_BO=0.8837`, `5/5` fold wins)** | `0.8843` (`Norm 0.8876`) | `0.3403` | `0.8842` |
| **`E14c_stack_bo`** | **5-Model `Core5_NoE13c_Stacker_C002 + BO` (`NormNLL=0.3374`, `ShV2=0.8821`)** | `0.8845` (`Norm 0.8879`) | **`0.3374`** | `0.8857` |
| **`E14d`** | **`v7.2` `EVA-02-Large @ Native 448 + DenseHead + WSD` (`#1` CV Solo, `Hard4=0.8022`, `Soup 4/5`)** | **`0.8823`** (`Norm 0.8867`) | `0.3585` | `0.8820` |
| **`E14d_bma_bo`** | **7-Model `Grand7_AllHiRes` Pure `ProbBMA_NoSW + BO` (`Oracle=92.57%`, `ShV2_BO=0.8837`)** | `0.8832` (`Norm 0.8867`) | `0.3404` | `0.8851` |
| **`E14d_stack_bo`** | **7-Model `Grand7_AllHiRes` `StackerV2 (WinLap, No-bg_r) + BO` (`ShV2_BO=0.8840`)** | **`0.8856`** (`Norm 0.8883`) | **`0.3362`** | **`0.8866`** |
| **`E15a_d4d8_stk`** | **Zero-Retrain `Grand7 D4+D8` 4-view Diagonal TTA (`5/5` hit `a=0.35`) `StackerV2 + BO`** | `0.8842` (`Norm 0.8876`) | **`0.3362`** (`JointNLL 0.3418`) | **`0.8876`** |
| **`E14e`** | **`v7.3` `Meta PE-Core-Large @336 + DenseHead + WSD` (`NonGRB=0.8992`, broke echo chamber!)** | `0.8798` (`Norm 0.8820`) | **`0.3506`** (`#1` solo NLL) | **`0.8877` (`#1` Solo!)** |
| **`E14e_bma_bo`** | **`Core6_Top` Pure `ProbBMA_NoSW + BO` (`E14e=25.2%`, `ShV2_BO=0.88462`, `D4`-only)** | `0.8833` (`Norm 0.8864`) | `0.3384` | **`0.8865`** |
| **`E14e_stack_bo`** | **`Core6_Top` `LR_C003_WinLap_StackerV2 + BO` (`JointNLL=0.33966`, `D4`-only)** | `0.8829` (`Norm 0.8867`) | **`0.3337`** | **`0.8881`** |
| **`E15b_bma_bo`** | **`Pure5_V7_Elite` Full 8-View $D_8$ (`24v`) Pure `ProbBMA_NoSW + BO` (`Oracle=91.79%`)** | `0.8837` (`Norm 0.8860`) | `0.3388` (`JointNLL 0.3436`) | **`0.8868` (`#1` Pure!)** |
| **`E15b_grand8_stk`** | **`Grand8_AllHiRes` Full 8-View $D_8$ `LR_C003_a30 StackerV2 + BO` (`Oracle=92.54%`)** | `0.8828` (`Norm 0.8858`) | `0.3342` (`JointNLL 0.3395`) | `0.8879` |
| **`E15b_core6_stk`** | **`Core6_Top` Full 8-View $D_8$ (`24v`) `MultiC123_a35 StackerV2 + BO` (`BO_ShV2=0.88467`)** | `0.8827` (**`Norm 0.8867`**) | **`0.3342`** (`JointNLL 0.3394`) | **`0.8887`** |

![Experiment Progression](docs/figures/experiment_progression.png)

---

## 📁 Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── figures/                                          # README & report diagnostic figures
│   ├── PROJECT_CONTEXT.md                                # Technical design log & resource registry
│   ├── APPENDIX_B_AI_USAGE.md                            # AI tools, checkpoints & runtime versions
│   ├── L4_GPU_OPTIMIZATION_GUIDE.md                      # NVIDIA L4 training/TTA systems playbook
│   └── ORAL_STUDY_GUIDE.md                               # Team oral-defense guide (exclude from final .zip)
├── src/                                                  # Shared modular PyTorch package
│   ├── config.py                                         # Paths, seeding, AMP/BF16, SSD unpack, runtime log
│   ├── dataset.py                                        # RAM preloader, GalaxyDataset & frozen fold loader
│   ├── augmentations.py                                  # domain_shift_v1..v6, pl_v6, ShiftedVal_v1/v2 & D4 TTA
│   ├── explainability.py                                 # Augmented D4 Grad-CAM & Nested-CV calibration
│   ├── ensembling.py                                     # Test-aligned BFGS NLL calibration & blending
│   ├── metrics.py                                        # Weighted F1, curves, CM & CSV validation
│   └── build_frozen_folds.py                             # Reproducible StratifiedGroupKFold split script
├── splits/
│   └── folds.csv                                         # Frozen 5-fold duplicate-free CV split
├── results/
│   ├── auto_runs_log.csv                                 # Chronological run metrics ledger
│   ├── eda/                                              # KS tables & forensic JSON summaries
│   └── E*/                                               # Per-experiment config.json & metrics.json
└── notebooks/
    ├── 01_exploratory_data_analysis.ipynb                # Dataset audit, distributions & quality checks
    ├── 02_data_forensics_outliers_and_duplicates.ipynb   # DINOv2 alien/duplicate/color/blur forensics
    ├── 03_E01_cross_validation_and_baseline_convnext.ipynb
    ├── 04_E02_data_cleaning_ablation.ipynb
    ├── 05_E03_domain_shift_augmentations_and_tta.ipynb
    ├── 06_E04_gradcam_explainability_and_error_analysis.ipynb
    ├── 07_E05_vision_transformer_eva02_base.ipynb
    ├── 08_E06_convnextv2_base_domain_v3.ipynb
    ├── 09_E07_hybrid_caformer_s36_high_res.ipynb
    ├── 09b_E07_tta_calibration_and_ensemble_audit.ipynb
    ├── 10_E08_swinv2_base_optical_blur_v4.ipynb
    ├── 11_E09_eva02_base_clean_no_mixup.ipynb
    ├── 11b_E09b_error_forensics_fft_and_gating_lab.ipynb
    ├── 12_E10_multiscale_tta_and_pseudo_label_teacher.ipynb
    ├── 13_E11a_convnext_large_clip_noisy_student.ipynb
    ├── 14_E11b_eva02_large_noisy_student.ipynb
    ├── 15_E11c_dinov2_large_noisy_student.ipynb
    ├── 16_E11d_swinv2_large_noisy_student.ipynb
    ├── 17_E12a_super_ensemble_gating_and_calibration.ipynb
    ├── 18_E12b_convnextv2_large_fcmae_noisy_student.ipynb
    ├── 19_E12c_siglip2_so400m_noisy_student.ipynb
    ├── 20_E12d_convnext_large_clip_384_noisy_student.ipynb
    ├── 21_E13a_bayes_optimal_wf1_and_swap4_lab.ipynb
    ├── 22_E13b_eva02_large_336_v6_noisy_student.ipynb
    ├── 23_E13c_dinov2_large_336_v6_noisy_student.ipynb
    ├── 24_E13d_siglip2_so400m_384_dense_wsd_student.ipynb
    ├── 25_E14a_full8_saerens_stacker_noise_lab.ipynb
    ├── 26_E14b_convnext_large_dinov3_384_dense_wsd_student.ipynb
    ├── 27_E14c_vit_large_dinov3_384_dense_wsd_student.ipynb
    ├── 28_E14d_eva02_large_448_dense_wsd_student.ipynb
    ├── 29_E14e_pe_core_large_336_dense_wsd_student.ipynb
    ├── 30_E15a_d8_diagonal_tta_and_embedding_graph_lab.ipynb
    └── 31_E15b_full_d8_core6_grand8_meta_lab.ipynb
```

---

## 🚀 Getting Started

### Option A: Google Colab Pro (`NVIDIA L4` / `A100` — Auto-GPU Engine v5)
1. Mount Google Drive containing the shared competition archive at `01_data/` (`an2dl2627.zip`).
2. *(Optional)* Add a GitHub Personal Access Token to Colab Secrets under `GITHUB_TOKEN` to auto-sync the latest `src/` modules on startup; all notebooks also include self-contained utility fallbacks.
3. Open any numbered notebook in `notebooks/` (executed versions live on Google Drive `03_notebooks/`), select `GPU (L4 or A100)`, and run all cells top-to-bottom (`E12c`/`E12d` auto-tune batch size, eval chunks, and VRAM budgets cleanly for T4, L4, A100, and H100).

### Option B: Local Environment (CPU / GPU Analysis & Testing)
```bash
git clone <private-repo-url> && cd an2dl2627
pip install -r requirements.txt
python3 -m py_compile src/*.py
```

<details>
<summary>Details on shared workflow & final delivery guidelines</summary>

- Full technical decisions, Drive resource IDs, and competition compliance logs are tracked in [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) and [`docs/APPENDIX_B_AI_USAGE.md`](docs/APPENDIX_B_AI_USAGE.md).
- **Overleaf Report Freeze (`Dec 6`):** All `E01–E15b` experiments, negative ablations, and figures are frozen and ready to draft now; the upcoming pure-CPU `E16` check (~2 min, run `Dec 6 evening / Dec 7 morning` once `ADVICE 06/12` full text drops — never left until `Dec 8`) only adds 1 final table row and 2–3 sentences locking our 2 Private-LB submissions.
- For final competition delivery, package only **executed `.ipynb` notebooks** (with all cell outputs visible) and exclude `docs/ORAL_STUDY_GUIDE.md` and `docs/L4_GPU_OPTIMIZATION_GUIDE.md`.

</details>
