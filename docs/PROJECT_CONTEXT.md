# AN2DL [2026-2027]: Image Classification — Complete Project Context & LLM Handoff

> ### Mandatory Living Files Sync Checklist (For Team & Any AI/LLM)
> This file is the single source of truth for **Team `TheRegressors`** and any AI assistant picking up the project.
>
> **0. Check Prof. Lomurno's Course Logbook BEFORE planning or starting EVERY new experiment:**
> - **Logbook Doc**: `https://docs.google.com/document/d/1cT5GYReh-sJcn__1TwDsN3SzjSfok1MXo9M94wS7K70/edit` *(Drive ID: `1cT5GYReh-sJcn__1TwDsN3SzjSfok1MXo9M94wS7K70`)* — always export markdown **and** decode/inspect any embedded images (banners/memes/notices) for new host hints or rule updates.
>
> **After EVERY experiment, code modification, or structural change, update ALL 6 items below (locally as `.md`/`.csv` in GitHub, synced as native Google Docs on Drive via `pandoc <FILE>.md -f gfm -t docx -o /tmp/<NAME>.docx && gdrive mutate update <DOC_ID> /tmp/<NAME>.docx`, and pushed to GitHub `origin/main`):**
> 1. **`docs/PROJECT_CONTEXT.md` -> Drive Google Doc `PROJECT_CONTEXT`** *(Doc ID: `1UbFRAoqPDelhVKHfopBo7Zvkz8TQQNHyz-j6GFUcc7k`)* — update status, Drive/GitHub trees, chronological log, results table, takeaways, and roadmap.
> 2. **`docs/APPENDIX_B_AI_USAGE.md` -> Drive Google Doc `APPENDIX_B_AI_USAGE`** *(Doc ID: `1rEpUAAe_UuVCFa7PeeBsw-gwpwoIcsTx1FmGJXYOZyc`)* — record any new pretrained model, AI assistant usage, and exact library versions (`log_runtime_versions()`).
> 3. **`docs/ORAL_STUDY_GUIDE.md` -> Drive Google Doc `ORAL_STUDY_GUIDE`** *(Doc ID: `1z2wmLyGi3EIRm1K9exGMsPjtaetvcEeN1bYjql6D1sk`)* — add concise Italian explanations & oral-exam Q&A for every new module/technique (**exclude from final delivery `.zip`**).
> 4. **`README.md`** *(kept as `.md` on Drive ID: `1BvbWVeG3TqViAU1eRUHw1xDSfi_w4JCw`)* — update repo/Drive layout tables and team instructions when files change (`gdrive mutate update 1BvbWVeG3TqViAU1eRUHw1xDSfi_w4JCw README.md`).
> 5. **`results/auto_runs_log.csv`** *(Drive ID: `1rZHZybhNAF89aSgYKowPzaQCne_eHFjW`)* + lightweight **`results/<EXP_NAME>/{config.json, metrics.json}`** on GitHub.
> 6. **Google Sheet `experiment_log`** *(Sheet ID: `1iuo420qgLkB0gFsDOYSCPjFGKosZVzJiOGjtTQg1jpU`, tab `experiment_log`)* — write unquoted JSON floats for Italian locale (`it_IT`).
>
> - **Last Updated**: `2026-12-06` (**`E15b` Full 8-View $D_8$ Meta-Lab (`NVIDIA L4`) DONE -> **`0.8887` NEW ALL-TIME RECORD (`Core6_Top MultiC123_a35 FullD8 StackerV2`)** + **`0.8868` NEW PURE `ProbBMA_NoSW_BO` RECORD (`Pure5_V7_Elite FullD8`)** + **`0.8879` `Grand8 FullD8`** + **`ADVICE 05/12` Full Text & `ADVICE 06/12 — Ensembles` Teaser!**)
> - **Current Status**: **NEW ALL-TIME RECORD `0.8887` PUBLIC LB (`+0.0006` vs `E14e 0.8881`, `+0.0011` vs `E15a 0.8876`)** via **`E15b_Core6_Top_MultiC123_a35_FullD8_StackerV2_bayes_opt`** (`NormNLL=0.33418`, `ShNLL=0.34470`, **`JointNLL=0.33944`**, `BO_Norm=0.88672`, **`BO_ShV2=0.88467`**, `#1` in 500× bootstrap `0.88682±0.00565`, `4/5` fold wins), alongside **NEW PURE ZERO-EXTRA-PARAM RECORD `0.8868` LB** (`E15b_Pure5_V7_Elite_FullD8_ProbBMA_NoSW_BO`, `NormNLL=0.33881`, `Oracle=91.79%`, `104` test diffs vs `0.8887`) and **`0.8879` LB** (`E15b_Grand8_AllHiRes_LR_C003_a30_FullD8_StackerV2_BO`, confirming 6-family `Core6_Top` beats 8-model `Grand8` by `+0.0008`). All `6/6` core models adopted symmetric `prob`-space 8-view $D_8$ fusion (`E14e` first model `< 0.350` `NormNLL` at `0.34925` / `0.34856` fixed `0.30`). **Logbook `06/12` Check**: `ADVICE 05/12` (*Test-Time Augmentation*) published in full & new **`ADVICE 06/12 — Ensembles`** (*"Alone I stumble, together we see, as long as you are not like me"*) teaser live. **Next (`E16`, pure CPU ~2 min, `Dec 6–7`)**: integrate full `ADVICE 06/12`, evaluate `Multi-Pool Consensus StackerV2` (local preview on `E15b` `.npy`: **`JointNLL 0.33910`, `BO_ShV2 0.88525`, `89.4%` bootstrap win!**) vs `Core6/Grand8 ProbBMA`, and lock the **2 final Private-LB (`60%`) submissions**!

---

## 1. Competition Overview, Rules & Grading

- **Competition**: `AN2DL [2026-2027]: Image Classification` (`an2dl2627`, Private Community Competition)
- **URL**: `https://www.kaggle.com/competitions/an2dl2627`
- **Host**: AIRLab Official (Politecnico di Milano) — official contact: `airlab.official.polimi@gmail.com`
- **Timeline**: **November 25, 2026 (00:00 CET) – December 8, 2026 (23:59 CET)**
- **Task**: Multi-class classification of `256 x 256 x 3` RGB PNG astronomical images (`SPAGHETTI-1` telescope theme) into **10 galaxy morphology classes** (`0`–`9`).
- **Evaluation Metric**: **Weighted F1-Score**:
  $$\text{F1}_{\text{weighted}} = \sum_{c=0}^{9} \frac{n_c}{N} \cdot \text{F1}_c$$
- **Leaderboard Split**:
  - **Public LB**: ~40% of the 14,736 test images.
  - **Private LB**: ~60% of the 14,736 test images (used for final grading).
  - **Final Selections**: Select up to **2 final submissions** before the deadline.
- **Submission Limits & Format**:
  - **Daily limit**: **20 submissions/day** per team.
  - **Mandatory Individual Rule**: **Every single team member must submit at least 1 prediction on Kaggle** during the competition window (students with 0 entries receive **0 points**).
  - **CSV Format**: 14,736 rows (`test_00000`–`test_14735`) + header `id,label`, integer labels `0`–`9`.
- **Strict Policy Rules**:
  - **External data & Official Nov 29–30 Kaggle Discussion Rulings (`AIRLab Official / Alberto Archetti`)**: **External datasets, manual labeling, and space/astronomy-pretrained models are STRICTLY PROHIBITED**. **Pseudo-labeling (`762863`, re-confirmed `762930`) and using unlabeled test images in training/domain adaptation (`762864`) ARE EXPLICITLY ALLOWED** (*"Yes, we confirm that pseudo labeling is allowed... Remember to highlight test processing techniques too in the report!"*). Furthermore, **`discussion/762918` explicitly confirmed**: *"You can assume that the classification label is always related to the **center galaxy**"* (and public+private test come from the exact same `14,736` test files).
  - **Pretrained models**: **PERMITTED** (any general-purpose architecture/pretrained backbone, even if not covered in class — explicitly re-confirmed by `AIRLab Official` on Nov 30 `discussion/763281`; space-pretrained models remain prohibited).
  - **Anti-plagiarism**: Zero sharing of code/weights/data outside the team. Keep all Kaggle notebooks and any GitHub repositories strictly **Private**.
- **Grading & Final Delivery (Due Dec 8, 23:59 CET)**:
  - **Challenge Grade**: 0–6 points (shared by the team, combining Private LB + Report quality; up to +0.5 bonus for exceptional work) + individual oral exam.
  - **Report (PDF)**: **Maximum 3 pages** main body (excluding References & Appendix) using the mandatory Overleaf LaTeX template:
    `https://www.overleaf.com/project/6b04bff3f198011de6fb3958/share#13c2310504d6bfed83ddb0a7b03666d1d0ef3d2e20ea59b6`
    - Do **not** modify `an2dl.sty` or layout; remove `\showrules` and `\guide{...}` blocks; keep `\mainbodyend`.
    - `1 Dataset Description`: **max 5 lines** of text in the compiled PDF.
    - `2 Pre-processing` *(optional)*: shared cleaning/pre-processing.
    - `3 Experiments Log`: shared protocol table + chronological subsections (`3.1 E01: Baseline`, `3.2 E02: ...`) + fixed `results` table (`Variant | Offline | Public LB` with `mean ± std` offline).
    - **Appendix A — `Team Contributions` (mandatory)**: 1 line per member listing activities & experiments.
    - **Appendix B — `Use of AI and External Tools` (mandatory)**: exact model/tool names, versions, and purposes.
    - **Appendix C — `Additional Material` (optional)**: curves, confusion matrices, per-class F1, hyperparameter tables.
  - **Code Archive (`.zip`)**: One or more **fully executed notebooks with ALL outputs visible** (including local CV metrics), reproducible and thoroughly commented.
  - **Email Submission**: One team member emails **both PDF + `.zip`** to `airlab.official.polimi@gmail.com` with subject `AN2DL2627 - Challenge` and exact required body format (`GROUP_NAME`, `STUDENT_1..4_NAME/ID/EMAIL`, `REPORT_FILENAME`, `ZIP_FILENAME`, no extra text).
  - **Course Logbook** *(MANDATORY check — including embedded images — before every new experiment)*: `https://docs.google.com/document/d/1cT5GYReh-sJcn__1TwDsN3SzjSfok1MXo9M94wS7K70/edit?usp=sharing` (Drive ID: `1cT5GYReh-sJcn__1TwDsN3SzjSfok1MXo9M94wS7K70`).
    - **`ADVICE 25/11 — AI Assistants`**: understand *why* every single line exists for the oral exam (addressed via `ORAL_STUDY_GUIDE.md`).
    - **`ADVICE 26/11 — Look at Your Data`**: visual inspection uncovers strange/out-of-place images that no summary table ever reveals (100% aligned with our `01`+`02` EDA uncovering 332 aliens, 1 blank, 3 conflicting dup pairs, `{2,3,5,6}` noise shortcut, 25.6% color-shift, 7.4–10.1% blur, plus `E04` Grad-CAM visual audit).
    - **`ADVICE 27/11 — Validation Split`**: *"I am a mirror made by your hand. Make me unfair, and I lie on command... Did every class find its seat on both sides of the glass, even the smallest? And the new pictures, does they look like the ones in our mirror?"* — reinforces class stratification (even rare Class 4), zero dup leakage, AND matching the validation mirror to the real test regime (`Normal-noise Clean + Shifted`, which caught the `E07_notta` high-noise distortion!).
    - **`ADVICE 28/11 — Confident Mistakes`**: *"I am wrong, and I am certain; line up my shouts, and lift the curtain... Put the loudest mistakes in a row on the floor, and look at the pictures. Not at the names, not yet."* — addressed in `E09b` (`80–91` unanimous loud train mistakes, `Class 0 = 21.31%` crowdsourced noise + `T:5/6` extreme RGB speckle) -> training-fold-only `train_sample_weights_E10.csv` (`0.25`/`0.50`) for `E11`.
    - **`ADVICE 29/11 — Image Size`** *(full text Nov 29)*: *"Shrink me, I run; stretch me, I stare... But a big picture made from a small one, does it really know more? Some machines only stretches it. Some machines dreams new details, and dreams lies, yes. And what size did the borrowed eyes grow up with?"* — explains why `E07 @384` dropped on blurry test images while native `256px` `SwinV2` & `down192_up256` (`E08 +0.0111`, `E09 +0.0133` VSmooth) + `crop_224/200` thrived (`E10`), and guides `E11` to native-resolution `Large` backbones (`256px` / `288–320px`).
    - **`ADVICE 30/11 — Fine-Tuning`** *(full text Nov 30)*: *"Wake the whole house, or wake it in turn; not every room needs the same fire to burn... Why should the old deep claws learn as fast as the new ones? They is wise already, a whisper is enough for them. The head is a baby, it needs shouting. One fire for the whole house? No, precious. Many."* — directly validates our 2-stage Head-Warmup + multi-tier `LLRD` (already validated by `E11a`'s `+0.0036` LB jump!).
    - **`ADVICE 01/12 — Regularisation & Automated Augmentation`** *(verified Dec 1)*: *"Why chain the beast that never ran wild? You've only tied up a sleeping child."* (validates easing `drop_path`/`wd`/`ls` in `E11b`–`E11d` when soft pseudo-labels + domain shifts already regularize heavily) + Dec 1 teaser on **Automated Augmentation** (*"I roll the dice on every face; the storm I choose, you can't replace."*).
    - **`ADVICE 02/12 — Learning with Noisy Labels`** *(verified Dec 2)*: *"It believes everything the teacher says, greedy network, swallows it whole!... Perhaps we leaves a crumb of doubt on every plate. And when the two of us disagrees, Sméagol and me... it's worth asking why, precious."* — implemented cleanly via `ls=0.03–0.04` + `pl_uniform_eps=0.015–0.03` + multi-family JS disagreement gating + Confident Learning `v2` (`train_sample_weights_v2.csv`).
    - **`ADVICE 03/12 — Random Seeds`** *(verified Dec 3)*: *"One throw of the dice, and a crown on my head. Throw me again, and I'm a beggar instead... Before we says two things is different, we asks how different one thing is from itself. And the lucky throws, they can be useful together... but that is for another day."* — directly supports running a 2nd random seed of our strongest pillar (`E14b`/`E14c`/`E14d`) if GPU time remains!
    - **`ADVICE 04/12 — The Report`** *(full text Dec 4)*: *"Three white rooms, and not one more: show me who died on the way to the door. Start it soon, precious, not the last night: words takes longer than training... Show us the first poor thing, and the second, what each step gave and what it took away. One change at a time... And the ones that fell into the fire, tell of them too: they earned it. It's a story, not a treasure chest."* — strictly 3-page main body, start drafting early, AND explicitly document rejected/failed ablations alongside winning ones!
    - **`ADVICE 05/12 — Test-Time Augmentation`** *(full text Dec 6)*: *"Ask me once, I answer fast. Ask me in mirrors, and trust me at last. One look and it decides? Too quick, too quick! We turns the picture and asks again. We flips it and asks again. What does it say now, hmm? And now? If the answers agrees, good, good. If they quarrels, we listens to all of them together. But only the turnings that don't change what the thing is, precious. And how many is enough? Don't ask the leaderboard. Ask our own mirror."* — 100% validated on our local Nested-CV/mirror (`24v D4+D8` full 8-view diagonal TTA in `E15b` pushing LB `0.8881 -> 0.8887` & pure BMA `0.8865 -> 0.8868`!).
    - **`ADVICE 06/12 — Ensembles`** *(teaser Dec 6)*: *"Alone I stumble, together we see, as long as you are not like me."* — directly aligned with `Core6_Top` combining 6 truly orthogonal architectures/corpora (`LAION-2B ConvNeXt`, `WebLI SigLIP2`, `LVD-1689M DINOv3-ConvNeXt & ViT`, `MIM-38M EVA-02 @448`, `Meta PE-Core @336`) ahead of `E16`.
    - **`WALL OF FAME`** *(Nov 28–29)*: *"Show us your aura (only full teams are eligible)"* — creative coordinated Kaggle avatars across all 4 members (examples posted: `SilkNode`, `The Hermit Crabs`).
    - **`COMMUNICATION` (`26/11` meme)**: *"My code performs well during local cross validation in Kaggle, but fails miserably in public leaderboard... — First time?"* — highlights duplicate-leakage + color/blur domain-shift traps already countered by our zero-leakage `StratifiedGroupKFold` (`0` cross-fold dups) and `domain_shift_v2`/`v3`.

---

## 2. Team Workflow, Compute & Mandatory Coding Standards

- **Team**: `TheRegressors` (Leader: Gabriele Martorano; Contributors logged so far: Gabriele Martorano, Ludovico Odoardi).
- **Collaboration Architecture (GitHub + Google Drive Hybrid)**:
  - **Private GitHub Repository**: `https://github.com/gabrielemartorano04/AN2DL_TheRegressors_26-27` (**MUST remain strictly PRIVATE** per competition anti-plagiarism rules). Holds lightweight versioned code & metadata:
    - `.gitignore` (blocks `*.zip`, dataset `*.png`, `*.pt`/`*.pth`, `*.npy`, `kaggle.json`)
    - `README.md`, `PROJECT_CONTEXT.md`
    - `src/` reusable modules (`config.py`, `dataset.py`, `augmentations.py`, `metrics.py`, `build_frozen_folds.py`)
    - `notebooks/` (clean numbered `.ipynb` files)
    - `splits/folds.csv` + lightweight `results/` (`metrics.json`, `config.json`, `eda_summary.json`, `auto_runs_log.csv`)
  - **Google Drive** (`AN2DL - TheRegressors`): Holds heavy binary data and runtime artifacts (`01_data/an2dl2627.zip`, `04_eda_outputs/`, `05_experiments/` checkpoints & `.npy` probs, `06_submissions/`, `07_report_and_final_zip/`, `experiment_log` Google Sheet).
  - **Colab + GitHub Usage (Automatic vs. Manual)**:
    - *One-time setup*: Every teammate accepts the GitHub collaborator invite, generates a PAT (owner uses a **Fine-grained PAT** scoped strictly to `AN2DL_TheRegressors_26-27` with `Contents: Read and write`; invited collaborators on a personal private repo use a 30-day **Classic PAT** with `repo` scope since Fine-grained PATs only list repos owned by the token creator's account/org), and stores it in **Colab Secrets (🔑)** as `GITHUB_TOKEN` with **Notebook access ON** (never hardcoded!). See `README.md` Section 1.B for the full click-by-click guide.
    - *Automatic*: Cell 1 of each Colab notebook pulls the latest repo into `/content/repo` using `GITHUB_TOKEN` so shared `src/` modules are always synchronized; training outputs/weights/CSVs save automatically to Google Drive.
    - *Manual commits*: Edits in Colab do **not** auto-commit — save via `File → Save a copy in GitHub` (2 clicks) or let the maintainer/AI commit & push from `/Users/gabriele/.gemini/antigravity/scratch/an2dl2627/` + sync to Drive.
    - *Conflict prevention*: Use one numbered notebook per experiment (`04_E02_...ipynb`, `05_E03_...ipynb`) or dedicated branches (`exp/E02-cleaning`, `exp/E04-dinov2`) before merging to `main`.
- **Compute Environment & NVIDIA L4 Speed Engineering Standard (`E06+`)**:
  - **Primary Reality**: **Google Colab Pro NVIDIA L4** (`22.5 GB VRAM`, `53.0 GB System RAM`, `235.7 GB Local SSD`, `~2.33 CU/hr`). **Assume A100 is unavailable** on Colab Pro when sizing architectures, resolutions, batch sizes, and epochs.
  - **Secondary** (if teammates lack Colab Pro): **Kaggle Notebooks** (strictly **Private**, 30h/week free P100/2×T4), writing artifacts back to Drive or syncing OOF/test predictions.
  - **4 Mandatory L4 Speed Optimizations (`E06+`)** *(diagnosed from `E05`, where Fold 0 ran in `13 min` while Folds 1–2 slowed to `~30–35 min` due to repeated `344 MB` Drive FUSE checkpoint writes)*:
    1. **Local-SSD Checkpoint Staging**: Save `fold{k}_best.pt` to `/tmp/fold{k}_best.pt` during epochs and copy the final winning checkpoint to Drive **once per fold** (eliminates `10–15 × 344 MB = 3.5–5 GB/fold` of Drive FUSE upload stalls).
    2. **RAM Image Preloading**: Cache the `4,328` decoded `256×256×3 uint8` train PNGs in System RAM (`~850 MB` out of `53 GB` RAM) to eliminate per-epoch disk I/O & PNG decoding.
    3. **Fast DataLoader & Validation Cadence**: Enable `persistent_workers=True` and `prefetch_factor=2`, evaluate `ShiftedVal` only every 2 epochs / post-warmup until the final 8 epochs, and run test inference at `batch_size=128`.
  - **L4 Fast Engine v3/v4 Playbook (Ludovico Odoardi, Nov 30 — Drive ID `1yndETIW6eFU17zngtVXTWMadEcPdTsq3`)**: `L4_GPU_OPTIMIZATION_GUIDE.md` empirically validated on `E11b` Folds 3–4 (`391s -> 198s/ep`, `1.75×` training speedup, `std=0.0037` parity): use Pre-Flight Auto-VRAM Guard (`grad_ckpt_blocks=0` if `<18.0 GB` else selective first-`k` blocks), `torch.compile(raw_model, mode="default")` on ViTs/CNNs (NEVER on `SwinV2`), `AdamW(fused=True)`, `torch._foreach_` `FastModelEMA`, zero-sync GPU `loss_sum`, main-process `CyclicSemiSupervisedSampler` with `persistent_workers=True` (padded to exact multiple of `eff_bs=64` so 0 samples are dropped AND shapes stay static!), `ThreadPoolExecutor(8)` PNG preload, async `BF16` Drive checkpoint upload, and `.contiguous()` `BF16` super-batched (`bs=192–256`) TTA!
- **Colab I/O Golden Rule**:
  - **Never** store or read the 19,066 unpacked PNGs directly on Google Drive FUSE.
  - Keep **only `an2dl2627.zip`** inside `01_data/` on Drive; every notebook copies and extracts it onto Colab's local SSD (`/content/an2dl_data/`) in ~15–20 seconds at session start.
- **Teammate Drive Shortcut Setup**:
  - Every teammate must go to Google Drive → *Shared with me* → right-click `AN2DL - TheRegressors` → *Organize → Add shortcut → My Drive*, so `/content/drive/MyDrive/AN2DL - TheRegressors` resolves identically for everyone.
- **Mandatory Coding & Documentation Standards**:
  - **100% English**: All code, `#` comments, markdown cells, print logs, plot titles/labels, and project docs MUST be written in English.
  - **Thorough `#` Comments**: Every function, processing block, augmentation, loss, and key variable MUST be clearly commented using `#` so the final `.zip` notebooks are immediately clear and grading-ready.

---

## 3. Google Drive Directory Structure & Exact Resource Registry

- **Google Drive Root**: `AN2DL - TheRegressors` — ID: `17XQhOakoV8YDeira6fenDRN3BEEODyL_`
  - URL: `https://drive.google.com/drive/folders/17XQhOakoV8YDeira6fenDRN3BEEODyL_`
- **Local Mirror Workspace**: `/Users/gabriele/.gemini/antigravity/scratch/an2dl2627/`

```text
AN2DL - TheRegressors/                          [ID: 17XQhOakoV8YDeira6fenDRN3BEEODyL_]
├── 01_data/                                    [ID: 102knb_yoUGgByfrAgAzhDD2sf9y51_BB]
│   └── an2dl2627.zip                           [ID: 1Onlq0ikg2yCsLYf9jNI8N4F4OaaCqmi6] (2.5 GB)
├── 02_splits/                                  [ID: 1UA9DBGNkUs-KS21yttNBKR-9jNWv8yKb]
│   └── folds.csv                               [ID: 1sgHdGrcQ7c7L8NIQC-ucRqzZz3ejEa9j] (FROZEN 5-fold CV)
├── 03_notebooks/                               [ID: 1KiTRWIhjMNuATNFq2F-k8_JKigWZEoWN] (All 24 cleaned & renamed)
│   ├── 01_exploratory_data_analysis.ipynb               [ID: 1UE2oS0LWqE4K85MZnLk6XwfnbnBg9-Gy]
│   ├── 02_data_forensics_outliers_and_duplicates.ipynb  [ID: 1gMPn3bHqngA7U56nY9pXAr4Qp_ZGA2wp]
│   ├── 03_E01_cross_validation_and_baseline_convnext.ipynb [ID: 1wgn_hrHUHkK5224Y4xLn1wiKIFaNi-_c]
│   ├── 04_E02_data_cleaning_ablation.ipynb              [ID: 1oR53Y0cOzVbYp8ZBcIqV9_6-WXpwWCMw]
│   ├── 05_E03_domain_shift_augmentations_and_tta.ipynb  [ID: 18Cw1ZmFJftNTxQG8tY4VSN2HJFahZeoP]
│   ├── 06_E04_gradcam_explainability_and_error_analysis.ipynb [ID: 17WLliE0Fqa7klGhkoMowyXT4WzuJR0_-]
│   ├── 07_E05_vision_transformer_eva02_base.ipynb       [ID: 1XLPqMsTZKoJWDMbKRJWMR6Scxhd_YDER]
│   ├── 08_E06_convnextv2_base_domain_v3.ipynb           [ID: 11rQ-PKwyLYxawxYYrqHS101K6QXoIrqu]
│   ├── 09_E07_hybrid_caformer_s36_high_res.ipynb        [ID: 19zy0NMQzCIoEBMd-97-COPi9G4GgF46w]
│   ├── 09b_E07_tta_calibration_and_ensemble_audit.ipynb [ID: 1UMR2C4vT2Qs8n4vxDR3SojCdL2CeW98Y]
│   ├── 10_E08_swinv2_base_optical_blur_v4.ipynb         [ID: 1ph0XJxMEv8RfS7ALq3hlxnjYJT_ysg3k]
│   ├── 11_E09_eva02_base_clean_no_mixup.ipynb           [ID: 16JZuOQq6VrXVU0-NNPui0EucjLsaOM_P]
│   ├── 11b_E09b_error_forensics_fft_and_gating_lab.ipynb [ID: 1ftC7pVZ8jNXIM0LfxBrd43GolNFEw8OZ]
│   ├── 12_E10_multiscale_tta_and_pseudo_label_teacher.ipynb [ID: 1kECLFH5DhhJIswpnwpjz-71kxkFGwbj1]
│   ├── 13_E11a_convnext_large_clip_noisy_student.ipynb  [ID: 1xeTTZUHXLmvs5CcBjYR07QRDZ2NflE2F]
│   ├── 14_E11b_eva02_large_noisy_student.ipynb          [ID: 1OYxbju8KbxQttFLXDbLBq7arUCbeLuar]
│   ├── 15_E11c_dinov2_large_noisy_student.ipynb         [ID: 1Cto-kZ9uyjRkodg7zk64pY15SQpwa1Up]
│   ├── 16_E11d_swinv2_large_noisy_student.ipynb         [ID: 1Tsf8FWYmDl7DUFXznrKioYDefBOG9x9b]
│   ├── 17_E12a_super_ensemble_gating_and_calibration.ipynb [ID: 19OdD5uJ9dvQFY8FCwXE2AQyVzTFjfhKH]
│   ├── 18_E12b_convnextv2_large_fcmae_noisy_student.ipynb [ID: 1yd8KKPnnfP7_hYKUQYe-rRshHkJpVE7C]
│   ├── 19_E12c_siglip2_so400m_noisy_student.ipynb       [ID: 1dvRVFHZ2PJ44cx_ilw5HJUJYsO8R2WVr]
│   ├── 20_E12d_convnext_large_clip_384_noisy_student.ipynb [ID: 1Mn9P2lxqDY1Pi9ZVCqXIG21Nw6aHkWBT]
│   ├── 21_E13a_bayes_optimal_wf1_and_swap4_lab.ipynb    [ID: 11H4vQBeNJfcD8r2YA8nlixWE1V2g2E3u]
│   ├── 22_E13b_eva02_large_336_v6_noisy_student.ipynb   [ID: 1uuIXd_MsHiHp8AL8U6Vw9LZefrYKMc6R]
│   ├── 23_E13c_dinov2_large_336_v6_noisy_student.ipynb  [ID: 1iaXUAnpefCZtXIst2kxklaoKeb4w3LWy]
│   ├── 24_E13d_siglip2_so400m_384_dense_wsd_student.ipynb [ID: 1tmBTcoGk5gN2nF79KtHJ0uBZvsxi_Cey]
│   ├── 25_E14a_full8_saerens_stacker_noise_lab.ipynb    [ID: 1LimpQySKWYIZb0owwYya8Fut1eIT3NhV]
│   ├── 26_E14b_convnext_large_dinov3_384_dense_wsd_student.ipynb [ID: 1XQqnOvooOriNOQOFCCb8B1_SdrL5KOHm]
│   ├── 27_E14c_vit_large_dinov3_384_dense_wsd_student.ipynb [ID: 1-ye2sdmxJxTvLMCa4ZKK05WfZMtIkhHY]
│   ├── 28_E14d_eva02_large_448_dense_wsd_student.ipynb    [ID: 1Pq3nTu99KoZNHL9GUVIscYUsBlelBrgh]
│   ├── 29_E14e_pe_core_large_336_dense_wsd_student.ipynb  [ID: 1e6aMQZrIeuoI-GYfzIuoQf8fn1Sk6rhK]
│   ├── 30_E15a_d8_diagonal_tta_and_embedding_graph_lab.ipynb [ID: 1bcCB9O_vDDsB33Pw3nsn0udw7OM76gMM]
│   └── 31_E15b_full_d8_core6_grand8_meta_lab.ipynb        [ID: 1JLMYBWsjTaTLFKhICST0yRMQno0cGVc3]
├── 04_eda_outputs/                             [ID: 1Y4TJkL2tmtCxlQncJam4n9xYexyvGDqj]
│   ├── 01_class_distribution.png … 09_deep_dive_test_regimes.png
│   ├── domain_shift_ks_table.csv, eda_summary.json, deep_dive_summary.json
│   ├── train_forensic_stats.csv, test_forensic_stats.csv, train_near_duplicates.csv
│   ├── train_deep_dive_flags.csv               [ID: 1-1erEpKsD4mr7HaQ0rCgFF8GHQw2b9oA]
│   └── train_dinov2_emb.npy, test_dinov2_emb.npy (float16 DINOv2 ViT-B/14 embeddings)
├── 05_experiments/                             [ID: 1nouml2pw3FWBoelSlcAnd2ErfKvQ2y4k]
│   ├── auto_runs_log.csv                       [ID: 1rZHZybhNAF89aSgYKowPzaQCne_eHFjW]
│   ├── colab_runtime_versions.json             [ID: 1bhrEfxrrHX_2mh3qK8Aep4ghXbNaoRzT]
│   ├── E01_convnext_small_baseline/            [ID: 1676jW6dfRXt1gd8OMQzeJKlCgrJUkXcz]
│   │   ├── checkpoints/fold{0..4}_best.pt
│   │   ├── config.json, metrics.json, history.json, learning_curves.png, confusion_matrix_E01.png
│   │   ├── oof_probs.npy                       [shape: (4328, 10), float32]
│   │   └── test_probs.npy                      [shape: (14736, 10), float32]
│   ├── E02a_convnext_small_clean/              [ID: 1PLI6Xdin2YSMc_KDe4_hCgaRlF4XfPmA]
│   │   ├── checkpoints/fold{0..4}_best.pt
│   │   ├── config.json, metrics.json, history.json, learning_curves.png, confusion_matrix_E02a.png, per_class_f1_vs_E01.png
│   │   ├── oof_probs.npy                       [shape: (4328, 10), float32]
│   │   └── test_probs.npy                      [shape: (14736, 10), float32]
│   ├── E02b_convnext_small_clean_dupweight/    [ID: 1mgTBlA9dW5pmcJt1Mou76dMIZno5-7Aw]
│   │   ├── checkpoints/fold{0..4}_best.pt
│   │   ├── config.json, metrics.json, history.json, confusion_matrix_E02b.png
│   │   ├── oof_probs.npy                       [shape: (4328, 10), float32]
│   │   └── test_probs.npy                      [shape: (14736, 10), float32]
│   └── E03_convnext_small_domain_augs/         [ID: 1oY07KXDQcMWKHqAjpN9voRb6rVByUKxK]
│       ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz
│       ├── config.json, metrics.json, history.json, learning_curves.png, aug_preview_E03.png, confusion_matrix_E03*.png
│       ├── oof_probs.npy, oof_probs_notta.npy, oof_probs_tta.npy, oof_shifted_probs.npy
│       └── test_probs.npy, test_probs_notta.npy, test_probs_tta.npy
│   └── E04_explainability_and_error_audit/     [ID: 199iSKZjDpiFt-hogZup0-9uw_6zATsLi]
│       ├── gpu_runtime_versions.json           [ID: 1v67bVoUYBqwtg_cF_nau_UXBP2giYfHo]
│       ├── calibration_ablation.json, summary_E04.json, e03_high_conf_disagreements.csv
│       └── 01_calibration_nested_cv.png … 05_e03_latent_tsne.png
│   └── E05_eva02_base_336/                     [ID: 1hb2BXDd20bgJLU11mWNfA1csoz_3iagV]
│       ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz
│       ├── config.json, metrics.json, history.json, ensemble_E03_E05_summary.json, gpu_runtime_versions.json
│       ├── learning_curves.png, confusion_matrix_E05.png, aug_preview_E05_336.png
│       ├── oof_probs.npy, oof_probs_notta.npy, oof_probs_tta.npy, oof_shifted_probs.npy
│       └── test_probs.npy, test_probs_notta.npy, test_probs_tta.npy, ensemble_E03_E05_test_probs.npy
│   └── E06_convnextv2_base_288/                [ID: 1J49l6gnHuyFXHi6oVpsteFWAhROblw1u]
│       ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz
│       ├── config.json, metrics.json, history.json, ensemble_E03_E05_E06_summary.json, gpu_runtime_versions.json
│       ├── learning_curves.png, confusion_matrix_E06.png, aug_preview_E06_288.png
│       ├── oof_probs.npy, oof_probs_notta.npy, oof_probs_tta.npy, oof_shifted_probs.npy
│       └── test_probs.npy, test_probs_notta.npy, test_probs_tta.npy, ensemble_E03_E05_E06_test_probs.npy
│   └── E07_caformer_s36_384/                   [ID: 1psC-PPKDIiz1-Fs6K_1q5H4gV1R2CTA0]
│       ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz
│       ├── config.json, metrics.json, history.json, ensemble_E07_summary.json, gpu_runtime_versions.json
│       ├── learning_curves.png, confusion_matrix_E07.png, aug_preview_E07_384.png
│       ├── oof_probs.npy, oof_probs_notta.npy, oof_probs_tta.npy, oof_shifted_probs.npy
│       └── test_probs.npy, test_probs_notta.npy, test_probs_tta.npy, ensemble_v3_E06_E07_test_probs.npy, ensemble_4m_E03_E05_E06_E07_test_probs.npy
│   └── E08_swinv2_base_256/                    [ID: 1NSaewZeie-U_FCHphTM4wOG16ETAGJxP]
│       ├── checkpoints/fold{0..4}_best.pt
│       ├── config.json, metrics.json, ensemble_E08_summary.json, gpu_runtime_versions.json
│       ├── oof_probs.npy, oof_shifted_probs.npy
│       └── test_probs.npy, ens_triad_test.npy
│   └── E09_eva02_base_336_v4/                  [ID: 1lXUgY5HGX579dqUWx0ILuyAuhtLjrJ1v]
│       ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_history.json
│       ├── config.json, metrics.json, history.json, ensemble_E09_summary.json, gpu_runtime_versions.json
│       ├── oof_probs*.npy, oof_shifted_probs.npy, test_probs*.npy
│       └── ensemble_modern_quartet_oof_clean_probs.npy, ensemble_modern_quartet_test_probs.npy
│   └── E09b_forensic_audit/                    [ID: 1azjfyDVhPIgztoZfvZwAjMG48YbDIVtG]
│       ├── 01_loud_mistakes_blind_grid.png … 05_fft_radial_spectrum_and_energy.png
│       └── e09b_confident_mistakes_table.csv, e09b_forensic_audit_summary.json, e09b_multiscale_probe.json
│   └── E10_multiscale_teacher/                 [ID: 1Oah1Aku5qxXly0_uRL3gPZVA2wJowMMu]
│       ├── cache/E06..E09_fold{0..4}_ms.npz + E06..E09_multiscale_all.npz
│       ├── E06..E09_ms_{oof_clean,test}_probs.npy, teacher_E10_{oof_clean,test}_probs.npy
│       └── teacher_E10_test_pseudo_metadata.csv, train_sample_weights_E10.csv, e10_multiscale_teacher_summary.json
│   └── E11a_convnext_large_clip_256_student_v5/[ID: 1c4KIX-gVdbKYMv_UOjGblEWOZb57RTM3]
│       ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz + fold{0..4}_history.json
│       ├── config.json, metrics.json, history.json, gpu_runtime_versions.json, learning_curves.png, confusion_matrix_E11a.png
│       ├── oof_probs*.npy, test_probs*.npy (full8, c224, c200, ms12)
│       └── ensemble_5m_{static,gated2}_{oof_clean,test}_probs.npy (Gen-2 Teacher Pool, NormNLL=0.3717!)
│   └── E11b_eva02_large_mim38m_280_student_v5b/[ID: 16Z69ll7ADK-oML_3Lz4k5MwaBbWGyvEl]
│       ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz + fold{0..4}_history.json
│       ├── config.json, metrics.json, history.json, gpu_runtime_versions.json, learning_curves.png, confusion_matrix_E11b.png
│       ├── oof_probs*.npy, oof_opt_ms_clean_probs.npy, test_probs*.npy, test_opt_ms_probs.npy
│       └── ensemble_6m_{static,gated2}_{oof_clean,test}_probs.npy (Gen-3 Balanced Teacher Pool, NormNLL=0.3586!)
│   ├── E11c_dinov2_large_reg4_252_student_v5b/ (metrics.json, config.json, checkpoints, Static7 OOF/test probs)
│   ├── E11d_swinv2_large_256_student_v5b/     (metrics.json, config.json, checkpoints, Static7 OOF/test probs)
│   ├── E12a_super_ensemble_gating_calibration/[ID: 1ogW_TSVCoO7BdWuL6mm0k8kxGnfUiQ5z]
│   │   ├── config.json, metrics.json, gpu_runtime_versions.json, 3 diagnostic PNGs
│   │   └── ensemble_{4large_grb_perclass,4large_static,8model_grb_perclass}_*_probs.npy + teacher_E12a_gen4_*_probs.npy
│   ├── E12b_convnextv2_large_fcmae_288_student_gen4/[ID: 1ZdhNChAHeXFhStd7dtQCRjbpiotnlO6Q]
│   │   ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz + fold{0..4}_history.json
│   │   ├── config.json, metrics.json, history.json, gpu_runtime_versions.json, learning_curves.png, confusion_matrix_E12b.png
│   │   └── oof_opt_ms_clean_probs.npy, oof_shifted_probs.npy, test_opt_ms_probs.npy, ensemble_5large_*_probs.npy
│   ├── E12c_siglip2_so400m_256_student_gen4/    [ID: 17lgQLR2_XCilW5GgzQmwNyNuFCIh-lf-]
│   │   ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz + fold{0..4}_history.json
│   │   ├── config.json, metrics.json, history.json, gpu_runtime_versions.json, learning_curves.png, confusion_matrix_E12c.png
│   │   └── oof_opt_ms_clean_probs.npy, oof_shifted_probs.npy, test_opt_ms_probs.npy, ensemble_{5large_core,6large_all}_*_probs.npy
│   ├── E12d_convnext_large_clip_384_student_v6/ [ID: 1ac8QAO72o3Zx4fT4BWeRdZMONp5OEUkm]
│   │   ├── checkpoints/fold{0..4}_best.pt + fold{0..4}_cache.npz + fold{0..4}_history.json
│   │   ├── config.json, metrics.json, history.json, gpu_runtime_versions.json, learning_curves.png, confusion_matrix_E12d.png
│   │   └── oof_opt_ms_clean_probs.npy, oof_shifted_probs.npy, test_opt_ms_probs.npy, ensemble_{Swap_4L,Core_5L}_*_probs.npy + teacher_E12d_gen5_*_probs.npy
│   └── E13a_bayes_optimal_wf1_and_swap4_lab/   [ID: 1HqVBlfIlPZgla_Hn-NWBtGpU5yr0GXPR] (metrics.json, config.json, gpu_runtime_versions.json, e13a_bayes_optimal_audit.png)
├── 06_submissions/                             [ID: 1Rxa5RhSBcG5Ltt3813MFPkX-HycoWMhE]
│   ├── E01_convnext_small_baseline_cv0.8377.csv         [ID: 15A4Qeg-syP5XzDeiBo_7u3x4klMF5CZQ]
│   ├── E02a_convnext_small_clean_cv0.8441.csv           [ID: 19QLMe6vmCJVd8KN8YWIJA85Phz5rGQ1I]
│   ├── E02b_convnext_small_clean_dupweight_cv0.8395.csv [ID: 1lOyKOriU_iMBLrmSvytV0PqjaLKgKwaY]
│   ├── E03_convnext_small_domain_augs_tta_cv0.8549.csv  [ID: 179kVmi0SKTjlrEg3FbpUoxvAotPpVOU3]
│   ├── E05_eva02_base_336_tta_cv0.8432.csv              [ID: 1pRrcjk_n6NEA0_mg9FSck3bzAyzH51FB]
│   ├── E05_blend_E03_convnext_eva02_cv0.8616.csv        [ID: 1HKmVhpWxDcPHcx7Z529WxGqFqAvLJ3xz]
│   ├── E06_convnextv2_base_288_tta_cv0.8536.csv         [ID: 1mXwMRTliO9Y-NpJ15wt1k7Na0YOBZSVM]
│   ├── E06_blend3_E03_E05_E06_cv0.8628.csv              [ID: 1RMogRIBmzjDhayzkRyeLRKmfmLXk28CM]
│   ├── E07_caformer_s36_384_notta_cv0.8557.csv          [ID: 1QCsfu8Q8gKu6-MtGFfe7bJspsfd-RNaG]
│   ├── E07_blend2_v3_E06_E07_cv0.8602.csv               [ID: 1nj0OEPBarAKotN6htEeZA4fmuH-bGtSi]
│   ├── E07_blend4_normshift_E03_E05_E06_E07_cv0.8630.csv [ID: 1W3a7z4K4qSLi-IuWGcQW4AmLpPnec0-l]
│   ├── E07_tta_blend2_v3_E06_E07_cv0.8628.csv           [ID: 1WjaoXVmHn_iJJgDZsAy5mh1KfApSNcGN]
│   ├── E07_tta_blend4_nll_E03_E05_E06_E07_cv0.8647.csv  [ID: 1S_s4MAitaPYHlsax7vRc3ql8sbhgPVNK]
│   ├── E08_swinv2_base_256_tta_cv0.8556.csv             [ID: 16HUW9Mg5Em-UMIOqbxjGfkGdBwLKUAa8]
│   ├── E08_blend3_modern_E06_E07_E08_cv0.8646.csv       [ID: 1tGl9wHdHgnQvkvY4Y6WJYROaI9KMx-1x]
│   ├── E08_blend5_all_E03_E05_E06_E07_E08_cv0.8661.csv  [ID: 1o237ByS1zSv32HU-5lFrkk8E2aty_CfF]
│   ├── E09_eva02_base_336_v4_tta_cv0.8527.csv           [ID: 1tDOyILEsmQ84Au8NUBakQkAKRnIquSKA]
│   ├── E09_blend4_modern_E06_E07_E08_E09_cv0.8659.csv   [ID: 190bWlyNcAPmbPmfR47zGvRmkr0Mj4cLF]
│   ├── E09_blend5_E03_E06_E07_E08_E09_cv0.8669.csv      [ID: 1x_HO3HFaHMAH_DqW9K0CD3aUUYvWRV1c]
│   ├── E09b_gated2_quartet_E06_E07_E08_E09_cv0.8671.csv [ID: 14wVTIfJmCV8ybrGZG90XFpMj-np2NfuO]
│   ├── E09b_gated2_prior025_quartet_E06_E07_E08_E09_cv0.8675.csv [ID: 1GWGUtSdHWKwLwUYrNVlYuhWwFoiOb8eQ]
│   ├── E10_ms_gated2_quartet_E06_E07_E08_E09_cv0.8634.csv [ID: 1Arrk9gQrKreoWb9WWXvUmf17ZPcbCKuk]
│   ├── E10_ms_gated2_prior025_quartet_E06_E07_E08_E09_cv0.8649.csv [ID: 1pDI425bP-eLxykLQbUK2fMSDsP-VmXkU]
│   ├── E10_ms_gated2_prior050_quartet_E06_E07_E08_E09_cv0.8640.csv [ID: 1FW211bKJZLheGOmWFCkjI6bwBsz7sEhu]
│   ├── E11a_convnext_large_clip_256_student_v5_cv0.8621.csv [ID: 1rB6HBnaWdaS0vSDy1RMj9A17qa9FCbnO]
│   ├── E11a_blend5_static_E10quartet_E11a_cv0.8698.csv [ID: 1A9EJvsX5JzbhaImjvbYMuJ_bu085RPY6]
│   ├── E11a_blend5_gated2_E10quartet_E11a_cv0.8690.csv [ID: 1J29lr-u3j2ujyUXQHCgojfaANCmy0LWs]
│   ├── E11b_eva02_large_mim38m_280_student_v5b_cv0.8746.csv [ID: 14SxKnMFJrdzuoJq4sH00CccWlnGO4Lvj]
│   ├── E11b_blend6_static_E10_E11a_E11b_cv0.8751.csv [ID: 10tIpGkx2jLTtQkjt2-sZr5dNec0beqIU]
│   ├── E11b_blend6_gated2_E10_E11a_E11b_cv0.8751.csv [ID: 1gG7DDgUVcBPiQYRBrXgsj8Zq-HATj7-c]
│   ├── E11c_dinov2_large_reg4_252_student_v5b_cv0.8663.csv (LB 0.8720)
│   ├── E11c_blend7_static_E10_E11ab_E11c_cv0.8758.csv (BEST LB 0.8785, #3/154!)
│   ├── E11d_swinv2_large_256_student_v5b_cv0.8621.csv  [ID: 11DVU7ozi1UtP7JERJ1loP6YGpD7lvfPz] (LB 0.8689)
│   ├── E11d_blend7_static_E10_E11ab_E11d_cv0.8732.csv  [ID: 1va3nUfyoKooKxhU9x4HDqh_U759kdtTY] (LB 0.8775)
│   ├── E12a_4large_grb_perclass_cv0.8757.csv           [ID: 1YwPZoCKPSIVj_0mPR0Vsem7RpUTUrz2o] (BEST LB 0.8789!)
│   ├── E12a_4large_static_cv0.8744.csv                 [ID: 1mKLg_9lsUBKwpeJahTgVThhxYmDhsWiy] (LB 0.8787 Anchor)
│   ├── E12a_8model_grb_perclass_cv0.8762.csv           [ID: 13AyXZ4Gp5ksYz3C_VL_9-2ms2fJ0kEut] (LB 0.8786)
│   ├── E12b_5large_grb_perclass_cv0.8761.csv           [ID: 12QSQ2fC6DhCSMexLj6nxYEPwxrB-tzwG] (LB 0.8785)
│   ├── E12b_5large_static_cv0.8741.csv                 [ID: 1-qJ_5qkFEtIoNC9fKegLDJzCq5xsAXzo] (LB 0.8784)
│   ├── E12b_convnextv2_large_fcmae_288_student_gen4_cv0.8648.csv [ID: 11-COiVXNn4DLMbRrC881GLL0qcaIT6vl] (LB 0.8730, #3 Single!)
│   ├── E12c_siglip2_so400m_256_student_gen4_cv0.8644.csv [ID: 14qxud4YI5U7EdGd3J34AzxXOHMUOPqAb] (LB 0.8734, #3 Single!)
│   ├── E12c_6large_all_grb_perclass_cv0.8760.csv       [ID: 10I6kQarCxgRoXv3zzLvOwBo9E5sdgVlX] (LB 0.8785)
│   ├── E12c_5large_core_static_cv0.8737.csv            [ID: 1DTF2iRWhbsmpiux7rilwQIUw1UJX2Um1] (LB 0.8785)
│   ├── E12d_convnext_large_clip_384_student_v6_cv0.8716.csv [ID: 14Y1dIJjKHupREUXgOVuQ9gpBmB2yVl3R] (NEW #1 SINGLE 0.8772!)
│   ├── E12d_Swap_4L_static_cv0.8770.csv                [ID: 1cGzz26jfTcWXZwh0xUdVTZf657Ryv5pg] (LB 0.8793)
│   ├── E12d_Core_5L_grb_perclass_cv0.8779.csv          [ID: 1nfrzX4uvnz0Wr54brBCWSI2w2vcHk_Ym] (LB 0.8784)
│   ├── E13a_Swap_4L_static_bayes_opt_cv0.8801.csv      [ID: 1Ff7eQyKFQx_fY6hLN0an_k34Lo4cq9Gq] (LB 0.8811)
│   ├── E13a_Swap_4L_grb_bayes_opt_cv0.8802.csv         [ID: 1bU28689IJHLtKr-R2kjQFuXOAodZGPTh] (LB 0.8807)
│   ├── E13a_Swap_4L_grb_argmax_cv0.8786.csv            [ID: 1hsqIkYLwIZBuT1Ots0a_qbdplvQJFids] (LB 0.8787)
│   ├── E13c_dinov2_large_336_student_v6_cv0.8754.csv   [ID: 15l0RoocXxg9rgeTFywKJ6IdCX4M8O7sT] (#2 SINGLE 0.8811!)
│   ├── E13c_Swap4_E13c_static_argmax_cv0.8790.csv      [ID: 1Z9QxlgwoGutK2d5Z5y0bYCK2HeLp2Yz7] (LB 0.8791)
│   ├── E13c_Swap4_E13c_static_bayes_opt_cv0.8827.csv   [ID: 1XS8AUGHdH9jdom9kq4qqjL8opab21pMw] (LB 0.8813)
│   ├── E13b_eva02_large_336_student_v6_cv0.8765.csv    [ID: 1qBcbOaV7w-RxvY_OzDoiHatvbhhFMI-N] (#1 SINGLE 0.8815!)
│   ├── E13b_Add5_E13b_static_argmax_cv0.8795.csv       [ID: 1SckbYQkfVSrZwSAFIh0Xh56vhnctmwMA] (Argmax Best 0.8804)
│   ├── E13b_Add5_E13b_static_bayes_opt_cv0.8810.csv    [ID: 1XKAJUThx1hP_d-HqbRrhZRffGDcrbCt2] (LB 0.8826)
│   ├── E13d_siglip2_so400m_384_dense_wsd_cv0.8790.csv  [ID: 1pN92DLWwGhhCpeWYipC3ZIKslU9YpQ5T] (#1 SINGLE 0.8818!)
│   ├── E13d_Quartet_v6_Pure_static_reg_argmax_cv0.8834.csv [ID: 1SVE8fgK4woCIoW0SlOaQTRTgNxWlqVgC] (Argmax Best 0.8812!)
│   ├── E13d_Quartet_v6_Pure_static_reg_bayes_opt_cv0.8841.csv [ID: 1GMiBEjDtEofY9Fk4oe2gCkZRsAjkQf7w] (NEW ALL-TIME BEST 0.8840 #2/167!)
│   ├── E14a_Stacker_C002_bayes_opt_cv0.8830.csv       [ID: 1gtEPXEuPSF-VZRrARx-FvVqEOwdv0Fm-] (LB 0.8865)
│   ├── E14d_eva02_large_448_dense_wsd_cv0.8823.csv   [ID: 1HD3daBjdvh0iv2G4ghwPohcUxWET_Gbo] (#1 CV Solo 0.8823, LB 0.8820)
│   ├── E14d_Grand7_AllHiRes_ProbBMA_NoSW_bayes_opt_cv0.8832.csv [ID: 1Bf5Cwk23SmrqJt8DYJuvKg6pgJcHfX60] (LB 0.8851)
│   ├── E14d_Grand7_AllHiRes_LR_C002_WinLap_StackerV2_bayes_opt_cv0.8856.csv [ID: 1NQhw5db82b2KkaIyg1vsKfaijngpp_fw] (LB 0.8866)
│   ├── E15a_Grand7_D4D8_ProbBMA_NoSW_bayes_opt_cv0.8839.csv [ID: 1ia5D1a79e-_mQmz7jGWHL-DmkTCPUvfj] (NEW PURE RECORD LB 0.8855!)
│   ├── E15a_Grand7_D4D8_StackerV2_bayes_opt_cv0.8842.csv [ID: 1oU7YuMeflwpMNhqiTPZQrsHuIOzSLtjS] (LB 0.8876)
│   ├── E15a_Grand7_GrandMeta_EmbGraph_bayes_opt_cv0.8842.csv [ID: 13_hC33FLCgHuOoPyiJq2YZUVJ_84Y2mp] (LB 0.8876)
│   ├── E14e_pe_core_large_336_dense_wsd_cv0.8798.csv [ID: 1IFIU86deM7u7DjkE0b3l_EvgRlvgmgU1] (NEW #1 SOLO LB 0.8877!)
│   ├── E14e_Core6_Top_ProbBMA_NoSW_bayes_opt_cv0.8833.csv [ID: 1t_WFiXqEcmYpSQen9N9Ta53cRpROUSu3] (NEW PURE RECORD LB 0.8865!)
│   └── E14e_Core6_Top_LR_C003_WinLap_StackerV2_bayes_opt_cv0.8829.csv [ID: 1-VT6M7P8XXtxVdXADnQ-bL1Qylq65vw-] (NEW ALL-TIME BEST LB 0.8881!)
├── 07_report_and_final_zip/                    [ID: 1eFfVi5IfYhkxX4LSWyYIVYXyDTkNFXp3]
│   ├── figures_E04/                            (5 Overleaf-ready PNG figures from E04)
│   └── figures_overview/                       [ID: 1FYZu7vbqGnEYiRgfoZbPlLHBfUGIjk0F] (4 README/Report architecture & progression PNGs)
├── _archive_internal/                          [ID: 1LzUp4vHnU0zO2rTZ9glaXn1JJBwl20Bw] (Archived superseded root docs/drafts)
├── experiment_log (Google Sheet, tab: experiment_log) [ID: 1iuo420qgLkB0gFsDOYSCPjFGKosZVzJiOGjtTQg1jpU]
├── APPENDIX_B_AI_USAGE (Google Doc)            [ID: 1rEpUAAe_UuVCFa7PeeBsw-gwpwoIcsTx1FmGJXYOZyc]
├── ORAL_STUDY_GUIDE (Google Doc)               [ID: 1z2wmLyGi3EIRm1K9exGMsPjtaetvcEeN1bYjql6D1sk] (Exclude from final .zip)
├── PROJECT_CONTEXT (Google Doc)                [ID: 1UbFRAoqPDelhVKHfopBo7Zvkz8TQQNHyz-j6GFUcc7k] (This handoff doc)
└── README.md                                   [ID: 1BvbWVeG3TqViAU1eRUHw1xDSfi_w4JCw]
```

### Direct Links & GitHub Repository Tree
- **Private GitHub Repo**: `https://github.com/gabrielemartorano04/AN2DL_TheRegressors_26-27`
- **Google Doc `PROJECT_CONTEXT`**: `https://docs.google.com/document/d/1UbFRAoqPDelhVKHfopBo7Zvkz8TQQNHyz-j6GFUcc7k/edit`
- **Google Doc `APPENDIX_B_AI_USAGE`**: `https://docs.google.com/document/d/1rEpUAAe_UuVCFa7PeeBsw-gwpwoIcsTx1FmGJXYOZyc/edit`
- **Google Doc `ORAL_STUDY_GUIDE`**: `https://docs.google.com/document/d/1z2wmLyGi3EIRm1K9exGMsPjtaetvcEeN1bYjql6D1sk/edit`
- **Google Sheet `experiment_log`**: `https://docs.google.com/spreadsheets/d/1iuo420qgLkB0gFsDOYSCPjFGKosZVzJiOGjtTQg1jpU`
- **Colab Notebook 01 (`01_exploratory_data_analysis.ipynb`)**: `https://colab.research.google.com/drive/1UE2oS0LWqE4K85MZnLk6XwfnbnBg9-Gy`
- **Colab Notebook 02 (`02_data_forensics_outliers_and_duplicates.ipynb`)**: `https://colab.research.google.com/drive/1gMPn3bHqngA7U56nY9pXAr4Qp_ZGA2wp`
- **Colab Notebook 03 (`03_E01_cross_validation_and_baseline_convnext.ipynb`)**: `https://colab.research.google.com/drive/1wgn_hrHUHkK5224Y4xLn1wiKIFaNi-_c`
- **Colab Notebook 04 (`04_E02_data_cleaning_ablation.ipynb`)**: `https://colab.research.google.com/drive/1oR53Y0cOzVbYp8ZBcIqV9_6-WXpwWCMw`
- **Colab Notebook 05 (`05_E03_domain_shift_augmentations_and_tta.ipynb`)**: `https://colab.research.google.com/drive/18Cw1ZmFJftNTxQG8tY4VSN2HJFahZeoP`
- **Colab Notebook 06 (`06_E04_gradcam_explainability_and_error_analysis.ipynb`)**: `https://colab.research.google.com/drive/17WLliE0Fqa7klGhkoMowyXT4WzuJR0_-`
- **Colab Notebook 07 (`07_E05_vision_transformer_eva02_base.ipynb`)**: `https://colab.research.google.com/drive/1XLPqMsTZKoJWDMbKRJWMR6Scxhd_YDER`
- **Colab Notebook 08 (`08_E06_convnextv2_base_domain_v3.ipynb`)**: `https://colab.research.google.com/drive/11rQ-PKwyLYxawxYYrqHS101K6QXoIrqu`
- **Colab Notebook 09 (`09_E07_hybrid_caformer_s36_high_res.ipynb`)**: `https://colab.research.google.com/drive/19zy0NMQzCIoEBMd-97-COPi9G4GgF46w`
- **Colab Notebook 09b (`09b_E07_tta_calibration_and_ensemble_audit.ipynb`)**: `https://colab.research.google.com/drive/1UMR2C4vT2Qs8n4vxDR3SojCdL2CeW98Y`
- **Colab Notebook 10 (`10_E08_swinv2_base_optical_blur_v4.ipynb`)**: `https://colab.research.google.com/drive/1ph0XJxMEv8RfS7ALq3hlxnjYJT_ysg3k`
- **Colab Notebook 11 (`11_E09_eva02_base_clean_no_mixup.ipynb`)**: `https://colab.research.google.com/drive/16JZuOQq6VrXVU0-NNPui0EucjLsaOM_P`
- **Colab Notebook 11b (`11b_E09b_error_forensics_fft_and_gating_lab.ipynb`)**: `https://colab.research.google.com/drive/1ftC7pVZ8jNXIM0LfxBrd43GolNFEw8OZ`
- **Colab Notebook 12 (`12_E10_multiscale_tta_and_pseudo_label_teacher.ipynb`)**: `https://colab.research.google.com/drive/1kECLFH5DhhJIswpnwpjz-71kxkFGwbj1`
- **Colab Notebook 13 (`13_E11a_convnext_large_clip_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1xeTTZUHXLmvs5CcBjYR07QRDZ2NflE2F`
- **Colab Notebook 14 (`14_E11b_eva02_large_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1OYxbju8KbxQttFLXDbLBq7arUCbeLuar`
- **Colab Notebook 15 (`15_E11c_dinov2_large_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1Cto-kZ9uyjRkodg7zk64pY15SQpwa1Up`
- **Colab Notebook 16 (`16_E11d_swinv2_large_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1Tsf8FWYmDl7DUFXznrKioYDefBOG9x9b`
- **Colab Notebook 17 (`17_E12a_super_ensemble_gating_and_calibration.ipynb`)**: `https://colab.research.google.com/drive/19OdD5uJ9dvQFY8FCwXE2AQyVzTFjfhKH`
- **Colab Notebook 18 (`18_E12b_convnextv2_large_fcmae_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1yd8KKPnnfP7_hYKUQYe-rRshHkJpVE7C`
- **Colab Notebook 19 (`19_E12c_siglip2_so400m_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1dvRVFHZ2PJ44cx_ilw5HJUJYsO8R2WVr`
- **Colab Notebook 20 (`20_E12d_convnext_large_clip_384_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1Mn9P2lxqDY1Pi9ZVCqXIG21Nw6aHkWBT`
- **Colab Notebook 21 (`21_E13a_bayes_optimal_wf1_and_swap4_lab.ipynb`)**: `https://colab.research.google.com/drive/11H4vQBeNJfcD8r2YA8nlixWE1V2g2E3u`
- **Colab Notebook 22 (`22_E13b_eva02_large_336_v6_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1uuIXd_MsHiHp8AL8U6Vw9LZefrYKMc6R`
- **Colab Notebook 23 (`23_E13c_dinov2_large_336_v6_noisy_student.ipynb`)**: `https://colab.research.google.com/drive/1iaXUAnpefCZtXIst2kxklaoKeb4w3LWy`
- **Colab Notebook 24 (`24_E13d_siglip2_so400m_384_dense_wsd_student.ipynb`)**: `https://colab.research.google.com/drive/1tmBTcoGk5gN2nF79KtHJ0uBZvsxi_Cey`
- **Colab Notebook 26 (`26_E14b_convnext_large_dinov3_384_dense_wsd_student.ipynb`)**: `https://colab.research.google.com/drive/1XQqnOvooOriNOQOFCCb8B1_SdrL5KOHm`
- **Colab Notebook 27 (`27_E14c_vit_large_dinov3_384_dense_wsd_student.ipynb`)**: `https://colab.research.google.com/drive/1-ye2sdmxJxTvLMCa4ZKK05WfZMtIkhHY`
- **Colab Notebook 28 (`28_E14d_eva02_large_448_dense_wsd_student.ipynb`)**: `https://colab.research.google.com/drive/1Pq3nTu99KoZNHL9GUVIscYUsBlelBrgh`
- **Colab Notebook 29 (`29_E14e_pe_core_large_336_dense_wsd_student.ipynb`)**: `https://colab.research.google.com/drive/1e6aMQZrIeuoI-GYfzIuoQf8fn1Sk6rhK`
- **Colab Notebook 30 (`30_E15a_d8_diagonal_tta_and_embedding_graph_lab.ipynb`)**: `https://colab.research.google.com/drive/1bcCB9O_vDDsB33Pw3nsn0udw7OM76gMM`
- **Colab Notebook 31 (`31_E15b_full_d8_core6_grand8_meta_lab.ipynb`)**: `https://colab.research.google.com/drive/1JLMYBWsjTaTLFKhICST0yRMQno0cGVc3`

```text
AN2DL_TheRegressors_26-27/ (GitHub Private Repo)
├── .gitignore                          # Blocks *.zip, dataset *.png, *.pt, *.npy, kaggle.json (allows docs/figures/*.png)
├── requirements.txt
├── README.md                           # Visual README with pipeline, architecture tables & benchmark progression
├── docs/
│   ├── PROJECT_CONTEXT.md              # Full technical logbook & LLM handoff
│   ├── APPENDIX_B_AI_USAGE.md          # Mandatory Overleaf Appendix B AI/models/tools audit log
│   ├── ORAL_STUDY_GUIDE.md             # Internal Italian oral-exam Q&A guide (exclude from final .zip)
│   ├── L4_GPU_OPTIMIZATION_GUIDE.md    # Internal L4 Fast Engine v3/v4 playbook (exclude from final .zip)
│   └── figures/                        # Architecture, pipeline, Grad-CAM & LB progression PNGs
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, seeding, AMP/Auto-GPU Engine v5 profile, SSD unpack, GitHub sync
│   ├── dataset.py                      # RAM preloader + GalaxyDataset + frozen folds.csv & test loader
│   ├── augmentations.py                # d4_baseline & domain_shift_v1..v6 + pl_v6 + DownscaleBlur + ShiftedVal_v1/v2 + TTA
│   ├── explainability.py               # GradCAM, D4 Augmented Grad-CAM, overlay helper & Nested-CV calibration audit
│   ├── ensembling.py                   # Leakage-free Nested-CV temp calibration & Test-Aligned weighted NLL ensembling
│   ├── metrics.py                      # Weighted F1, full OOF report, confusion matrix, training curves, submission check
│   └── build_frozen_folds.py           # Reproducible StratifiedGroupKFold (cos>=0.990) generator
├── splits/
│   └── folds.csv                       # Frozen 5-fold CV split (zero duplicate leakage)
├── notebooks/                          # 26 cleaned, delivery-ready notebooks with human-readable filenames
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_forensics_outliers_and_duplicates.ipynb
│   ├── 03_E01_cross_validation_and_baseline_convnext.ipynb
│   ├── 04_E02_data_cleaning_ablation.ipynb
│   ├── 05_E03_domain_shift_augmentations_and_tta.ipynb
│   ├── 06_E04_gradcam_explainability_and_error_analysis.ipynb
│   ├── 07_E05_vision_transformer_eva02_base.ipynb
│   ├── 08_E06_convnextv2_base_domain_v3.ipynb
│   ├── 09_E07_hybrid_caformer_s36_high_res.ipynb
│   ├── 09b_E07_tta_calibration_and_ensemble_audit.ipynb
│   ├── 10_E08_swinv2_base_optical_blur_v4.ipynb
│   ├── 11_E09_eva02_base_clean_no_mixup.ipynb
│   ├── 11b_E09b_error_forensics_fft_and_gating_lab.ipynb
│   ├── 12_E10_multiscale_tta_and_pseudo_label_teacher.ipynb
│   ├── 13_E11a_convnext_large_clip_noisy_student.ipynb
│   ├── 14_E11b_eva02_large_noisy_student.ipynb
│   ├── 15_E11c_dinov2_large_noisy_student.ipynb
│   ├── 16_E11d_swinv2_large_noisy_student.ipynb
│   ├── 17_E12a_super_ensemble_gating_and_calibration.ipynb
│   ├── 18_E12b_convnextv2_large_fcmae_noisy_student.ipynb
│   ├── 19_E12c_siglip2_so400m_noisy_student.ipynb
│   ├── 20_E12d_convnext_large_clip_384_noisy_student.ipynb
│   ├── 21_E13a_bayes_optimal_wf1_and_swap4_lab.ipynb
│   ├── 22_E13b_eva02_large_336_v6_noisy_student.ipynb
│   ├── 23_E13c_dinov2_large_336_v6_noisy_student.ipynb
│   ├── 24_E13d_siglip2_so400m_384_dense_wsd_student.ipynb
│   ├── 25_E14a_full8_saerens_stacker_noise_lab.ipynb
│   ├── 26_E14b_convnext_large_dinov3_384_dense_wsd_student.ipynb
│   ├── 27_E14c_vit_large_dinov3_384_dense_wsd_student.ipynb
│   ├── 28_E14d_eva02_large_448_dense_wsd_student.ipynb
│   ├── 29_E14e_pe_core_large_336_dense_wsd_student.ipynb
│   ├── 30_E15a_d8_diagonal_tta_and_embedding_graph_lab.ipynb
│   └── 31_E15b_full_d8_core6_grand8_meta_lab.ipynb
└── results/
    ├── auto_runs_log.csv
    ├── eda/                            # Lightweight JSON/CSV EDA summaries
    ├── E01_convnext_small_baseline/    # config.json & metrics.json
    ├── E02a_convnext_small_clean/      # config.json & metrics.json
    ├── E02b_convnext_small_clean_dupweight/ # config.json & metrics.json
    ├── E03_convnext_small_domain_augs/ # config.json & metrics.json
    ├── E04_explainability_and_error_audit/  # summary_E04.json, calibration_ablation.json & gpu_runtime_versions.json
    ├── E05_eva02_base_336/             # config.json, metrics.json & ensemble_E03_E05_summary.json
    ├── E06_convnextv2_base_288/        # config.json, metrics.json & ensemble_E03_E05_E06_summary.json
    ├── E07_caformer_s36_384/           # config.json, metrics.json, ensemble summaries & runtime log
    ├── E08_swinv2_base_256/            # config.json, metrics.json, ensemble_E08_summary.json & runtime log
    ├── E09_eva02_base_336_v4/          # config.json, metrics.json, ensemble_E09_summary.json & runtime log
    ├── E09b_forensic_audit/            # e09b_forensic_audit_summary.json, e09b_multiscale_probe.json & runtime log
    ├── E10_multiscale_teacher/         # e10_multiscale_teacher_summary.json & gpu_runtime_versions.json
    ├── E11a_convnext_large_clip_256_student_v5/  # config.json, metrics.json & runtime log
    ├── E11b_eva02_large_mim38m_280_student_v5b/ # config.json, metrics.json & runtime log
    ├── E11c_dinov2_large_reg4_252_student_v5b/  # config.json, metrics.json & runtime log
    ├── E11d_swinv2_large_256_student_v5b/       # config.json, metrics.json & runtime log
    ├── E12a_super_ensemble_gating_calibration/  # config.json, metrics.json & runtime log
    ├── E12b_convnextv2_large_fcmae_288_student_gen4/ # config.json, metrics.json, history.json & runtime log
    ├── E12c_siglip2_so400m_256_student_gen4/    # config.json, metrics.json, history.json & runtime log
    ├── E12d_convnext_large_clip_384_student_v6/ # config.json, metrics.json, history.json & runtime log
    ├── E13a_bayes_optimal_wf1_and_swap4_lab/    # config.json, metrics.json & runtime log
    ├── E13b_eva02_large_336_student_v6/         # config.json, metrics.json, history.json & runtime log
    ├── E13c_dinov2_large_336_student_v6/        # config.json, metrics.json, history.json & runtime log
    ├── E13d_siglip2_so400m_384_dense_wsd_student/ # config.json, metrics.json, history.json & runtime log
    ├── E14b_convnext_large_dinov3_384_dense_wsd_student/ # config.json, metrics.json, history.json & runtime log
    ├── E14c_vit_large_dinov3_384_dense_wsd_student/      # config.json, metrics.json, history.json & runtime log
    ├── E14d_eva02_large_448_dense_wsd_student/           # config.json, metrics.json, history.json & runtime log
    ├── E14e_pe_core_large_336_dense_wsd_student/         # config.json, metrics.json & runtime log
    ├── E15a_d8_diagonal_tta_and_embedding_graph_lab/     # config.json, metrics.json & runtime log
    └── E15b_full_d8_core6_grand8_meta_lab/               # config.json, metrics.json & runtime log
```

### Experiment Artifact Standard (`05_experiments/<EXP_NAME>/`)
Every new experiment (`E02`, `E03`, ...) MUST save:
- `oof_probs.npy` — shape `(4328, 10)` `float32` softmax probabilities indexed identically to `02_splits/folds.csv`.
- `test_probs.npy` — shape `(14736, 10)` `float32` fold-averaged softmax probabilities indexed identically to `sample_submission.csv`.
- `metrics.json`, `config.json`, `history.json`, `confusion_matrix_<EXP_ID>.png`, `checkpoints/fold{0..4}_best.pt`.
- Append a summary row to `05_experiments/auto_runs_log.csv` and update Google Sheet `experiment_log`.

---

## 4. Dataset Specification & Verified Forensic Discoveries

- **Counts & Integrity**: **4,328** training images (`train_00000.png`–`train_04327.png`) and **14,736** test images (`test_00000.png`–`test_14735.png`, **3.4× larger than train**). All 19,064 images are `256 x 256 x 3` RGB PNGs, `0` unreadable files, `0` missing/extra files, `0` byte-level MD5 duplicates.

### Class Distribution (Raw vs Clean vs Deduplicated)
| Label | Class Name | Morphology | Raw Train | Aliens Removed | Clean Train | Unique Galaxies (`cos>=0.990`) | Extra Dup Copies |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | Spaghetti alla rinfusa | Irregular / tangled | 213 (4.92%) | 30 | 183 (4.58%) | 182 | 1 |
| `1` | Gemelli | Interacting pair | 345 (7.97%) | 32 | 313 (7.83%) | 313 | 0 |
| `2` | Gnocchi | Round, smooth | 744 (17.19%) | 38 | 706 (17.67%) | 639 | 67 |
| `3` | Ravioli | Round-ish / intermediate | 685 (15.83%) | 40 | 645 (16.15%) | 575 | 70 |
| `4` | Penne | Smooth, cigar-shaped | **83 (1.92%)** | **27 (32.5%)** | **56 (1.40%)** | **56** | 0 |
| `5` | Fusilli con la sbarra | Barred spiral | 584 (13.49%) | 35 | 549 (13.74%) | 501 | 48 |
| `6` | Fusilli stretti | Tightly wound spiral | 565 (13.05%) | 24 | 541 (13.54%) | 485 | 56 |
| `7` | Riccioli | Loose, relaxed spiral | 477 (11.02%) | 32 | 445 (11.14%) | 445 | 0 |
| `8` | Linguine | Thin, flat edge-on | 276 (6.38%) | 35 | 240 (6.01%) | 240 | 0 |
| `9` | Lasagna | Edge-on with central bulge | 356 (8.23%) | 39 | 317 (7.93%) | 316 | 1 |
| **Total** | | | **4,328** | **332** | **3,995** | **3,752** | **243** |

*(Note: `train_03848` in Class 8 is also excluded from `Clean Train`, leaving 3,995 clean images = `4,328 - 332 - 1`.)*

### The 5 Critical Forensic Findings (Verified via `01` & `02`)

1. **332 "Alien Poison" Images in Train ONLY (0 in Test, Random Labels)**:
   - Identified via DINOv2 Train-vs-Test kNN (`train_only_score > 0.15`, equivalently `sim_to_test_top5 < 0.65`).
   - Completely disjoint island: max alien `sim_to_test_top5` is **`0.577`**, min real galaxy `sim_to_test_top5` is **`0.814`** (no ambiguous boundary).
   - Distributed uniformly across all 10 classes (`24–40` per class), destroying **32.5% (`27/83`) of rare Class 4 (`Penne`)**.
   - **Mathematically proven random label poison**: DINOv2 5-fold linear probe OOF accuracy on aliens = **`9.34%`**; full `ConvNeXt-Small` (`E01`) OOF accuracy on aliens = **`9.94%`** (exact 10% uniform random chance). **Must be excluded from training and clean validation.**

2. **Blank Dark-Gray Frames (1 in Train, 2 in Test)**:
   - `train_03848` (`label=8`), `test_13385`, `test_13646` are uniform dark-gray images (`RGB ≈ 32`, `std ≈ 3.0`, `hotpixel_mean ≈ 2.17`).

3. **190 True Visual Duplicate Groups (`cos >= 0.990`) + `{2, 3, 5, 6}` High-Noise Shortcut & Prior Shift**:
   - Fine cosine sweep on DINOv2 embeddings showed `cos >= 0.990` cleanly isolates **190 tight duplicate groups (433 images, max group size 6)** — **187 groups (241 extra noisy copies)** strictly in classes `{2, 3, 5, 6}` plus **3 exact `cos=0.999` conflicting-label pairs**:
     - `train_00284 (y=7)` vs `train_01821 (y=9)`
     - `train_00713 (y=2)` vs `train_00854 (y=0)`
     - `train_00944 (y=2)` vs `train_02152 (y=6)`
   - **Spurious Noise Shortcut**: **734 training images (17.0%)** have extreme RGB speckle noise (`hotpixel_mean > 12.0`), and **732 / 734 (99.7%!) belong ONLY to `{2, 3, 5, 6}`** (`2: 181, 3: 230, 5: 154, 6: 167, 7: 2`). Similarly, **164 overexposed `255` images** are **100% in `{2, 3, 5, 6}`**. Conversely, `hotpixel_mean > 15` is **9.6% of train vs only 0.13% of test** (**75× rarer in test**).
   - **Class Prior Shift Verified Live in E01**: Sum of `{2, 3, 5, 6}` is **61.10%** of Clean Train, **52.4%** of normal-noise (`hp <= 12`) Clean Train, and **49.58%** of `E01` predictions on normal test images (`test_normal`). Duplication of noisy `{2, 3, 5, 6}` inflated their training prior.

4. **Test-Time Color Domain Shift (~25.6% = 3,767 Test Images)**:
   - Bright foreground galaxy hue distribution (`train` vs `test`):
     - **Magenta / Blue-Magenta / Magenta-Red** (`240°–360°`): `1.51%` train vs **`13.19%` test** (~9× higher).
     - **Green / Cyan** (`120°–240°`): `20.49%` train vs **`27.35%` test**.
     - **Red / Yellow** (normal): `64.21%` train vs **`46.20%` test**.
   - **Confirmed E01 Failure Mode**: On color-shifted test images, `E01` entropy jumps (`0.304 -> 0.383` cyan / `0.350` magenta / `0.340` green), **Class `0` predictions double (`4.43% -> 8.92%`)**, and **Class `6` collapses (`9.92% -> 5.60%`)**.

5. **Test-Time Smooth / Gaussian-Blurred Regime (`7.35%–10.05%` of Test, Absent in Train)**:
   - `hotpixel_mean < 3.0` (`r_std > 5.0`): **`0` real galaxies in train** (`0.02%` = only blank `train_03848`) vs **`1,081` galaxies in test (`7.35%`)** with median `laplacian_var ≈ 94` (vs train median `1,618`). At `hp <= 3.5`, test has **`1,481` images (`10.05%`)** vs `1` in train.
   - Sporadic dark-box cutouts/occlusions also exist in train (e.g., `train_00001`, `train_02179`).

---

## 5. Frozen Cross-Validation Protocol (`02_splits/folds.csv`)

- **File**: `02_splits/folds.csv` (Drive ID: `1sgHdGrcQ7c7L8NIQC-ucRqzZz3ejEa9j`, generated by `build_frozen_folds.py`).
- **Rule**: **NEVER overwrite or regenerate `02_splits/folds.csv`.** All experiments `E01, E02, ...` must evaluate on these exact folds so OOF predictions can be directly compared and ensembled.
- **Columns**: `id, label, fold, is_clean_val, is_alien, is_blank, dup_group_id, dup_group_size, is_dup_conflict, hotpixel_mean, flag_high_noise_12, train_only_score, sim_to_test_top5`.
- **Construction**:
  - 3,995 clean rows (`is_clean_val == 1`) split via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `dup_group_id` (`cos >= 0.990`). **Cross-fold duplicate groups = `0`**.
  - 333 outlier rows (`is_clean_val == 0`: 332 aliens + 1 blank) split via `StratifiedKFold(5, shuffle=True, random_state=42)` (`~66–67` per fold).
- **Primary Evaluation Metric**: Weighted F1 on **`is_clean_val == 1`** (3,995 rows) reported both globally (concatenated OOF) and as **5-fold `mean ± std`** (for the Overleaf table). Secondary diagnostics also check `Clean unique (1/dup_group)` (`3,752` rows).

---

## 6. Chronological Operation Log & Experiment Summary

### Chronological Operations Completed
1. **2026-11-25 (Setup)**: Inspected Kaggle competition rules, data sizes, leaderboard, Overleaf template, and Logbook; structured `AN2DL - TheRegressors` on Google Drive; uploaded `README.md`, `experiment_log` (Google Sheet), and `01_eda_forensic.ipynb`.
2. **2026-11-25 (`01_eda_forensic.ipynb`)**: Scanned all 4,328 train + 14,736 test PNGs; discovered class imbalance (9:1), alien signature (`train_01040`), `{2,3,5,6}` high-noise/duplicate cluster, and test color/smooth shifts.
3. **2026-11-25 (`02_eda_deep_dive.ipynb`)**: Extracted DINOv2 ViT-B/14 embeddings for all 19,064 images; proved 332 aliens have 9.34% random accuracy (`0` in test); isolated exact `cos >= 0.990` duplicate threshold (190 groups, 3 conflicting pairs); visually verified smooth/blurred & hue-shifted test regimes.
4. **2026-11-25 (`build_frozen_folds.py`)**: Generated and uploaded frozen zero-leakage `02_splits/folds.csv` to Google Drive.
5. **2026-11-25 (`03_E01_splits_and_baseline.ipynb` -> `E01`)**: Trained 5-fold `convnext_small.fb_in22k_ft_in1k` baseline on raw train (`D4` flips+rot90 only, 15 epochs, `lr=2e-4`, AdamW + CosineAnnealing, `bfloat16`); generated `E01_convnext_small_baseline_cv0.8377.csv` and submitted to Kaggle (`Public LB = 0.8289`).
6. **2026-11-25 (GitHub Hybrid Workflow Design)**: Specified the Private GitHub (`AN2DL_TheRegressors_26-27`) + Google Drive hybrid architecture, Colab Secrets `GITHUB_TOKEN` workflow, and `.gitignore` rules inside `README.md` and `PROJECT_CONTEXT.md`.
7. **2026-11-25 (GitHub Repo Initialized & Modular `src/` Created)**: Organized `src/` (`config.py`, `dataset.py`, `augmentations.py`, `metrics.py`, `build_frozen_folds.py`), `notebooks/`, `splits/folds.csv`, `results/`, `.gitignore`, and `requirements.txt`, verified with Python smoke tests, initialized `main`, and pushed to `origin/main`.
8. **2026-11-25 (Detailed GitHub PAT & Colab Secrets Guide)**: Expanded `README.md` Section 1.B and `PROJECT_CONTEXT.md` with step-by-step instructions for creating GitHub PATs (Fine-grained for owner, Classic `repo`-scoped for invited collaborators) and configuring `GITHUB_TOKEN` in Colab Secrets.
9. **2026-11-25 (`04_E02_data_cleaning.ipynb` -> `E02a` & `E02b`)**: Executed by Ludovico Odoardi; tested clean training (dropping 332 aliens, 1 blank, 6 dup-conflicts) with uniform weights (`E02a`: Clean OOF `0.8441`, **Public LB `0.8301`**) vs `1/dup_group_size` sample loss weighting (`E02b`: Clean OOF `0.8395`, Public LB `0.8274`, negative ablation).
10. **2026-11-25 (`E03` Domain-Shift Augmentations + EMA + 8-View $D_4$ TTA Prepared)**: Upgraded `src/augmentations.py` with `RandomReflectAffine` (`cv2.BORDER_REFLECT_101`, zero black corners), `domain_shift_v2` (full-wheel `hue=0.50` `p=0.40`, `RandomChannelGain`, `GaussianBlur`, uniform `RandomRGBNoise`, `RandomErasing`), and `DeterministicShiftedTransform`. Built, locally smoke-tested, and uploaded `notebooks/05_E03_domain_augmentations.ipynb` (Colab ID `18Cw1ZmFJftNTxQG8tY4VSN2HJFahZeoP`) with `ModelEMA(0.990)`, `label_smoothing=0.05`, `25` epochs, dual Clean+Shifted Val selection, `8-view D4 TTA`, and live test color-shift diagnostics.
11. **2026-11-25 (`05_E03_domain_augmentations.ipynb` -> `E03` Completed, NEW BEST!)**: Executed on NVIDIA L4 GPU (`bfloat16`, ~14.4 min/fold) using native `/content/repo/src/` GitHub sync; achieved **Clean OOF `0.8549`** (`0.8503` no-TTA, `+0.0047` TTA-8 gain), **Clean Unique OOF `0.8529`**, **Shifted OOF `0.8491`** (vs `E02a` `0.8105`, **`+0.0386`** robustness jump!), and **Public LB `0.8619`** (**`+0.0318` vs `E02a`**). Improved 9/10 classes and suppressed test color-shift `Class 0` surge (`4.65% -> 2.92%`).
12. **2026-11-25 (Mandatory Appendix B Ledger & AN2DL Course Alignment Audit)**: Created living tracker [`APPENDIX_B_AI_USAGE.md`](APPENDIX_B_AI_USAGE.md) (synced on Drive root `1rhveKiB-DCVJP9DmELPfQR3d__cEUoLx` & GitHub) logging every AI assistant, pretrained backbone, and library version. Audited codebase against Prof. Boracchi & Lomurno's course labs (`L2`–`L8`, `Logbook`) and lecture decks (`00`–`09`), adding **Grad-CAM / Augmented Grad-CAM** diagnostics, **MixUp** & **2-stage TL→FT** ablations, runtime package-version logging, and course CNN family diversity (`EfficientNet` / `SE` / `ResNeXt`) to `E04+` roadmap.
13. **2026-11-25 (Runtime Version Logger, Training Curve Plotter, Oral Study Guide & 6-Item Living Checklist)**: Implemented `log_runtime_versions()` in [`src/config.py`](src/config.py) and `plot_training_curves()` in [`src/metrics.py`](src/metrics.py) (supporting `E01`–`E03+` history formats), verified via local Python smoke tests. Created living Italian oral-defense guide [`ORAL_STUDY_GUIDE.md`](ORAL_STUDY_GUIDE.md) (Drive ID `1lmSQRkvTXweBf8UPFlfunyYAqlDa2zmB`, excluded from final `.zip`), and codified the 6-item Mandatory Living Files Sync Checklist across `PROJECT_CONTEXT.md` & `README.md`.
14. **2026-11-25 (Exact Colab Runtime Versions Logged & Living Docs Converted to Native Google Docs)**: Captured exact Colab versions via `log_runtime_versions()` (`Python 3.13.18`, `PyTorch 2.14.1`, `torchvision 0.29.1`, `timm 1.0.31`, `cv2 5.0.0`, `sklearn 1.6.1`, `numpy 2.4.6`, `pandas 2.2.3`, `PIL 11.3.0`, `scipy 1.16.3`, `matplotlib 3.10.0`, `seaborn 0.13.2` — archived at `05_experiments/colab_runtime_versions.json`), generated retroactive `learning_curves.png` for `E01`/`E02a`/`E03`, recorded versions in `APPENDIX_B_AI_USAGE.md`, and converted `PROJECT_CONTEXT`, `APPENDIX_B_AI_USAGE`, and `ORAL_STUDY_GUIDE` into native **Google Docs** on Drive (`pandoc -> docx -> gdrive`) while keeping `.md` sources on GitHub and leaving `README.md` as `.md`.
15. **2026-11-26 (`E04` Explainability, Nested-CV Calibration & Error Audit Prepared)**: Preliminary local probe on `E03` OOF/Shifted OOF showed `E03` is already well-calibrated (`T=0.976`) while unregularized multipliers hurt `Shifted OOF` (`0.8491 -> ~0.845–0.847`) and errors concentrate on `6<->5` (106), `0<->7` (78), and `6<->7` (71) with 173 high-conf disagreements (`4.33%`). Created [`src/explainability.py`](src/explainability.py) (`GradCAM`, 8-view $D_4$ `augmented_grad_cam_d4`, `fit_nested_cv_calibration`) and uploaded [`06_E04_explainability_and_error_audit.ipynb`](https://colab.research.google.com/drive/17WLliE0Fqa7klGhkoMowyXT4WzuJR0_-) (`~3–5 min` on L4 GPU, zero retraining) + registered `E04` (`ready`) in `experiment_log`.
16. **2026-11-26 (`06_E04_explainability_and_error_audit.ipynb` -> `E04` Completed)**: Executed on `NVIDIA L4` (`CUDA 13.0`, `PyTorch 2.14.1+cu130`, `timm 1.0.31`, `cv2 4.14.0`); archived exact GPU versions (`gpu_runtime_versions.json`), confirmed Nested-CV Temp Scaling (`T=0.9762`) and rejection of single-model multipliers (`Shifted OOF` drops `-0.0011` to `-0.0029`), proved Clever-Hans removal via 8-view $D_4$ Augmented Grad-CAM on color-shifted test galaxies (`E02a` vs `E03`), analyzed out-of-fold 768-D latent space (`5-NN = 0.8356` vs linear head `0.8549`), and exported 5 Overleaf figures to `07_report_and_final_zip/figures_E04/`.
17. **2026-11-26 (`E05` `EVA-02-Base @ 336×336` + `LLRD` + `MixUp` + Live `E03+E05` Ensemble Prepared)**: Added CLIP/model-specific normalization + `mixup_batch()` to [`src/augmentations.py`](src/augmentations.py); built, smoke-tested, and uploaded [`07_E05_eva02_base_336.ipynb`](https://colab.research.google.com/drive/1XLPqMsTZKoJWDMbKRJWMR6Scxhd_YDER) training 5-fold `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k @336` (`batch_size=32`, `grad_accum=2`, `LLRD=0.75`, `MixUp(0.20, p=0.35)`, `domain_shift_v2`, `EMA(0.990)`, `8-view D4 TTA`) plus Nested-CV `E03+E05` cross-architecture blend; registered `E05` (`ready`) in `experiment_log`.
18. **2026-11-26 (`07_E05_eva02_base_336.ipynb` -> `E05` & `E05_ens` Completed — NEW BEST `0.8635` Public LB!)**: Executed on Colab Pro NVIDIA L4 (`~3h` total); standalone `EVA-02-Base @336` achieved `0.8432` Clean OOF (`0.8350` Shifted OOF, `+0.0043` TTA gain) and **`0.8533` Public LB**, while Nested-CV geometric log-prob ensemble **`E05_ens` (`0.69*E03 + 0.31*E05`)** improved **all 10/10 classes and all 5/5 folds** to **`0.8616 ± 0.0099` Clean OOF (`+0.0067`), `0.8599` Unique OOF, `0.8539` Shifted OOF, and `0.8635` Public LB (+0.0016 vs `E03`)**. Deep post-run audit diagnosed ViT over-regularization (`train_loss=0.73`), high-noise vs normal-noise asymmetry (`0.8464` normal vs `0.8296` high-noise), and two new test-vs-train shifts (`2.3×` smoother `laplacian_var`, `8×` `RBG/BRG` channel swaps) motivating `E06` (`ConvNeXtV2-Base @288 + domain_shift_v3`).
19. **2026-11-26 (Duplicate Conflict Audit + `E06` `ConvNeXtV2-Base @288` + `domain_shift_v3` + L4 Fast Engine Prepared)**: Audited naive `8×8` `dHash` (`36` cross-label collisions, `34/36` merely distinct `cos<=0.980` `2↔3` galaxies) vs DINOv2 cosine (`cos >= 0.990`: `295/298` same-label pairs + **exact `3` true conflicting pairs / 6 rows** already marked `is_dup_conflict=1` and excluded since `E02a`). Upgraded [`src/augmentations.py`](src/augmentations.py) (`RandomChannelPermutation` + `domain_shift_v3`) and [`src/dataset.py`](src/dataset.py) (`preload_images_to_ram`), built, locally smoke-tested, and uploaded [`08_E06_convnextv2_base_288.ipynb`](https://colab.research.google.com/drive/11rQ-PKwyLYxawxYYrqHS101K6QXoIrqu) (`ConvNeXtV2-Base @288`, FCMAE+GRN, stage-wise LR, `/tmp/` staging + `850 MB` RAM cache + `bs=128` eval, live Nested-CV temp-cal `E03+E05+E06` blend) + registered `E06` (`ready`) in `experiment_log`.
20. **2026-11-26 (`08_E06_convnextv2_base_288.ipynb` -> `E06` & `E06_ens3` Completed — NEW BEST `0.8672` Public LB, `#2 / 68` Teams!)**: After caching Fold 0 (`0.8505` Clean), upgraded `E06` to **L4 Fast Engine v2** (`channels_last` + `torch.compile`, Early Stopping, GPU bicubic resize, `4-view` test TTA), completing Folds 1–4 + Cells 5–6 in **`69.8m` (`17.4m/fold`, `3.3×` faster!)**. Standalone `E06` reached `0.8536` Clean OOF (`0.8533` normal-noise vs `E03` `0.8512`) and **`0.8672` Public LB (`#2 / 68` teams, only `-0.0051` behind `#1`)**, while Nested-CV calibrated `E06_ens3` reached **`0.8628` Nested OOF / `0.8659` Public LB**. Proposed `CAFormer-S36 @384` + `domain_shift_v3` for `E07`.
21. **2026-11-26 (`E07` `CAFormer-S36 @384` Prepared, Course Slide/Lab Alignment & Master `E07 -> E13` Roadmap)**: Verified Logbook (`26/11`, unchanged) and audited AN2DL lecture slides (`00`–`09`) + labs (`L1`–`L8`) regarding "image vector decomposition": confirmed we already exploit `FEN(I)` latent embeddings (`DINOv2` outlier/dup clustering + `E04` t-SNE/`5-NN=0.8356`) and Depthwise Separable convolutions (`ConvNeXt`/`ConvNeXtV2` + `CAFormer` Stages 1–2), while raw pixel PCA whitening is explicitly discouraged in `09` slide 6. Built, locally AST+unit verified (`7.68s`), and uploaded [`09_E07_caformer_s36_384.ipynb`](https://colab.research.google.com/drive/19zy0NMQzCIoEBMd-97-COPi9G4GgF46w) (`caformer_s36.sail_in22k_ft_in1k_384`, Stages 1–2 Depthwise SepConv + Stages 3–4 Self-Attention, `domain_shift_v3`, L4 Fast Engine v2, and `Normal-noise Clean + Shifted` Nested-CV blending for `E06+E07` & `E03+E05+E06+E07`). Updated the master roadmap to extend cleanly through `E13` + Dec 8 delivery.
22. **2026-11-27 (`09_E07_caformer_s36_384.ipynb` -> `E07`, `E07_ens2`, `E07_ens4` Completed — NEW BEST `0.8690` Public LB, `#2 / 79` + `E07_tta` Catch + `ADVICE 27/11`)**: Executed all 5 folds cleanly on L4 (`~21–24m/fold`); standalone `E07` (`notta`) reached `0.8557` Clean OOF / `0.8574` Public LB (`Class 5 +0.0277`, `Class 6 +0.0159`), pure-`v3` `E06+E07` jumped to **`0.8683` LB**, and 4-model `E07_ens4` reached **`0.8630` Nested OOF / `0.8690` Public LB (`#2 / 79`, `-0.0041` behind `#1`)**. Checked `ADVICE 27/11 - Validation Split` in Logbook and audited `E07_notta` vs `E07_tta`, discovering `E07_tta` beats `E07_notta` on Normal-noise (`0.8535` vs `0.8507`, new #1 single!) and NLL (`0.4309` vs `0.4605`) and exporting 2 bonus NLL-calibrated `E07_tta` CSVs (`0.8628` pure-`v3` & **`0.8647` Clean / `0.8605` Shifted / `0.3962` NLL** 4-model). Proposed `E08` (`SwinV2-Base @384`) pending user go-ahead.
23. **2026-11-27 (`E07b` Public LB Logged & Sharpness-Mirror Forensic Breakthrough)**: Submitted the 2 NLL-calibrated `E07_tta` blends (`E07b_ens2`: `0.8628` OOF -> **`0.8678` LB**; `E07b_ens4`: `0.8647` OOF -> **`0.8674` LB**). Deep forensic correlation audit across all 10 submitted runs revealed why `E07b_ens4` trailed `E07_ens4` (`0.8690`) and why `E06` (`0.8672`) beat `E07` (`0.8574`): **`25.0%` of real test (`3,688` imgs) has `laplacian_var < 398` vs only `0.5%` (`17` imgs) of normal-noise clean train (`48.01×` shift!)**, and `50%` has `lap < 712`. On `lap [398, 712)`, `E06` (`0.8483`) beats `E07` (`0.8209`/`0.8250`) by `+0.023–0.027`, while `Norm-TestPrior` (`NormTPr`) ranks all 4 single models identically to Public LB (`Pearson r = +0.8330`). Meanwhile, old `v2`-biased `DeterministicShiftedTransform` (`0%` ChannelPerm, `10%` blur, `15%` noise) halved `E06`'s NLL weight (`40% -> 20%`) and boosted `E03` (`26% -> 36%`) + `E07_tta` (`9% -> 24%`). Upgraded `E08` design to **`domain_shift_v4` + `ShiftedVal_v2` + `88M` orthogonal backbone** pending user approval.
24. **2026-11-27 (`E08` Reset Cleanly to Single `SwinV2-Base @256` Option A — Native Colab MIME & Eager NCHW Stability)**: Diagnosed from initial Colab tests why `torch.compile` + `channels_last` + emulated `bfloat16` on Tesla T4 hung SwinV2 (`Inductor` window-roll/CPB issues) and why Drive showed `text/plain` without explicit `--mime-type`. Fixed `src/config.py` (`CC >= 8.0` native BF16 guard), added T4/L4 VRAM+worker auto-tuner, and rebuilt a clean single notebook [`10_E08_swinv2_base_256.ipynb`](https://colab.research.google.com/drive/1ph0XJxMEv8RfS7ALq3hlxnjYJT_ysg3k) (`Option A`, eager contiguous NCHW, `domain_shift_v4`, `ShiftedVal_v2`, `NormNoise + ShiftedVal_v2` checkpointing, always-TTA, Test-Aligned Nested-CV NLL ensembling), uploaded with `application/vnd.google.colaboratory` MIME and registered `ready` in `experiment_log`. `E09` remains cleanly `planned` post-`E08`.
25. **2026-11-27 (`10_E08_swinv2_base_256.ipynb` -> `E08`, `E08_ens3`, `E08_ens5` Completed — NEW ALL-TIME BEST `0.8709` Public LB, `-0.0022` from `#1`!)**: Executed all 5 folds cleanly on `NVIDIA L4` (`PyTorch 2.14.1+cu130`, `timm 1.0.31`, native `bfloat16`, eager NCHW, zero stalls). Standalone `E08` (`SwinV2-Base @256 + domain_shift_v4`) reached **`0.8556` Clean OOF (`0.8482` no-TTA, `+0.0074` D4 TTA-8) / `0.8521` Shifted_v2 OOF / `0.8600` NormTPr / `0.8622` Public LB**, claimed **`#1` single on `lap [398,712)` (`0.8498`)**, boosted **`Class 0 = 0.5067 (+0.0290)`** and **`Class 6 = 0.8004 (+0.0207)`**, and fixed **`152` `E06` errors** and **`131` `E07_tta` errors**. Crucially, pure modern `v3/v4` Nested-CV Test-Aligned NLL blend **`E08_ens3` (`0.41*E06 + 0.25*E07_tta + 0.34*E08`) hit `0.8709` Public LB (`9,495/14,736` unanimous test predictions `>= 0.90`, `64.43%`)**, outperforming 5-model `E08_ens5` (`0.8699` LB, `0.8661` Clean OOF) which pulled `50%` weight back into legacy `domain_shift_v2` `E03+E05`. Upgraded `ORAL_STUDY_GUIDE.md` with complete Expected/Why/Obtained cards (`EDA`–`E13`) and prepared `E09` (`Clean EVA-02-Base @336 v4 without MixUp`) proposal.
26. **2026-11-27 (`E09` Clean `EVA-02-Base @336 v4` Prepared & Verified — `ready`)**: Built [`11_E09_eva02_base_336_v4.ipynb`](https://colab.research.google.com/drive/16JZuOQq6VrXVU0-NNPui0EucjLsaOM_P) upgrading `EVA-02-Base @336` (`eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` with `img_size=336` on every init) onto `domain_shift_v4` (`RandomDownscaleBlur p=0.30` + `ChannelPerm p=0.15`), ZERO `MixUp`, `25` epochs, `LLRD=0.80` (`lr=1e-4`, `head=2.5x`, `eval_bs=64`), eager NCHW (`torch.compile=False`, `channels_last=False`), speckle-immune `NormNoise` checkpointing on both Clean & `ShiftedVal_v2`, 5-bin sharpness breakdown (`E09` vs `E05..E08`), `8-view D4 TTA`, and Pure Modern 4-Family Quartet (`E06 + E07_tta + E08 + E09`, `grid4 step=0.05`) + 5-model check (`+E03`, without legacy `E05`). Verified locally (`Pyflakes=0`, 14-tier `build_llrd_param_groups`, `domain_shift_v4` / `ShiftedVal_v2 @336`, `D4-TTA8`, `grid4=1771`), uploaded as native Colab (`application/vnd.google.colaboratory`), and registered `ready` in `experiment_log!A19:M19`.
27. **2026-11-28 (`11_E09_eva02_base_336_v4.ipynb` -> `E09`, `E09_ens4`, `E09_ens5` Completed — `0.8713` Public LB `#6 / 111`)**: Executed all 5 folds on NVIDIA L4. Standalone `E09` (`EVA-02-Base @336 v4`, No-MixUp) rose `+0.0086` LB over `E05` (`0.8527` Clean OOF / `0.8555` NormNoise / `0.8617` NormTPr / `0.8619` Public LB), claimed **`#1` single on `lap [0,398)` at `0.8824` (`+0.0589`)** & `Class 9 = 0.9545`, and fixed `142` `E06` / `138` `E08` errors. Pure Modern 4-Family Quartet **`E09_ens4` (`0.32*E06 + 0.15*E07_tta + 0.26*E08 + 0.27*E09`) set our new team best `0.8713` LB (`#6 / 111`, `-0.0038` behind `#1` `0.8751`)** with `Oracle = 91.36%` and `9,553` unanimous `>= 0.90` test imgs, beating `E09_ens5` (`0.8709` LB) where `E03` absorbed `32%` weight.
28. **2026-11-28 (Pre-`E10` Deep Forensic Audit + `E09b` Zero-Retraining Lab Prepared — `ready`)**: Checked Logbook (`ADVICE 28/11` *Confident Mistakes*, `ADVICE 29/11` *Image Size*, & `WALL OF FAME` *"only full teams are eligible"*) and live Nov 28 Kaggle leaderboard (`#6 / 111`, 3 avatars — **`Luca Lorusso` must join & submit!**). Ran local quantitative forensics uncovering: (1) `146` unanimous Confident Mistakes (`Class 0 = 21.86%`, `75` samples where even DINOv2 linear probe disagrees with `train.csv`); (2) `11.8%` `bg_r<28` & `9.4%` `lap<200` (`0%` in train!) plus `40.6%` `GRB/GBR/BGR` (`0.849` mean conf); (3) **2-Regime Sharpness-Gated Routing (`lap<712` vs `>=712`)** lifting Nested-CV `0.8652 -> 0.8661`; (4) **De-Biased Bayes Prior Shift (`alpha=0.50`)** lifting `NormNoise` `+0.0013` & `EM-TestPrior` `+0.0054`. Built, AST/Pyflakes/unit verified (`Pyflakes=0`), uploaded as native Colab [`11b_E09b_forensic_deep_audit_and_lab.ipynb`](https://colab.research.google.com/drive/1ftC7pVZ8jNXIM0LfxBrd43GolNFEw8OZ), and registered `E09b` (`ready`) in `experiment_log!A22:M22`.
29. **2026-11-28 (`11b_E09b` Completed -> NEW ALL-TIME BEST `0.8720` Public LB, `#5 / 116` + Full 4-Member Team Confirmed + `12_E10` Multi-Scale Teacher Prepared)**: Executed `11b_E09b` on Colab GPU (`Tesla T4`): `E09b_g2` (`2-Regime lap<712 Gating`, `0.8671` Clean / `0.8663` Norm / `0.4060` NLL) tied `0.8713` LB, while **`E09b_g2p` (`Gated2 + De-Biased Prior Shift alpha=0.25`, `0.8675` Clean / lowest `0.4057` NormNLL, `160` test flips) jumped `+0.0007` to NEW BEST `0.8720` Public LB (`#5 / 116`, `-0.0002` from `#4`, `-0.0035` from `#1`, all `4` team avatars live on Kaggle!)**. Visual & FFT inspection cracked both Logbook clues: (1) `ADVICE 28/11` showed top `Class 0` errors (`21.31%`) are clean smooth/edge-on galaxies + extreme RGB speckle `T:5/6` (`80–91` unanimous noise suspects) and confirmed `0` test aliens (`5` `cos<0.70` are 2 blanks, 1 red-band readout artifact `test_12044`, 1 spike edge-on); (2) `ADVICE 29/11` 2D Radial FFT proved `Test Blurry [200,398)` = `~179.4px` & `Test Ultra-Blurry (lap<200)` = `~92.7px` effective resolution, while **zero-retraining Multi-Scale inference (`full_256 + crop_224/200/down192`) boosted `E06 +0.0029`, `E08 +0.0044`, `E09 +0.0052`, Triad `+0.0025` Clean W-F1 & `-0.015..-0.026` NormNLL**! Built, E2E-tested (`Pyflakes=0`), uploaded as native Colab [`12_E10_multiscale_tta_and_teacher_pool.ipynb`](https://colab.research.google.com/drive/1kECLFH5DhhJIswpnwpjz-71kxkFGwbj1), and registered `E10` (`ready`) in `experiment_log`.
30. **2026-11-29 (`12_E10` Completed on NVIDIA L4 -> NEW ALL-TIME BEST `0.8721` Public LB + Deep Ceiling & `E11` Design Audit)**: Executed `12_E10` cleanly on `NVIDIA L4`. Multi-Scale `D4` TTA lifted every single model (`E06 0.8545`, `E07 0.8564`, `E08 0.8571 / NormNLL 0.4348 (-0.0160)`, **`E09 0.8559 / Norm 0.8583 (-0.0105 NLL)`**) and dropped Quartet `NormNLL` to **`0.4026` (`-0.0035`)**: pure unshifted **`E10_g2` reached new team best `0.8721` LB (`+0.0008` over unshifted `E09b_g2` `0.8713`)**, whereas `prior025` (`0.8713`) and `prior050` (`0.8711`) slightly worsened `NormNLL` (`0.4028`/`0.4045`) and dropped LB — proving `NormNLL` tracks prior-shift safety with 100% accuracy! Post-run forensics uncovered (a) **`Static_MS` (`0.8674` Clean / `0.8682` EM-TestPr) beat `Gated2_MS` (`0.8634`) on 8/10 classes** due to 2nd-stage fold variance on small smooth splits; (b) **the true ceiling is `-4.70%` on `GRB/GBR/BGR` (`0.8346` vs `0.8816` Non-GRB)** across our 4 `Base` supervised models; (c) **hard `tier_90` pseudo-labels starve `Class 0` (`12.6%`) and `Class 7` (`34.6%`)**, proving `E11` MUST use **full `14,731` calibrated Soft Pseudo-Labels (KL/Soft-CE)** + **`domain_shift_v5`** + **`Large` (`~200M`) native-resolution Students** + `ADVICE 30/11` 2-Stage Head-Warmup + LLRD.
31. **2026-11-30 (`13_E11a_convnext_large_clip_256_student_v5.ipynb` -> `E11a`, `E11a_s5`, `E11a_g25` Completed on NVIDIA L4 — MASSIVE BREAKTHROUGH `0.8757` NEW ALL-TIME BEST LB, `#5 / 142`!)**: Rewrote `E11a` cleanly from scratch on **`convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320`** (`200.1M`, native `@256`) with bulletproof `os.path.ismount` Drive check, Stage `grad_checkpointing=True` (**`5.09 GB / 22 GB` PeakVRAM**, `~39.7 min/fold`, `3h21m` total, zero errors!), `domain_shift_v5`, 2-stage Head-Warmup + 13-depth `LLRD=0.88`, cyclic `1:1` soft PLs over all `14,731` valid test images, and 12-view MS-TTA. **Standalone `E11a` shattered our entire previous 4-model ensemble (`0.8721`) by `+0.0031`, hitting `0.8752` Public LB (`+0.0133` vs `E09` `0.8619`, `NormNLL 0.3761` vs `0.4348`, Ultra-Blurry `[0,398)=0.8743`, `Full-8v Clean=0.8639` / `GRB=0.8417`)**! Live 5-model ensembles hit **`0.8755` (`Static5`: `0.8698` Clean / `0.8705` Norm / `0.8689` VSmooth / `0.8460` GRB / `0.3718` NormNLL)** and **`0.8757` (`Gated2-5` NEW BEST LB `#5 / 142`, `-0.0002` from `#4`, `-0.0040` from `#1`!)**, with `E11a` absorbing **`75%`** weight (`Oracle=91.94%`, `Unan>=0.90=71.15%`) and 9/10 classes surging (`C0 +0.0346`, `C7 +0.0164`). Forensics + Nov 30 Logbook (`ADVICE 30/11` full + `ADVICE 01/12` Regularisation teaser) + Kaggle Discussion `762918` (center-galaxy confirmation) defined `E11b`.
32. **2026-11-30 (`14_E11b_eva02_large_noisy_student.ipynb` -> `E11b`, `E11b_s6`, `E11b_g26` Completed — NEW ALL-TIME BEST `0.8769` Public LB, `#4 / 149`, `-0.0001` from Podium!)**: Executed via multi-account L4 parallelism (Folds 0–2 Gabriele; Folds 3–4 Ludovico using **`L4 Fast Engine v3`** in `L4_GPU_OPTIMIZATION_GUIDE.md` cutting epoch time **`391s -> 198s/ep`** with 100% mathematical parity, lowest cross-fold std **`0.0037`**!). Standalone `E11b` (`EVA-02-Large MIM-38M @280`, `304M`, Gen-2 Teacher `0.3717 NLL`, `domain_shift_v5b`, 14 eps, 26-tier `LLRD=0.90`) reached **`0.8746` Opt-MS12 Clean OOF (`0.8782` Norm / `0.3707` NormNLL / `0.8936` Non-GRB / `Class 0 = 0.5619` / `Class 7 = 0.8057` / `0.8748` Public LB)** and fixed **`133` `E11a` errors**. Live 6-model continuous-NLL **`E11b_blend6_static` (`44.2% E11a_opt + 48.9% E11b_opt + 5.8% E08 + 1.1% E06`) jumped `+0.0012` LB to `0.8769` (`#4 / 149`, `-0.0001` behind `#3 0.8770`, `-0.0040` behind `#1 0.8809`)**, slashing `NormNLL` to **`0.3586`** (`Large-Duo 0.3575`), lifting `GRB` to **`0.8554` (`+0.0094`)**, `Oracle = 92.69%`, and proving `E08` (`SwinV2`) is the ONLY legacy family that kept weight (`5.8%`) -> motivates parallel overnight **`E11c` (`DINOv2-Large reg4 @252`) + `E11d` (`SwinV2-Large @256`)** with **L4 Fast Engine v4**!
33. **2026-12-01 (`E11c` & `E11d` Overnight Runs Completed — PODIUM `#3 / 154` `0.8785` Public LB! + Full Delivery Cleanup, Notebook Renaming & Visual `README` / Italian `ORAL_STUDY_GUIDE` Overhaul)**:
    - **`E11c` (`DINOv2-Large reg4 @252`, `15_E11c_dinov2_large_noisy_student.ipynb`)** finished cleanly via Ludovico Odoardi (`0.8663` Opt-MS12 Clean OOF / `0.8695` Norm / `0.3810` NormNLL / `0.9020` on `[0,398)` / `0.8496` `C4` / `0.8720` Public LB) and pushed **`E11c_blend7_static`** (`0.8758` Clean / `0.8783` Norm / `0.8752` VSmooth / **`0.3557` NormNLL**, `Oracle = 93.04%`, `24.77%` `E11c` weight) to **`0.8785` Public LB (`#3 / 154` PODIUM!, `-0.0012` behind `#2 0.8797`, `-0.0026` behind `#1 0.8811`)**!
    - **`E11d` (`SwinV2-Large @256`, `16_E11d_swinv2_large_noisy_student.ipynb`)** finished cleanly (`0.8621` Opt-MS12 Clean OOF / `0.8630` Norm / `0.3887` NormNLL / `#1` on `[2255,inf)` = `0.8770`, fixing `66` `E11b_s6` errors) and scored **`0.8689` Public LB** solo (`+0.0067` over `E08 0.8622`) while **`E11d_s7`** jumped to **`0.8775` Public LB (`+0.0006` over `E11b_s6 0.8769`)** via Daria Mangia's submissions!
    - Re-verified Dec 1 Logbook (`ADVICE 01/12`) & Kaggle discussions/leaderboard (`4/4` avatars live); removed scratch scripts, moved internal docs into `docs/`, archived obsolete Gabriele-owned Drive items into `_archive_internal/`, cleaned all comments & gave all canonical notebooks human-readable filenames across GitHub & Drive (preserving 100% executed outputs on Drive + Colab MIME type), redesigned `README.md` with 4 new diagrams/tables, and rewrote `docs/ORAL_STUDY_GUIDE.md` in simple, intuitive Italian!
34. **2026-12-01 (`E12a` Completed on Colab -> NEW ALL-TIME BEST `0.8789` Public LB, `#3 / 154`, ALL 3 CSVs Beat `0.8785`!)**: Executed [`17_E12a_super_ensemble_gating_and_calibration.ipynb`](https://colab.research.google.com/drive/19OdD5uJ9dvQFY8FCwXE2AQyVzTFjfhKH) cleanly (`~1–2 min` CPU/GPU, zero retraining) and submitted all 3 CSVs: **`E12a_4large_grb_perclass_cv0.8757.csv` hit `0.8789` Public LB (`+0.0004`, `NormNLL=0.3535`, `Norm=0.8784`)**, **`E12a_4large_static_cv0.8744.csv` hit `0.8787` (`NormNLL=0.3552`, Anti-Shakeup Anchor)**, and **`E12a_8model_grb_perclass_cv0.8762.csv` hit `0.8786` (`Oracle=93.2%`, `NormNLL=0.3546`)**. Proves 100% rank-order correlation between `NormNLL` and Public LB (`0.3552 > 0.3546 > 0.3535` vs `0.8787`, `0.8786`, `0.8789`) and shows Pure 4-Large outperforms dragging legacy Base models (`E06..E09`).
35. **2026-12-01 (`18_E12b_convnextv2_large_fcmae_noisy_student.ipynb` -> `E12b`, `E12b_5l_gp`, `E12b_5l_st` Completed on `NVIDIA A100-SXM4-40GB` — `0.8730` `#3` Strongest Single Model!)**: Executed cleanly on `NVIDIA A100-SXM4-40GB` (`bs=32×2`, `eval_chunk=128`, `vram_budget_gb=32.0`, `num_workers=10`): standalone `ConvNeXtV2-Large FCMAE @288` reached **`0.8648` Opt-MS12 Clean (`Full-8v=0.8645`, `Norm=0.8641`, `Shifted_v2=0.8596`, `NormNLL=0.3855`)** and scored **`0.8730` Public LB (`#3` strongest single model ever, `+0.0010` over `DINOv2-L`, `#1` on ultra-sharp `>=2255` at `0.8798`, fixes `61` `E12a` errors)**. Live `5-Large` blends scored **`0.8785` (`E12b_5large_grb_perclass`, `NormNLL=0.3541`)** and **`0.8784` (`E12b_5large_static`, `NormNLL=0.3552`)**, providing the **8th & 9th consecutive proof of strict `NormNLL -> LB` rank monotonicity** (`0.3535` beats `0.3541` beats `0.3552`) and demonstrating that web-scale multimodal/SSL pretraining (`LAION-2B`, `MIM-38M`, `LVD-142M`) outperforms ImageNet-only `FCMAE` (`14.5%` GRB weight, `0.0%` Non-GRB due to CNN correlation with `E11a`).
36. **2026-12-02 (`19_E12c_siglip2_so400m_noisy_student.ipynb` -> `E12c`, `E12c_6l_gp`, `E12c_5l_st` Completed on `NVIDIA L4` — `0.8734` `#3` Single / `0.8785` Blends)**: Executed cleanly on `NVIDIA L4` via `Auto-GPU Engine v5` (`bs=32×2`, `ckpt=0`, `compile=True`, `bf16_eval=True`, `eval_chunk=64`): standalone `SigLIP 2 SO400M @256` (`WebLI-10B`) hit **`0.8644 ± 0.0072` Clean (`Full-8v=0.8605`, `Norm=0.8701`, `ShV2=0.8579`, `NormNLL=0.3831`, `Class 0=0.5473`)** and **`0.8734` Public LB (`#3` single model ever!)**, fixing `58` `E12a` mistakes, while `E12c_6large_all_grb_perclass` (`0.8760 Clean`, `0.3531 NormNLL`, `ShV2 0.8705`) and `E12c_5large_core_static` (`0.8737 Clean`, `0.3549 NormNLL`) both scored **`0.8785` Public LB** (`E12c` received only `0.79%–1.01%` static weight and `0%` GRB weight).
37. **2026-12-02 (5-Point Forensic Autopsy + Split `v6/pl_v6` + `E12d` `ConvNeXt-L CLIP @384` Prepared — `ready`)**: Verified Dec 2 Kaggle Leaderboard (`#4/160`: `#1 BendingForks 0.8832`, `#2 Hallucinating Neural Network 0.8821`, `#3 Epoch-i ma buoni 0.8797`, `#4 TheRegressors 0.8789`) & Course Logbook (unchanged since `ADVICE 01/12`). Full 6-Large OOF autopsy proved why `E12b`/`E12c` stalled at `0.8785`: (1) **Test-PL double corruption** (`RandomDownscaleBlur 0.35x` & `RandomSkyPedestalGamma` applied to *already* blurry/dark test PLs); (2) **Teacher-cloning collapse** (`T=1.05` soft targets from `E12a` + `0.61` weight on `<0.50` teacher predictions that are only `43.1%` accurate); (3) **Under-convergence & coarse `16×16` patch grid** (`E12c` stopped at `loss=0.487` vs `E11b @280 = 0.8746`); (4) **`2`-view `c200` TTA noise** despite `31–45%` fusion weight; (5) **No EMA Model Soup + `RGB 0.8974` vs `GRB 0.831–0.846` dominated by `{0,5,6,7}` (`42.8%` of all `E12a` errors)**. Added split `domain_shift_v6` / `domain_shift_pl_v6` to `src/augmentations.py`, built/verified (`pyflakes=0` + full unit & Cell-5 tests), and uploaded [`20_E12d_convnext_large_clip_384_noisy_student.ipynb`](https://colab.research.google.com/drive/1Mn9P2lxqDY1Pi9ZVCqXIG21Nw6aHkWBT) (`convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384` native `@384`, Pure `E12a` `T=1.00` Teacher `0.3534 NLL`, conf-gated weights `pl_ratio=1.6`, `16` eps + Top-3 NLL EMA Soup, `16v` Balanced MS-D4 TTA, and 5-pool Non-Regression Tournament vs `E12a 0.8789`).
38. **2026-12-02 (`20_E12d` Completed on `NVIDIA L4` -> `0.8772` NEW #1 SINGLE / `0.8793` NEW ALL-TIME RECORD `Swap_4L_static`, `#4 / 160` Midday!)**: Executed [`20_E12d_convnext_large_clip_384_noisy_student.ipynb`](https://colab.research.google.com/drive/1Mn9P2lxqDY1Pi9ZVCqXIG21Nw6aHkWBT) cleanly on `NVIDIA L4` (`bs=16×4`, `ckpt=0`, `compile=True`, `bf16_eval=True`, `eval_chunk=32`). Standalone `ConvNeXt-Large CLIP @384 v6` achieved **`0.8716 ± 0.0060` Clean (`Full-8v=0.8730`, `Norm=0.8764`, `ShV2=0.8706`, `NormNLL=0.3573`, `GRB=0.8541`, `Sharp>=2255=0.8944`, fixes `61` `E12a` / `91` `E11a` / `97` `E11b` errors)** and **`0.8772` Public LB (`+0.0020` over our previous `#1` single `E11a`)**; Top-3 NLL EMA Soup won on **`4/5` folds**, and **`E12d_Swap_4L_static`** (`56.7% E12d + 25.5% E11b + 14.4% E11c + 3.4% E11d`, `NormNLL=0.3486`, `ShV2=0.8728`) jumped to **`0.8793` Public LB (`#4/160`, `-0.0004` behind `#3 0.8797`; `#1 BendingForks 0.8859`, `#2 Hallucinating Neural Network 0.8828`)**, beating `E12d_Core_5L_grb_perclass` (`0.8784`). Also proved zero-param **Bayes-Optimal W-F1** lifts `Swap_4L_static` on `5/5` folds (`0.8770 -> 0.8801` Clean, `0.8797 -> 0.8831` Norm) and `3/5` folds peaked at `ep 16/16`.
39. **2026-12-02 (`E13a` Completed -> **`0.8811` NEW ALL-TIME RECORD `#3` PODIUM** + `E13b` & `E13c` Parallel `v6.1 @336` Notebooks Built & Uploaded — `ready`)**:
    - Executed [`21_E13a_bayes_optimal_wf1_and_swap4_lab.ipynb`](https://colab.research.google.com/drive/11H4vQBeNJfcD8r2YA8nlixWE1V2g2E3u) in `~20s` on CPU and submitted all 3 clean A/B/C Kaggle tests: **`E13a_Swap_4L_static_bayes_opt_cv0.8801.csv` surged to `0.8811` Public LB (`+0.0018` over `0.8793`, PODIUM `#3`, `Clean=0.8801`, `Norm=0.8831`, `ShV2=0.8755`, `5/5` fold wins `12:1`, `88` test flips, `Class 0: 3.52% -> 3.90%`)**, **`E13a_Swap_4L_grb_bayes_opt_cv0.8802.csv` hit `0.8807` LB (`+0.0020` over `0.8787`, `5/5` fold wins)**, and **`E13a_Swap_4L_grb_argmax_cv0.8786.csv` scored `0.8787` LB** (`-0.0006` vs `Swap_4L_static 0.8793`, providing the 11th consecutive confirmation that `NormNLL` `0.3486 < 0.3495` & `ShV2` `0.8747 > 0.8727` predict LB rank).
    - Proves cleanly that (1) Zero-Parameter Bayes-Optimal Weighted-F1 works strongly on Kaggle without overfitting, and (2) Pure `Swap_4L_static` out-generalizes `GRB`-gated variants -> selected **`100% Pure E12d_Swap_4L_static` (`T=1.00`, `NormNLL=0.3486`) as our Clean Gen-5 Teacher** for **TWO parallel `v6.1 @336` notebooks** (preventing teacher-cloning between siblings while halving wall-clock time): [`22_E13b_eva02_large_336_v6_noisy_student.ipynb`](https://colab.research.google.com/drive/1uuIXd_MsHiHp8AL8U6Vw9LZefrYKMc6R) (`EVA-02-Large @336`) and [`23_E13c_dinov2_large_336_v6_noisy_student.ipynb`](https://colab.research.google.com/drive/1iaXUAnpefCZtXIst2kxklaoKeb4w3LWy) (`DINOv2-Large reg4 @336`), both verified (`pyflakes=0`, `18` Stage-2 eps, `Greedy Top-4 NLL EMA Soup`, `Auto-GPU Engine v5` `T4..H100`, `16v` TTA, Sibling-Aware Cell 5 `Swap4_v6_Trio` + `BO d=1.0`).
40. **2026-12-02 (`E13b` & `E13c` Completed on `NVIDIA A100-SXM4-80GB` via `papermill` -> `0.8826` NEW ALL-TIME RECORD + `0.8815` & `0.8811` #1/#2 Single Models + Course Logbook `ADVICE 02/12` + `24_E13d` Built & Uploaded — `ready`)**:
    - Both parallel `v6.1 @336` notebooks completed cleanly (`bs=64×1`, `ckpt=0`, `compile=True`, `bf16_eval=True`, `eval_chunk=128`) and all 6 CSVs were verified on Kaggle:
      - **`E13b` (`EVA-02-L @336`)**: **`0.8815` Public LB** (**NEW #1 SINGLE MODEL EVER**, `+0.0067` over `E11b`, `Clean=0.8765`, `Norm=0.8796`, `ShV2=0.8748`, `NormNLL=0.3565`, `GRB=0.8570`, `Greedy Top-4 EMA Soup` adopted `3/5` folds, fixes `98` `E12d` / `73` `Swap4` errors); **`E13b_Add5_static_argmax = 0.8804`** (`Clean=0.8795`, `Norm=0.8827`, `ShV2=0.8771`, `NormNLL=0.34508`, `VSmooth=0.8840`) and **`E13b_Add5_static_bayes_opt = 0.8826` NEW ALL-TIME TEAM RECORD!**
      - **`E13c` (`DINOv2-L reg4 @336`)**: **`0.8811` Public LB** (**#2 SINGLE MODEL EVER**, `+0.0091` over `E11c`, `Clean=0.8754`, `Norm=0.8777`, `ShV2=0.8691`, `NormNLL=0.3668`, `Sharp[0,398)=0.9020`, fixes `88` `E12d` errors); **`E13c_Swap4_argmax = 0.8791`** (`NormNLL=0.3488`) and **`E13c_Swap4_bayes_opt = 0.8813`** (`BO Clean=0.8827`).
      - **Two Critical Audit Findings**: (a) **`Add5_E13b (0.8826)` did NOT even use `E13c (0.8811)`** (`w=[45.9% E12d, 39.2% E13b, 12.0% OLD E11c@252, 2.5% E11d, 0.4% E11b]`), because `Swap4_v6_Trio` downweighted `E13c` to `7.65%` due to higher `NormNLL 0.3668`; (b) **ALL `5/5` `E13c` folds peaked at final Ep `18/18`** (`loss=0.374–0.382`, `soup=False` `5/5`), motivating Dynamic WSD Epochs (`14..26` eps) in **`E13d`**!
    - Checked Prof. Lomurno's updated **Dec 2 Course Logbook**: new **`ADVICE 02/12 — Learning with Noisy Labels`** (*"crumb of doubt on every plate... avoid letting noisy targets be memorized late in training; inspect inter-model disagreement"*) + **`ADVICE 03/12`** teaser (*Random Seeds*). Built, unit-tested, and uploaded [`24_E13d_siglip2_so400m_384_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1tmBTcoGk5gN2nF79KtHJ0uBZvsxi_Cey) (`vit_so400m_patch16_siglip_384.v2_webli`, `MultiLayerDenseViT`, `WSDPatienceCooldownScheduler`, `ADVICE 02/12`, `50/50` Gen-6 Super-Teacher, and `Quartet_v6_Pure` / `static_reg` Cell-5 Tournament).
41. **2026-12-03 (`E13d` Completed Overnight on `NVIDIA A100-SXM4-80GB` via `papermill` -> `0.8840` NEW ALL-TIME RECORD `#2 / 167` + `0.8818` NEW #1 SINGLE + Quartet `0.890+` Attack Autopsy)**:
    - Executed [`24_E13d_siglip2_so400m_384_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1tmBTcoGk5gN2nF79KtHJ0uBZvsxi_Cey) cleanly overnight (`bs=64×1`, `ckpt=0`, `compile=True`, `bf16_eval=True`, `eval_chunk=128`):
      - **`E13d` (`SigLIP 2 SO400M @384 + DenseHead`)**: **`0.8818` Public LB** (**NEW #1 SINGLE MODEL EVER**, `+0.0084` over `E12c @256`!), `Opt-MS16 Clean = 0.8790` (**`Full-8v = 0.8810`!**), `Norm = 0.8839`, `ShV2 = 0.8769`, `NormNLL = 0.3591`, `Class 0 = 0.5714` (best single ever), `NonGRB = 0.8956`, fixes `59` `Add5_E13b` errors.
      - **`E13d_Quartet_v6_Pure_static_reg_argmax`** (`33.5% E12d + 27.0% E13b + 11.6% E13c + 27.9% E13d`, `L2=0.015`): **`0.8812` Public LB** (new pure argmax record, `Clean=0.8834`, `Norm=0.8856`, `ShV2=0.8790`, **`NormNLL=0.34395`**, Gen-7 Super-Teacher).
      - **`E13d_Quartet_v6_Pure_static_reg_bayes_opt`** (`d=1.0`): **`0.8840` Public LB (`#2 / 167`, `-0.0060` behind `#1 BendingForks 0.8900`, ahead of `#3 Hallucinating Neural Network 0.8834`!)**, `BO Clean=0.8841`, `BO Norm=0.8873`, `BO ShV2=0.8809`.
    - **Four Forensic Discoveries From Quartet Autopsy**: (1) `Full-8v (0.8810) > Opt-MS16 (0.8790)` on `E13d` (and `0.8730 > 0.8716` on `E12d`) because `c200` clips `39%` outer area & Class 0 tidal tails; (2) `79.9%` (`361/452`) of Quartet errors concentrate in `{0, 5, 6, 7}` (`C6<->C5: 91`, `C0<->C7: 65`, `C6<->C7: 55`), while `113/452` errors already have >=1/4 model right; (3) `158` clean train samples show `4/4` unanimous disagreement at `conf >= 0.85` (quantifying `ADVICE 02/12` label noise!); (4) `E13d` `T_opt=0.9152` indicates mild under-confidence from stacked smoothing (`ls=0.04 + pl_eps=0.03`). Verified Dec 3 Kaggle discussion (zero new host posts since Nov 30) and un-gated `timm 1.0.31` `DINOv3 LVD-1689M` + `@448` wave for `0.890+` push.
42. **2026-12-03 (`E14a` Completed -> **`0.8865` ALL-TIME RECORD `#2 / 167`**, **`0.8845` Pure ProbBMA**, **`0.8826` Argmax Record** + `E14b`/`E14c` Built)**:
    - Executed [`25_E14a_full8_saerens_stacker_noise_lab.ipynb`](https://colab.research.google.com/drive/1LimpQySKWYIZb0owwYya8Fut1eIT3NhV): `Q4_OptMS_ProbBMA_NoSW` beat `LogProb` (`0.8826 > 0.8812` argmax, `0.8845 > 0.8840` BO, `NormNLL=0.34179`, `E13c` share `11.5% -> 18.5%`), **`Stacker_C002_bayes_opt` surged to `0.8865` (`NormNLL=0.34055`, `-0.0035` from `#1 0.8900`)**, `Saerens EM` was rejected (`NormNLL` degraded), and `CL-v2` + Gen-7 Super-Teacher were exported for parallel `v7.1` `DINOv3` notebooks `26_E14b` & `27_E14c`.
43. **2026-12-04 (`E14b` Completed on NVIDIA L4 -> **`0.8843` NEW #1 SINGLE MODEL EVER**, **`0.8853` NEW PURE RECORD**, `0.8859` Stacker + `bg_r_med` OOD Diagnosis + Dec 3 Logbook `ADVICE 03/12`)**:
    - Executed [`26_E14b_convnext_large_dinov3_384_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1XQqnOvooOriNOQOFCCb8B1_SdrL5KOHm) (`ConvNeXt-Large DINOv3 @384 + MultiStageDenseConvNeXt + Dynamic WSD`; `L4` `bs=16x4`, `ckpt=0`, `compile=True`, `4/5` folds adopted Greedy Top-4 NLL EMA Soup, `3/5` peaked during cooldown `ep 24–26`): **standalone `E14b` hit `0.8843` Public LB (`+0.0025` over `E13d 0.8818`, beating our entire old `0.8840` ensemble SOLO!)** with `Opt-MS16=0.8806`, `Norm=0.8830`, `ShV2=0.8785`, `NormNLL=0.3602`, `GRB=0.8598`, **`[0,398)=0.9608`**, **`C4=0.9044`**, `C6=0.8098`, `C7=0.8044`, fixing `66` `E14a_Stack` errors!
    - **`E14b_Add5_PlusE14b_ProbBMA_NoSW_bayes_opt` hit `0.8853` Public LB (NEW ZERO-EXTRA-PARAM PURE RECORD, `+0.0008` over `E14a_bma_bo 0.8845`!)** (`NormNLL=0.34135`, `Oracle=91.97%`, `BO Norm=0.8881`, while unsubmitted `Swap_ConvDINOv3` hit `ShV2=0.8817` `+0.0031` & `5/5` BO wins). Meanwhile **`E14b_Add5_PlusE14b_Stacker_C002_bayes_opt`** hit `0.8859` (`-0.0006` vs `E14a 0.8865` despite `NormNLL=0.33857`). Checked Dec 3 Logbook (`ADVICE 03/12 — Random Seeds` + `ADVICE 04/12 — The Report` teaser).
44. **2026-12-04 (`E14c` Completed on `Tesla T4` -> `0.8809` Solo `#1 NormNLL 0.3570` / `0.8842` BMA / `0.8857` Stacker + Full 8-Model Forensic Audit + `28_E14d @448` Built & Verified)**:
    - Executed [`27_E14c_vit_large_dinov3_384_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1-ye2sdmxJxTvLMCa4ZKK05WfZMtIkhHY) on `Tesla T4` (`bs=8×8`): **`E14c`** (`ViT-L DINOv3 @384`) scored `0.8809` Public LB (`Opt-MS16=0.8775`, `Norm=0.8801`, `ShV2=0.8712`, **`NormNLL=0.3570` lowest single NLL ever!**, `C6=0.8128`, `C9=0.9590`, fixes `63` `E14a_Stack` errors); `Core5_NoE13c_ProbBMA` scored `0.8842`; `Core5_NoE13c_Stacker` scored `0.8857`.
45. **2026-12-04 (`E14d` Completed on `NVIDIA A100-SXM4-40GB` -> **`0.8866` NEW ALL-TIME RECORD (`NormNLL 0.33624`)**, **`0.8823 / 0.8867 Norm` #1 CV Solo**, `0.8851` `Grand7_ProbBMA` + 7-Model Plateau Forensic Autopsy)**:
    - Fixed Drive MIME of `27_E14c` (`text/plain` -> `application/vnd.google.colaboratory`, identical SHA-256 `4496c633...`), then executed [`28_E14d_eva02_large_448_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1Pq3nTu99KoZNHL9GUVIscYUsBlelBrgh) (`A100-40GB`, `bs=16×4`, `ckpt=0`, `compile=True`, `bf16_eval=True`, `WSD` stops `[26,17,19,21,19]`, `Soup 4/5`): standalone **`E14d`** set `#1` CV records across **`Clean=0.8823`**, **`Norm=0.8867`**, **`ShV2=0.8791`**, **`Hard4(0,5,6,7)=0.8022`**, **`C7=0.8160`** (`0.8820` Public LB, fixing `73` `E14a_Stack` & `81` `E13b` errors); **`Grand7_ProbBMA_NoSW + BO`** (`Oracle=92.57%`) hit `0.8851` LB (`ShV2_BO=0.8837`, `NormNLL=0.34043`); and **`Grand7_AllHiRes_LR_C002_WinLap_StackerV2_bayes_opt`** dropped **`NormNLL` to all-time lowest `0.33624`** (`JointNLL=0.34242`, `BO ShV2=0.8840`) and set our **NEW ALL-TIME TEAM RECORD `0.8866` Public LB**. Built-in Fold-Merging Audit (`1/14,736` test flip) and gated Margin/`HGB depth=2` cleanly resolved those hypotheses; post-run 7-model plateau autopsy isolated `65.4%` `ALL-7-WRONG` Bayes/noise ceiling, `4.0–5.9% -> 2.0–3.7%` test echo chamber, and `0.776x` `C0` PL starvation.
    - Local 8-model forensic audit (`scratch/stacker_lab/`) established exact root causes (`E14a_stack` `+0.0035` LB variance vs `±0.0001..0.0012` on all other runs; `E14c` under-converged at `loss=0.405` vs `E14b 0.351` causing Cell 5 to drop `E13c`; `log1p(lap)` `-3.58σ` > `bg_r_med` `-1.93σ` covariate extrapolation; `E12b`/`E11d` receiving only `0.04%–0.05%` BMA weight; and `E13b` still receiving `29%–35%` weight while stuck on `v6.1 @336`). Built, `pyflakes=0` verified, real-data Cell-5 tested, and uploaded [`28_E14d_eva02_large_448_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1Pq3nTu99KoZNHL9GUVIscYUsBlelBrgh)!

46. **2026-12-05 (`E15a` Completed -> **`0.8876` NEW ALL-TIME RECORD (+0.0010 LB!)** & **`0.8855` NEW PURE `ProbBMA_BO` RECORD** + `ADVICE 05/12` TTA + Pre-Run `29_E14e` Audit & Upgrade)**:
    - Executed [`30_E15a_d8_diagonal_tta_and_embedding_graph_lab.ipynb`](https://colab.research.google.com/drive/1bcCB9O_vDDsB33Pw3nsn0udw7OM76gMM) on Colab GPU (cached across `[E14b, E14d, E13d, E14c, E12d]`, zero retraining):
      - **Stage 1 (`D_8` Diagonal TTA Fusion) Delivered Massive Universal Lift**: Adding `4` balanced diagonal views (`+45°`, `+135°+hflip`, `+225°`, `+315°+hflip` with `BORDER_REFLECT_101`) improved **ALL 5/5 models across 25/25 folds** (`E12d` `JointNLL 0.37071 -> 0.36402 -0.00669`, `E14c` `0.36998 -> 0.36408 -0.00590`, `E14b` `0.37151 -> 0.36576 -0.00576`, `E14d` `0.36976 -> 0.36608 -0.00368`, `E13d` `0.37443 -> 0.37086 -0.00357`), and **ALL 5/5 models maxed out the `alpha_d8 = 0.35` ceiling**!
      - **`E15a_Grand7_D4D8_ProbBMA_NoSW_bayes_opt`** dropped `NormNLL 0.34043 -> 0.33990` (`JointNLL 0.34590 -> 0.34508`) and set a **NEW PURE ZERO-EXTRA-PARAM RECORD `0.8855` LB** (`+0.0004` vs `E14d 0.8851`, `+0.0002` vs `E14b 0.8853`).
      - **`E15a_Grand7_D4D8_StackerV2_bayes_opt`** slashed `ShNLL 0.34861 -> 0.34740 (-0.00121!)`, `JointNLL 0.34242 -> 0.34178 (-0.00064!)`, and `NormNLL 0.33624 -> 0.33616` (all-time lowest!), surging **`+0.0010` to NEW ALL-TIME TEAM RECORD `0.8876` Public LB** (`70` test diffs vs `0.8866`).
      - **Strict Zero-Leakage Gates Protected LB**: `Stage 2 EmbMeta` (`10,624`-d, solo `0.87611 / 0.37156`, fixes `25` Stage-1 errors) received `beta_emb = 0.0` (rejected by gate; `E14d` had low cross-fold cosine `0.32–0.75`), while `Stage 3 Transductive Graph` (`k=20, gam=12, a=0.10, st=1`) gained `+0.00029 NormWF1` (`0.88473 -> 0.88502`) & `-0.00003 NormNLL` (just below `0.00005` threshold -> `adopted=False`), so `E15a_GrandMeta` tied **`0.8876` LB**.
    - Checked Dec 5 Course Logbook (`ADVICE 04/12` full text + new **`ADVICE 05/12 — Test-Time Augmentation`**) and performed pre-run audit of [`29_E14e`](https://colab.research.google.com/drive/1e6aMQZrIeuoI-GYfzIuoQf8fn1Sk6rhK): **caught & fixed a Cell-5 `stack_pools` `KeyError` bug** (`Pure4_V7_Elite -> Pure5_V7_Elite/Core6_Top/Grand8_AllHiRes`), added T4 eval-chunk fallback (`>=4`), and **upgraded `E14e`'s Gen-9 Teacher to `E15a_GrandMeta (0.8876 LB D4+D8)`** so `PE-Core-Large` distills `D_8` diagonal invariance overnight (full Cell 5 E2E verified, `pyflakes=0`, updated on Drive).
47. **2026-12-05 (`E14e` Completed on `NVIDIA L4` -> **`0.8881` NEW ALL-TIME RECORD**, **`0.8877` NEW #1 SINGLE MODEL EVER**, **`0.8865` NEW PURE `ProbBMA_BO` RECORD** + `31_E15b` Full 8-View `D_8` Built & Verified)**:
    - Executed [`29_E14e_pe_core_large_336_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1e6aMQZrIeuoI-GYfzIuoQf8fn1Sk6rhK) cleanly across all 5 folds on `NVIDIA L4` (`bs=16x4`, `ckpt=0`, `compile=True`, `WSD` stops `[26,26,26,26,26]`, `Greedy Soup` `4/5` folds):
      - **`E14e` Standalone (`vit_pe_core_large_patch14_336.fb`)**: **`0.8877` Public LB (`+0.0034` over `E14b 0.8843`, beating entire `E15a` 7-model `0.8876` ensemble SOLO!)** with `Opt-MS16 Clean=0.87984` (`0.87987±0.00621`, `Full-8v=0.87732`), `Norm=0.88197`, `ShV2=0.87626`, **ALL-TIME LOWEST SOLO `NormNLL=0.35061` (`-0.00638`!)**, `Non-GRB=0.89920`, `C9=0.96541`, `C5=0.85208`, `C0=0.57047`, `[0,398)=0.90196`, `[2255,inf)=0.88959`, fixing `55` `E15a` / `73` `E14b` / `81` `E14d` / `100` `E12d` errors and breaking the test echo chamber (`H(Test)=0.4011` vs `H(OOF)=0.4037`).
      - **`E14e_Core6_Top_ProbBMA_NoSW + BO`**: **`0.8865` Public LB (NEW PURE ZERO-EXTRA-PARAM RECORD, `+0.0010` vs `E15a 0.8855`)** (`NormNLL=0.33835`, `ShNLL=0.34853`, `JointNLL=0.34344`, `BO_ShV2=0.88462`; weights `E14e=25.19%, E14d=17.76%, E12d=17.41%, E14c=15.47%, E14b=12.27%, E13d=11.90%`).
      - **`E14e_Core6_Top_LR_C003_WinLap_StackerV2 + BO`**: **`0.8881` Public LB (NEW ALL-TIME TEAM RECORD, `+0.0005` vs `E15a 0.8876`)** & **ALL-TIME LOWEST `NormNLL=0.33373`, `JointNLL=0.33966`** (first ever `< 0.340`), WITHOUT any `D_8` diagonal TTA!
    - Ran real-data `E15a+E14e` local forensics & built/E2E-verified [`31_E15b_full_d8_core6_grand8_meta_lab.ipynb`](https://colab.research.google.com/drive/1JLMYBWsjTaTLFKhICST0yRMQno0cGVc3) (`pyflakes=0`, 8-view `D_8` test passed, local Cell 4 preview already dropped `Core6_Top` `JointNLL 0.33966 -> 0.33879` BEFORE extracting `E14e` `D_8`!).
48. **2026-12-06 (`E15b` Completed on `NVIDIA L4` -> **`0.8887` NEW ALL-TIME RECORD (`Core6_Top`)**, **`0.8868` NEW PURE `ProbBMA` RECORD (`Pure5_V7_Elite`)**, **`0.8879` `Grand8`** + `ADVICE 06/12` + `E16` Local Array Forensics)**:
    - Executed [`31_E15b_full_d8_core6_grand8_meta_lab.ipynb`](https://colab.research.google.com/drive/1JLMYBWsjTaTLFKhICST0yRMQno0cGVc3) cleanly on `NVIDIA L4` (reusing `E15a`'s `halfA` caches at `0.0s`, completing all `8` diagonal views `halfA+halfB` for `[E14e, E14b, E14d, E14c, E13d, E12d]`, `halfA==halfB Test = 99.01%..99.33%`):
      - **Stage 1 (`Prob8v > LogP8v` `6/6` models, `6/6` adopted)**: `E14e` (`a*=0.31`, `NormNLL 0.35061 -> 0.34925`, `70/30` fixed `0.34856`, `JointNLL -0.00401`), `E14b` (`a*=0.45`, `0.35762`, `JointNLL -0.00773`), `E14c` (`a*=0.36`, `0.35463`, `JointNLL -0.00679`), `E14d` (`a*=0.25`, `0.35715`, `JointNLL -0.00408`), `E13d` (`a*=0.13`, `0.35876`, `JointNLL -0.00311`), `E12d` (`a*=0.45`, `0.35552`, `JointNLL -0.00689`).
      - **`E15b_Core6_Top_MultiC123_a35_FullD8_StackerV2_bayes_opt`**: **`0.8887` Public LB (NEW ALL-TIME TEAM RECORD, `+0.0006` vs `E14e 0.8881`, `+0.0011` vs `E15a 0.8876`)** (`NormNLL=0.33418`, `ShNLL=0.34470`, `JointNLL=0.33944`, `BO_Clean=0.88271`, `BO_Norm=0.88672`, **`BO_ShV2=0.88467`**, `4/5` wins, `#1` in 500× bootstrap `0.88682±0.00565`, `76` test diffs vs `0.8881`).
      - **`E15b_Grand8_AllHiRes_LR_C003_a30_FullD8_StackerV2_bayes_opt`**: **`0.8879` Public LB** (`NormNLL=0.33416`, `JointNLL=0.33953`, `BO_Norm=0.88578`, `53` diffs vs `0.8887`). Confirms orthogonal 6-family `Core6_Top` beats redundant 8-model `Grand8`.
      - **`E15b_Pure5_V7_Elite_FullD8_ProbBMA_NoSW_bayes_opt`**: **`0.8868` Public LB (NEW PURE ZERO-EXTRA-PARAM RECORD, `+0.0003` vs `E14e_bma`)** (`NormNLL=0.33881`, `JointNLL=0.34357`, `BO_Clean=0.88368`, `BO_Norm=0.88598`, `weights={'E13d': 0.1492, 'E14b': 0.1969, 'E14c': 0.1985, 'E14d': 0.1776, 'E14e': 0.2778}`, `T_post=0.9682`, `104` test diffs vs `0.8887`).
    - Checked Dec 6 Logbook (`ADVICE 05/12` full + new `ADVICE 06/12 — Ensembles` teaser) and ran local real-array `E16` forensics identifying the exact fold-alpha variance effect AND **`Multi-Pool Consensus StackerV2` (`50% Core6 + 25% Pure5 + 25% Grand8` -> `JointNLL 0.33910`, `BO_ShV2 0.88525`, `89.4%` bootstrap win)** for **`E16`** (`Dec 6–7` CPU).

### Experiment Results Summary
| Exp ID | Variant / Key Changes | Offline Clean W-F1 (mean ± std) | Global Clean OOF W-F1 | Clean Unique OOF | Public LB | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`E01`** | `convnext_small.fb_in22k_ft_in1k` @256, raw train (4,328), D4 only | `0.8376 ± 0.0115` | `0.8377` | `0.8356` | `0.8289` | done |
| **`E02a`** | + Clean train (drop 332 aliens, 1 blank, 6 conflicts = 3,989 rows) | `0.8436 ± 0.0132` | `0.8441` | `0.8410` | `0.8301` | done |
| **`E02b`** | + Clean train + `1/dup_group_size` loss weighting (3,989 rows) | `0.8391 ± 0.0094` | `0.8395` | `0.8368` | `0.8274` | done (negative ablation) |
| **`E03`** | Built on `E02a` + `domain_shift_v2` (`ReflectAffine`, `hue=0.50`, blur, noise) + `LS=0.05` + `EMA` + `8-view D4 TTA` | `0.8549 ± 0.0088` | `0.8549` | `0.8529` | `0.8619` | done |
| **`E04`** | Explainability (`D4` Aug-GradCAM `E02a` vs `E03`), Nested-CV calibration (`T=0.9762`), `{0,5,6,7}` audit, `5-NN=0.8356` t-SNE, L4 CUDA log | `0.8549 ± 0.0088` | `0.8549` | `0.8529` | `—` | done |
| **`E05`** | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` @336 + CLIP norm + `LLRD(0.75)` + `MixUp(0.2, p=0.35)` + `domain_shift_v2` + `EMA` + `TTA-8` | `0.8434 ± 0.0127` | `0.8432` | `0.8419` | `0.8533` | done |
| **`E05_ens`** | Nested-CV geometric log-prob blend `0.69*E03 (ConvNeXt-S @256) + 0.31*E05 (EVA-02-B @336)` (`fold w=[0.30,0.30,0.30,0.35,0.30]`) | `0.8616 ± 0.0099` | `0.8616` | `0.8599` | `0.8635` | done |
| **`E06`** | `convnextv2_base.fcmae_ft_in22k_in1k_384` @288 + `domain_shift_v3` + StageLR + `LS=0.05` + `EMA(0.988)` + L4 Fast Engine v2 | `0.8535 ± 0.0109` | `0.8536` | `0.8528` | `0.8672` | done |
| **`E06_ens3`** | Nested-CV temp-cal log-prob blend `0.32*E03 + 0.38*E05 + 0.30*E06` (`T=[0.9762, 0.8725, 0.9976]`) | `0.8627 ± 0.0085` | `0.8628` | `—` | `0.8659` | done |
| **`E07`** | `caformer_s36.sail_in22k_ft_in1k_384` @384 + `domain_shift_v3` + StageLR + `LS=0.05` + `EMA(0.988)` + L4 Fast Engine v2 (`notta` selected) | `0.8559 ± 0.0066` | `0.8557` | `0.8531` | `0.8574` | done |
| **`E07_ens2`** | Pure `v3` Nested-CV NormNoise+Shifted prob blend `0.535*E06 + 0.465*E07_notta` | `0.8599 ± 0.0079` | `0.8602` | `—` | `0.8683` | done |
| **`E07_ens4`** | Test-aligned 4-Arch Nested-CV log-prob `0.26*E03 + 0.25*E05 + 0.40*E06 + 0.09*E07_notta` | `0.8629 ± 0.0079` | `0.8630` | `—` | `0.8690` | done |
| **`E07b_ens2`** | Pure `v3` Nested-CV temp-cal NLL-opt log-prob `0.49*E06 + 0.51*E07_tta` (`T=[1.0023, 0.9738]`) | `0.8626 ± 0.0094` | `0.8628` | `—` | `0.8678` | done |
| **`E07b_ens4`** | 4-Arch Nested-CV temp-cal NLL-opt log-prob `0.36*E03 + 0.20*E05 + 0.20*E06 + 0.24*E07_tta` (`NLL=0.3962`) | `0.8646 ± 0.0075` | `0.8647` | `—` | `0.8674` | done |
| **`E08`** | `swinv2_base_window12to16_192to256.ms_in22k_ft_in1k` @256 + `domain_shift_v4` + `ShiftedVal_v2` + `cpb_mlp` StageLR + eager NCHW + `D4-TTA8` | `0.8558 ± 0.0069` | `0.8556` | `0.8543` | `0.8622` | done |
| **`E08_ens3`** | Pure modern `v3/v4` Test-Aligned Nested-CV NLL blend `0.41*E06 + 0.25*E07_tta + 0.34*E08` (`NormTPr=0.8714`, `NLL=0.4016`) | `0.8645 ± 0.0093` | `0.8646` | `—` | `0.8709` | done |
| **`E08_ens5`** | All 5-Arch Nested-CV NLL blend `0.30*E03 + 0.20*E05 + 0.20*E06 + 0.10*E07_tta + 0.20*E08` (`NormTPr=0.8720`, `NLL=0.3945`) | `0.8660 ± 0.0074` | `0.8661` | `—` | `0.8699` | done |
| **`E09`** | `eva02_base_patch14_448...` @336 + CLIP norm + `domain_shift_v4` + **Zero `MixUp`** + `LLRD(0.80)` + `NormNoise` selection + `D4-TTA8` | `0.8528 ± 0.0157` | `0.8527` | `0.8526` | `0.8619` | done |
| **`E09_ens4`** | Pure Modern 4-Family Quartet `0.32*E06 + 0.15*E07_tta + 0.26*E08 + 0.27*E09` (`NormTPr=0.8727`, `NLL=0.3999`) | `0.8658 ± 0.0117` | `0.8659` | `—` | `0.8713` | done |
| **`E09_ens5`** | 5-Arch blend replacing `E05` with `E09` (`0.32*E03 + 0.20*E06 + 0.08*E07_tta + 0.17*E08 + 0.23*E09`) | `0.8668 ± 0.0098` | `0.8669` | `—` | `0.8709` | done |
| **`E09b_g2`** | Zero-retraining **2-Regime Sharpness-Gated Quartet** (`lap<712` `[0.43,0.03,0.26,0.28]` vs `>=712` `[0.20,0.28,0.27,0.25]`) | `—` | `0.8671` | `—` | `0.8713` | done |
| **`E09b_g2p`** | **2-Regime Sharpness-Gated Quartet + De-Biased Bayes Prior Shift (`alpha=0.25`)** (`NormNLL=0.4057`) | `—` | **`0.8675`** | `—` | `0.8720` | done |
| **`E10_g2`** | **Multi-Scale `D4` TTA (`12–14v`, `E06–E09`) + 2-Regime Gated Quartet** (`alpha=0.00`, `NormNLL=0.4026`) | `—` | `0.8634` | `—` | `0.8721` | done |
| **`E10_g2p25`** | Multi-Scale Gated Quartet + De-Biased Prior Shift (`alpha=0.25`, `NormNLL=0.4028`) | `—` | `0.8649` | `—` | `0.8713` | done (negative prior ablation) |
| **`E10_g2p50`** | Multi-Scale Gated Quartet + De-Biased Prior Shift (`alpha=0.50`, `NormNLL=0.4045`) | `—` | `0.8640` | `—` | `0.8711` | done (negative prior ablation) |
| **`E11a`** | **`convnext_large_mlp.clip_laion2b...` (`200M`, `@256`) Soft Noisy Student (`domain_shift_v5`, 2-Stage 13-Depth `LLRD`, `12v MS-TTA`)** | `0.8620 ± 0.0080` | `0.8621` (`Full-8v 0.8639`) | `—` | **`0.8752`** | **done (NEW #1 SINGLE, +0.0133 vs `E09`!)** |
| **`E11a_s5`** | **5-Model Static NLL Blend (`E06–E09 + E11a`, `w=[0.02,0.00,0.14,0.09,0.75]`, `NormNLL=0.3718`, `VSmooth=0.8689`)** | `—` | **`0.8698`** | `—` | `0.8755` | done |
| **`E11a_g25`** | **5-Model 2-Regime Sharpness-Gated Blend (`E06–E09 + E11a`, `Smooth 75%` / `Sharp 70%` `E11a`)** | `—` | `0.8690` | `—` | `0.8757` | done |
| **`E11b`** | **`eva02_large_patch14_448.mim_m38m...` (`304M`, `@280`) Gen-2 ViT Student (`domain_shift_v5b`, 14ep 26-tier `LLRD=0.90`, `Opt-MS12`)** | **`0.8745 ± 0.0037`** | `0.8746` (`Full-8v 0.8651`) | `—` | `0.8748` | done (`#1` Clean/Norm/NLL single!) |
| **`E11b_s6`** | **6-Model Static Continuous-NLL Blend (`44.2% E11a_opt + 48.9% E11b_opt + 5.8% E08 + 1.1% E06`, `NormNLL=0.3586`)** | `—` | **`0.8751`** | `—` | **`0.8769`** | **done (NEW ALL-TIME BEST LB `#4/149`, `-0.0001` from `#3`!)** |
| **`E11b_g26`** | **6-Model 2-Regime Sharpness-Gated Blend (`Smooth 44%/45%`, `Sharp 43%/52%`, `NormNLL=0.3594`)** | `—` | `0.8751` | `—` | `0.8767` | done |
| **`E11c`** | **`vit_large_patch14_reg4_dinov2.lvd142m` (`304M`, `@252`) Gen-3 Pure SSL Register-ViT (`domain_shift_v5b`, `T=1.05`, `L4 Fast Engine v4`, `Opt-MS12`)** | `0.8662 ± 0.0039` | `0.8663` (`Norm 0.8695`) | `—` | `0.8720` | done (`0.9020` on `[0,398)`, `C4 0.8496`) |
| **`E11c_s7`** | **7-Model Static Continuous-NLL Blend (`31.4% E11a + 40.0% E11b + 24.8% E11c + 3.2% E08 + 0.7% E06`, `NormNLL=0.3557`)** | `—` | **`0.8758`** (`Norm 0.8783`) | `—` | **`0.8785`** | **done (NEW ALL-TIME BEST LB `#3/154` PODIUM!)** |
| **`E11d`** | **`swinv2_large_window12to16_192to256.ms_in22k_ft_in1k` (`197M`, `@256`) Gen-3 SwinV2 Student (`domain_shift_v5b`, `T=1.05`, `L4 Fast Engine v4` eager)** | `0.8620 ± 0.0085` | `0.8621` (`Norm 0.8630`) | `—` | `0.8689` | done (`+0.0067` vs `E08`; `#1` sharp `[2255,inf)=0.8770`, fixes `66` `E11b_s6` errs) |
| **`E11d_s7`** | **7-Model Static Continuous-NLL Blend (`38.2% E11a + 43.1% E11b + 15.8% E11d + 2.2% E08 + 0.8% E06`, `NormNLL=0.3583`)** | `—` | `0.8732` (`Norm 0.8763`) | `—` | **`0.8775`** | done (`+0.0006` above `E11b_s6 0.8769`! Proves `SwinV2-L` `GRB` orthogonality) |
| **`E12a_4l_gp`** | **4-Large `GRB/Non-GRB` Gating (`62%` CNN+SwinV2 on `GRB`) + Zero-Bias Per-Class `W` (`NormNLL=0.3535`)** | `—` | `0.8757` (`Norm 0.8784`) | `—` | **`0.8789`** | **done (NEW ALL-TIME BEST `#3/154`, `+0.0004`!)** |
| **`E12a_4l_st`** | **Pure 4-Large Static Continuous-NLL Blend (`[0.283 E11a, 0.368 E11b, 0.232 E11c, 0.117 E11d]`, `NormNLL=0.3552`)** | `—` | `0.8744` (`Norm 0.8774`) | `—` | **`0.8787`** | done (Anti-Shakeup Anchor beat 8M & `0.8785`!) |
| **`E12a_8m_gp`** | **8-Model (`E06..E09 + 4 Large`) `GRB/Non-GRB` + Per-Class `W` (`Oracle=93.2%`, `NormNLL=0.3546`)** | `—` | `0.8762` (`Norm 0.8787`) | `—` | `0.8786` | done |
| **`E12b`** | **`convnextv2_large.fcmae_ft_in22k_in1k_384` (`198M`, `@288`) Gen-4 Student (`A100-40GB`, `domain_shift_v5b`)** | `0.8648 ± 0.0107` | `0.8648` (`Norm 0.8641`) | `—` | **`0.8730`** | done (`#3` single ever! `Sharp>=2255=0.8798`, fixes `61` `E12a` errs) |
| **`E12b_5l_gp`** | **5-Large (`E11a..d + E12b`) `GRB/Non-GRB` Gating (`14.5%` GRB / `0%` NonGRB) + Per-Class `W` (`NormNLL=0.3541`)** | `—` | `0.8762` (`Norm 0.8790`) | `—` | `0.8785` | done (`NormNLL 0.3541 > 0.3535 E12a`) |
| **`E12b_5l_st`** | **5-Large Static Continuous-NLL (`w=[0.275,0.359,0.212,0.112,0.042]`, `NormNLL=0.3552`)** | `—` | `0.8741` (`Norm 0.8773`) | `—` | `0.8784` | done |
| **`E12c`** | **`vit_so400m_patch16_siglip_256.v2_webli` (`412.9M`, `@256`) `SigLIP 2` Gen-4 Student (`L4`, `Auto-GPU v5`)** | `0.8644 ± 0.0072` | `0.8644` (`Norm 0.8701`) | `—` | **`0.8734`** | **done (`#3` single ever! `C0 0.5473`, fixes `58` `E12a` errs)** |
| **`E12c_6l_gp`** | **6-Large All (`E11a..d + E12b + E12c`) `GRB/Non-GRB` Gating + Per-Class `W` (`NormNLL=0.3531`, `ShV2=0.8705`)** | `—` | `0.8760` (`Norm 0.8788`) | `—` | `0.8785` | done (`0.8%–1.0%` static wt due to Gen-4 cloning) |
| **`E12c_5l_st`** | **5-Large Core Static Continuous-NLL (`E11a..d + E12c`, `NormNLL=0.3549`, `ShV2=0.8715`)** | `—` | `0.8737` (`Norm 0.8769`) | `—` | `0.8785` | done |
| **`E12d`** | **`convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384` (`199.9M`, `@384`) `v6` Student (Split `v6/pl_v6`, Top-3 Soup, `16v` TTA)** | `0.8714 ± 0.0060` | `0.8716` (`Full-8v 0.8730`) | `—` | **`0.8772`** | **done (`#1` SINGLE EVER! `NormNLL=0.3573`, `GRB=0.8541`)** |
| **`E12d_s4`** | **Pure `Swap_4L_static` (`56.7% E12d + 25.5% E11b + 14.4% E11c + 3.4% E11d`, `NormNLL=0.3486`, `ShV2=0.8728`)** | `—` | **`0.8770`** (`Norm 0.8797`) | `—` | **`0.8793`** | **done (NEW ALL-TIME TEAM RECORD `#4/160`, `-0.0004` from `#3`!)** |
| **`E12d_5l_gp`** | **5-Large `Core_5L` (`E11a..d + E12d`) `GRB/Non-GRB` Gating + Per-Class `W` (`NormNLL=0.3472`, `ShV2=0.8717`)** | `—` | **`0.8779`** (`Norm 0.8812`) | `—` | `0.8784` | done (`E11a` weight collapsed to `0.0002`, Gen-5 Teacher=`0.3478` NLL) |
| **`E13a_s4_bo`** | **Zero-Param Bayes-Optimal Weighted-F1 (`d=1.0`, `5/5` folds) on `Swap_4L_static` (`88` test flips, `C0 3.52%->3.90%`)** | `—` | **`0.8801`** (`Norm 0.8831`) | `—` | **`0.8811`** | **done (NEW ALL-TIME TEAM RECORD `#3` PODIUM, `+0.0018`!)** |
| **`E13a_grb_bo`** | **Zero-Param Bayes-Optimal Weighted-F1 (`d=1.0`, `5/5` folds) on `Swap_4L_grb` (`98` test flips vs `0.8793`)** | `—` | **`0.8802`** (`Norm 0.8842`) | `—` | **`0.8807`** | done (`+0.0020` over `E13a_grb` argmax) |
| **`E13a_grb`** | **Pure `Swap_4L_grb` Argmax (8-weight 2-Regime GRB/Non-GRB gating without `Per-Class W`)** | `—` | `0.8786` (`Norm 0.8817`) | `—` | `0.8787` | done (`NormNLL 0.3495 > 0.3486` Static) |
| **`E13c`** | **`vit_large_patch14_reg4_dinov2.lvd142m` (`304.4M`, `@336`) `v6.1` Student (`A100-80GB`, `18` ep, peaked `5/5` ep18)** | `0.8754 ± 0.0072` | `0.8754` (`Norm 0.8777`) | `—` | **`0.8811`** | **done (`#2` SINGLE EVER! `+0.0091` vs `E11c`, `[0,398)=0.9020`)** |
| **`E13c_s4`** | **`Swap4_E13c_static` Argmax (`56.1% E12d + 25.7% E11b + 13.4% E13c + 4.8% E11d`, `NormNLL=0.3488`)** | `—` | `0.8790` (`Norm 0.8811`) | `—` | `0.8791` | done (`Oracle 91.74%`, `ShV2 0.8745`) |
| **`E13c_s4_bo`** | **`Swap4_E13c_static + Bayes-Optimal W-F1` (`d=1.0`, `4/5` fold wins)** | `—` | **`0.8827`** (`Norm 0.8851`) | `—` | **`0.8813`** | done (`+0.0022` over argmax) |
| **`E13b`** | **`eva02_large_patch14_448.mim_m38m...` (`304.2M`, `@336`) `v6.1` Student (`A100-80GB`, Greedy Soup `3/5` folds)** | **`0.8765 ± 0.0062`** | `0.8765` (`Norm 0.8796`) | `—` | **`0.8815`** | **done (NEW #1 SINGLE EVER! `NormNLL=0.3565`, `GRB=0.8570`)** |
| **`E13b_a5`** | **`Add5_E13b_static` Argmax (`45.9% E12d + 39.2% E13b + 12.0% E11c + 2.5% E11d`, `NormNLL=0.3451`)** | `—` | `0.8795` (`Norm 0.8827`) | `—` | **`0.8804`** | **done (NEW ARGMAX RECORD! `ShV2 0.8771`, excludes `E13c`)** |
| **`E13b_a5_bo`** | **`Add5_E13b_static + Bayes-Optimal W-F1` (`d=1.0`, `180` test diffs vs `0.8793`)** | `—` | `0.8810` (`Norm 0.8851`) | `—` | `0.8826` | done (`+0.0015` vs `E13a`) |
| **`E13d`** | **`vit_so400m_patch16_siglip_384.v2_webli` + `MultiLayerDenseHead` + `WSD Cooldown` + `ADVICE 02/12`** | `0.8790 ± 0.0074` | `0.8790` (**`Full-8v 0.8810`**) | `—` | **`0.8818`** | **done (NEW #1 SINGLE EVER! `C0=0.5714`, `NonGRB=0.8956`)** |
| **`E13d_q4_reg`** | **`Quartet_v6_Pure Static-Reg` (`33.5% E12d + 27.0% E13b + 11.6% E13c + 27.9% E13d`, `NormNLL=0.3440`)** | `—` | `0.8834` (`Norm 0.8856`) | `—` | **`0.8812`** | **done (NEW ARGMAX RECORD! `ShV2=0.8790`, Gen-7 Teacher)** |
| **`E13d_q4_bo`** | **`Quartet_v6_Pure Static-Reg + Bayes-Optimal W-F1` (`d=1.0`, `137` test diffs vs `0.8826`)** | `—` | **`0.8841`** (`Norm 0.8873`) | `—` | **`0.8840`** | **done (NEW ALL-TIME RECORD `#2 / 167`! `ShV2_BO=0.8809`)** |
| **`E14a_bma`** | **`Q4_OptMS_ProbBMA_NoSW` Argmax (`w=[0.279,0.283,0.185,0.253]`, `Post-T=0.9635`, `NormNLL=0.3418`)** | `—` | `0.8821` (`Norm 0.8845`) | `—` | **`0.8826`** | **done (NEW ARGMAX RECORD! `E13c` weight `18.5%`, Clean Gen-7 Teacher)** |
| **`E14a_bma_bo`** | **`Q4_OptMS_ProbBMA_NoSW` + Zero-Param Bayes-Optimal W-F1 (`d=1.0`, `NormNLL=0.3418`)** | `—` | `0.8841` (`Norm 0.8871`) | `—` | **`0.8845`** | **done (Pure Zero-Extra-Param Record `+0.0005` vs `0.8840`)** |
| **`E14a_stack_bo`** | **Meta-Stacker (`70% ProbBMA + 30% L2-LogReg C=0.02`, `Full-8v + TidalSafe`) + BO (`d=1.0`, `NormNLL=0.3406`)** | `—` | `0.8830` (`Norm 0.8864`) | `—` | **`0.8865`** | **done (ALL-TIME RECORD `#2 / 167` `-0.0035` from `#1 0.8900`! `C0=0.5806`)** |
| **`E14b`** | **`convnext_large.dinov3_lvd1689m @384 + MultiStageDenseConvNeXt + WSD + E14a Gen-7 PL` (`L4`, `Soup 4/5`)** | `0.8805 ± 0.0067` | **`0.8806`** (`Norm 0.8830`) | `—` | **`0.8843`** | **done (NEW #1 SINGLE MODEL EVER! `+0.0071` vs `E12d`, beats `0.8840` ensemble SOLO!)** |
| **`E14b_bma_bo`** | **`Add5_PlusE14b` (`E12d+E13b+E13c+E13d+E14b`) Pure `ProbBMA_NoSW + BO` (`NormNLL=0.3414`)** | `—` | `0.8850` (`Norm 0.8881`) | `—` | **`0.8853`** | **done (NEW PURE ZERO-EXTRA-PARAM RECORD `+0.0008`! `Oracle=91.97%`)** |
| **`E14b_stack_bo`** | **`Add5_PlusE14b_Stacker_C002 + BO` (`10-stream` + raw `bg_r_med`, `NormNLL=0.3386`, `ShV2=0.8821`)** | `—` | **`0.8858`** (`Norm 0.8885`) | `—` | `0.8859` | done (covariate OOD audit -> `E14d StackerV2`) |
| **`E14c`** | **`vit_large_patch16_dinov3.lvd1689m @384 + MultiLayerDenseViT + WSD` (`T4`, `Soup 1/5`, `NormNLL=0.3570`)** | `0.8775 ± 0.0065` | `0.8775` (`Norm 0.8801`) | `—` | **`0.8809`** | done (`#1` solo `NormNLL=0.3570`, `C6=0.8128`; `loss=0.405`) |
| **`E14c_bma_bo`** | **`Core5_NoE13c` (`E12d+E13b+E13d+E14b+E14c`) Pure `ProbBMA_NoSW + BO` (`ShV2=0.8837`)** | `—` | `0.8843` (`Norm 0.8876`) | `—` | `0.8842` | done (`5/5` fold wins; dropped `E13c` -> `Pure4_DINOv3` `ShV2=0.8840`) |
| **`E14c_stack_bo`** | **`Core5_NoE13c_Stacker_C002 + BO` (`10-stream` + raw covariates, `NormNLL=0.3374`, `ShV2=0.8821`)** | `—` | `0.8845` (`Norm 0.8879`) | `—` | `0.8857` | done (all-time `NormNLL=0.33736`, `log1p(lap)` `-3.58σ` fixed in `E14d`) |
| **`E14d`** | **`eva02_large_patch14_448.mim_m38m...` Native `@448` + `DenseHead` + `WSD` + Clean Gen-8 PL (`A100-40GB`, `Soup 4/5`)** | **`0.8823 ± 0.0052`** | **`0.8823`** (`Norm 0.8867`) | `—` | `0.8820` | **done (#1 CV SINGLE! `ShV2=0.8791`, `Hard4=0.8022`, `C7=0.8160`)** |
| **`E14d_bma_bo`** | **`Grand7_AllHiRes` (`E12d,E13b,E13c,E13d,E14b,E14c,E14d`) Pure `ProbBMA_NoSW + BO` (`NormNLL=0.3404`)** | `—` | `0.8832` (`Norm 0.8867`) | `—` | `0.8851` | done (`Oracle=92.57%`, `ShV2_BO=0.8837`, `1/14736` fold-align flip) |
| **`E14d_stack_bo`** | **`Grand7_AllHiRes_LR_C002_WinLap_StackerV2 + BO` (`WinLap`, no `bg_r_med`, `ShV2_BO=0.8840`)** | `—` | **`0.8856`** (`Norm 0.8883`) | `—` | `0.8866` | done (`NormNLL=0.33624`, `JointNLL=0.34242`) |
| **`E15a_d4d8_bma`** | **`Grand7 D4+D8 Diagonal TTA` (`5/5` hit `alpha=0.35`) Pure `ProbBMA_NoSW + BO` (`NormNLL=0.3399`)** | `—` | `0.8839` (`Norm 0.8874`) | `—` | **`0.8855`** | **done (NEW PURE ZERO-EXTRA-PARAM RECORD `+0.0004`!)** |
| **`E15a_d4d8_stk`** | **`Grand7 D4+D8 StackerV2 + BO` (`ShNLL -0.00121`, `JointNLL 0.34178`, `70` test diffs vs `0.8866`)** | `—` | `0.8842` (`Norm 0.8876`) | `—` | **`0.8876`** | **done (NEW ALL-TIME RECORD LB `0.8876` `+0.0010`! LOWEST `NormNLL=0.33616`!)** |
| **`E15a_grandmeta`** | **`Grand7 D4+D8 GrandMeta` (`EmbMeta beta=0.0` & `Graph k=20` strictly gated -> identical to `D4+D8 StackerV2`)** | `—` | `0.8842` (`Norm 0.8876`) | `—` | `0.8876` | done (`NormNLL=0.33616`, `JointNLL=0.34178`) |
| **`E14e`** | **`vit_pe_core_large_patch14_336.fb` (`316M`, `@336`) `v7.3` Student (`L4`, `E15a` Teacher, Class-Balanced PL, `Soup 4/5`)** | **`0.8799 ± 0.0062`** | `0.8798` (`Norm 0.8820`) | `—` | **`0.8877`** | **done (NEW #1 SINGLE EVER! `NormNLL=0.35061`, `NonGRB=0.8992`)** |
| **`E14e_bma_bo`** | **`Core6_Top` (`E12d,E13d,E14b..E14e`) Pure `ProbBMA_NoSW + BO` (`E14e=25.2%`, `NormNLL=0.33835`, `D4`-only!)** | `—` | `0.8833` (`Norm 0.8864`) | `—` | **`0.8865`** | **done (NEW PURE ZERO-EXTRA-PARAM RECORD `+0.0010`! `ShV2_BO=0.88462`)** |
| **`E14e_stack_bo`** | **`Core6_Top__LR_C003_WinLap_StackerV2 + BO` (`NormNLL=0.33373`, `JointNLL=0.33966`, `D4`-only!)** | `—` | `0.8829` (`Norm 0.8867`) | `—` | **`0.8881`** | **done (NEW ALL-TIME RECORD LB `0.8881`! ALL-TIME LOWEST `NormNLL=0.33373`!)** |
| **`E15b_bma_bo`** | **`Pure5_V7_Elite` Full 8v `D_8` Pure `ProbBMA_NoSW + BO` (`Oracle=91.79%`, `104` diffs vs `0.8887`)** | `—` | `0.8837` (`Norm 0.8860`) | `—` | **`0.8868`** | **done (NEW PURE ZERO-EXTRA-PARAM RECORD `+0.0003`! `JointNLL=0.34357`)** |
| **`E15b_grand8_stk`** | **`Grand8_AllHiRes` Full 8v `D_8` `LR_C003_a30 StackerV2 + BO` (`Oracle=92.54%`)** | `—` | `0.8828` (`Norm 0.8858`) | `—` | **`0.8879`** | done (`NormNLL=0.33416`, `JointNLL=0.33953`, `+0.0003` vs `E15a`) |
| **`E15b_core6_stk`** | **`Core6_Top` Full 8v `D_8` (`24v`) `MultiC123_a35 StackerV2 + BO` (`4/5` wins, `#1` bootstrap!)** | `—` | `0.8827` (**`Norm 0.8867`**) | `—` | **`0.8887`** | **done (NEW ALL-TIME TEAM RECORD LB `0.8887`! `JointNLL=0.33944`, `BO_ShV2=0.88467`!)** |

#### `E15b` Breakthrough Autopsy & `E16` Final Selection Forensics (`0.8887` LB, `Dec 6`)
- **Why `E15b_Core6_Top` Jumped `+0.0006` on LB (`0.8881 -> 0.8887`) & Explained the Cell-3/4 NLL Paradox**: Adding Full 8-view `D_8` improved all `6/6` models (`Prob8v > LogP8v` 6/6) and pushed `E14e`'s Test `NormNLL` below `0.350` for the first time (`70/30 fixed = 0.34856`, `halfA==halfB = 99.01%..99.33%`). Local array inspection explained why Cell 4 reported `E14e NormNLL 0.34925` vs `0.34856`: in Nested CV, per-fold `fold_alphas` (`[0.40, 0.35, 0.30, 0.20, 0.30]`) chased noise on Fold 0/3 (`0.38805` vs `0.38678`), whereas Test inference uses the smooth uniform `mean_alpha = 0.31` — directly explaining why `E15b` gained `+0.0006` on Public LB even when OOF `NormNLL` looked `+0.00045` higher than `E14e_D4`! Moreover `Core6_Top` (`0.8887`) beat `Grand8_AllHiRes` (`0.8879`) cleanly despite identical `NormNLL` (`0.33418` vs `0.33416`) because `Core6` excludes the older `v6.1` duplicates (`E13b`/`E13c`), matching `ADVICE 06/12` (*"together we see, as long as you are not like me"*).
- **Real-Array `E16` Pre-Check (500× Bootstrap on Normal-Noise Clean & `ShiftedVal_v2`)**:
  - `Core6_Stk (0.8887)` leads all standalone pools in `BO_Norm` bootstrap (`0.88682 ± 0.00565`, beating `Grand8_Stk 0.88579` on `81.8%` of draws and `Pure5_Stk 0.88643` on `63.2%`).
  - **Multi-Pool Consensus StackerV2** (`50% Core6_Stk + 25% Pure5_Stk + 25% Grand8_Stk`) cuts `NormNLL` to **`0.33390`**, `ShNLL` to **`0.34429`**, and `JointNLL` to **`0.33910`** (beating `Core6_Stk` on **`89.4%` of bootstrap draws** and lifting **`BO_ShV2` to an all-time high `0.88525`** with only `20/14,736` test diffs vs `0.8887`). Meanwhile unsubmitted `Core6_Top__LR_C003_a30` hits `JointNLL=0.33927`, and `Core6_BMA`/`Grand8_BMA` (`JointNLL 0.34284 / 0.34280`) beat `Pure5_BMA` (`0.34357`) on `JointNLL` while offering `100–111` orthogonal test predictions vs `0.8887` as our Private-LB Zero-Extra-Param insurance!

#### `E14e` Breakthrough Autopsy & `E15b` Data-Driven Upgrades (`0.8881` LB, `Dec 5`)
- **Why `E14e` (`Meta PE-Core-Large @336`) Delivered `+0.0034` Solo & Broke the `0.888` Barrier**: Training a brand-new 6th vision-language corpus (`PE-Core-Large`, `316M`, RoPE + 8-head `attn_pool`) with `v7.3` (`pl_ratio=1.0`, `pl_conf_gamma=0.50`, Class-Balanced PL `C0 1.000x`, `E15a 0.8876 D4+D8` Teacher) broke the test echo chamber (`H(Test)=0.4011` matching `H(OOF)=0.4037`), cutting solo `NormNLL` to **`0.35061`** (`-0.00638` better than every single model before it!) and lifting `Core6_Top` `NormNLL` to **`0.33373` / `JointNLL 0.33966`** using **`D4` (`16v`) alone**. Notice `Core6_Top` beat `Grand8` on `JointNLL` (`0.33966` vs `0.34013`) because dropping the older `@336` `v6.1` pair (`E13b`/`E13c`) gives `E14e` `25.2%` BMA weight without diluting calibration.
- **3 Empirical Design Rules Found on Real `E15a+E14e` Arrays Driving `31_E15b`**:
  1. **Linear `prob`-Space `D4+D8` Beats `logprob`**: On all `5/5` extracted models, `prob` fusion outperformed `logprob` by `-0.0005` to `-0.0014` `NormNLL`/`JointNLL` (`Core6_Top` `JointNLL 0.35005` vs `0.35052`).
  2. **Symmetric `Clean NormNLL` `alpha_d8` Selection + Full `8v` `D_8`**: Choosing `alpha_d8 in [0.00..0.55]` on `Clean NormNLL` avoids `1v` vs `16v` `ShiftedVal_v2` bias (`E12d=0.44, E14b=0.42, E14c=0.36, E14d=0.26, E13d=0.14` in `prob` space), and completing `halfB` (`45f/135/225f/315`) on top of `E15a`'s cached `halfA` yields all **8 diagonal orientations (`24v D4+D8`)** with zero redundant compute (`Core6_Top` `JointNLL` already drops **`0.33966 -> 0.33879`** locally before adding `E14e`'s `D_8`!).
  3. **`2-Stream Fused` (`Full_D4D8 + TidalSafe_D4D8`) Beats `3-Stream`**: Keeping 2 fused streams (`JointNLL 0.35005`) beats splitting `D_8` into a noisy 3rd stream (`0.35046`).

#### `E15a` Breakthrough Autopsy (`0.8876` LB, `+0.0010` Zero-Retraining Jump, `Dec 5`)
- **Why `D_8` Diagonal TTA Broke Through Our `0.8866` Ceiling (`+0.0010` LB!)**: Every single extracted model (`E12d`, `E13d`, `E14b`, `E14c`, `E14d`) gained massively on `JointNLL` (`-0.00357` to `-0.00669`) and **maxed out the `alpha_d8 = 0.35` ceiling on ALL `25/25` folds**! Because `D_4` (`0°/90°/180°/270°`) keeps square ViT patches (`14×14`/`16×16`) and ConvNeXt kernels axis-aligned, adding `45°/135°f/225°/315°f` rotations (`BORDER_REFLECT_101`) breaks orientation aliasing along tilted galaxy spiral arms and bars — cutting `ShiftedVal_v2 NLL` by **`-0.00121`** (`0.34861 -> 0.34740`) and `JointNLL` by **`-0.00064`** (`0.34242 -> 0.34178`).
- **Massive Remaining Free Upside Unlocked for `E15b` (After `E14e` Finishes Overnight)**: (1) Lift `alpha_d8` cap from `0.35` to `0.60` (every model was pegged at `0.35`!); (2) Add the **4 missing diagonal views** (`45°+hflip`, `135°`, `225°+hflip`, `315°`) for the **full 8-view `D_8` diagonal group** (`24v D4+D8` total); (3) Extract `D_8` for **`E13b` (`16.9%` Grand7 weight!)**, **`E13c` (`8.7%` weight!)**, and brand-new **`E14e` (`Meta PE-Core-Large @336`)**, reusing 100% of `E15a`'s cached folds!
- **Why `Stage 2 EmbMeta` & `Stage 3 Graph` Were Gated Out**: `EmbMeta` (`10,624`-d) reached `0.87611 / 0.37156` solo and uniquely fixed `25` Stage-1 errors, but `E14d` cross-fold embedding cosine (`0.32–0.75`) and `E12d` (`0.66`) introduced fold-basis drift (vs `0.97` on `E13d` & `0.87–0.92` on `E14b/E14c`), so the strict Nested-CV gate gave `beta=0.0`. `Transductive Graph` (`k=20, gam=12, a=0.10, st=1`) gained `+0.00029 NormWF1` & `-0.00003 NormNLL` (just below the `0.00005` NLL gate) — worth re-testing on strictly aligned embeddings (`E13d+E14b+E14c+E14e`) in `E15b`.

#### `E14d` Post-Run & 7-Model Plateau Forensic Autopsy (`Dec 4`)
- **Why `E14d_stack_bo` (`0.8866` LB) Is Much Stronger Than `0.8865` (`+0.0001` LB Only Masks `-0.00431` `NormNLL`)**: `E14d_StackerV2` (`WinLap`, zero `bg_r_med`) slashed **`NormNLL` from `0.34055 -> 0.33624` (`JointNLL = 0.34242`)** and lifted `ShV2_BO` from `0.8807 -> 0.8840` (`+0.0033`) & Clean BO `0.8830 -> 0.8856` (`+0.0026`), providing a far safer `60%` Private-LB margin while changing `115/14,736` (`0.78%`) test predictions vs `E14a_stack`. Meanwhile `E14d` standalone (`0.8823` Clean / `0.8867` Norm / `0.8022` `Hard4` `#1` solo) scored `0.8820` LB because `Opt-MS16` weighted `66.7%` crops (`[0.333, 0.468, 0.199]`) + WSD patience stopped 4 folds at Ep `17–21` + raw `argmax` predicted `C0` at only `3.39%` (recovered by BO).
- **Resolved Meta-Engineering Hypotheses in Cell 5**: (1) `fold_merging_audit` proved per-fold Test-Entropy Alignment (`t_test_ent_align = [0.986..1.018]`) flips only **`1/14,736`** test rows while `Power-Mean (gamma=0.5)` and `LogProb-Mean` only over-sharpen `H(Test)` below `H(OOF)`; (2) `LR_C002_WinLap_Marg` (`JointNLL=0.34268`) and `Hybrid_LR_HGB_d2` (`0.34329`) were cleanly rejected by the `JointNLL` gate vs pure `LR_C002_WinLap` (`0.34242`).
- **Why Macro Gains Slowed Near `0.887` (Exact Local Forensic Diagnosis)**:
  1. **`ALL-7-WRONG` Bayes / Label-Noise Ceiling (`65.4%`)**: Across `n=3,995` clean rows, `Grand7` reaches `Oracle = 92.57%` (`0.92344` W-F1); out of `454` `Mean-7` errors, **`297` (`65.4%`) are wrong across ALL 7 models** with `mean max_p = 0.801` (`57.9% > 0.80`, `31.3% > 0.90`, `38.4%` with `p_true < 0.05`, e.g. `6->5: 54`, `0->7: 46`, `5->6: 39`, `0->3: 22` w/ `21` ALL-7-wrong) — matching Galaxy Zoo crowdsourced label ambiguity/noise.
  2. **4-Generation Self-Distillation Test Echo Chamber**: Pairwise disagreement sits at **`4.03%–5.86%` on OOF**, but shrinks by ~half to **`2.02%–3.86%` on TEST** (`E14d` vs `E13b` `3.88%` OOF vs **`2.02%` Test**; `E14b` vs `E12d` `4.03% -> 2.04%`; `E14c` vs `E13c` `4.08% -> 2.67%`), proving repeated test-set pseudo-labeling has correlated the `Grand7` test errors.
  3. **PL Starvation on Hard Classes (`pl_conf_gamma=1.5`)**: On test images, `E14d`'s PL confidence curve weighted `C0` (`mean max_p=0.7520`) at **`0.776x`** (`-22.4%`), `C7` at **`0.882x`**, and `C6` at **`0.923x`**, while boosting `{C1, C2, C3, C8, C9}` (`1.04x–1.08x`).
  4. **Unexplained OOD Test Blur (`lap < 6.06`)**: `27.86%` (`4,106/14,736`) of test falls below Train-Norm `p1` (`log1p(lap) = 6.06`), with `11.77%` (`1,735`) below `5.50` (`disagree = 8.47%`).

#### `E14c` Post-Run & Local 8-Model Forensic Audit (`Dec 4`)
- **Public LB vs CV Variance (`E14a 0.8865` vs `E14b 0.8859` / `E14c 0.8857`)**: Full audit on downloaded `oof/test` tensors proved `E14a_stack_bo` had a `+0.0035` Public-LB variance bump (`CV 0.8830 -> LB 0.8865`), whereas all `E14b/E14c` runs track CV within `-0.0001..+0.0012` (`92` test diffs between `E14a` and `E14b_stack` = ~3–4 Public LB images).
- **Why `E14c` Hit `0.8809` Solo & Triggered `Core5_NoE13c`**: Pure SSL ViT-L @384 (`lr=6.5e-5` on T4 `bs=8×8`) stopped at `train_loss = 0.405` (`E14b = 0.351`) with `Soup` on only `1/5` folds (`ShV2 = 0.8712`), yet scored **`#1` solo `NormNLL = 0.3570`** and **`C6 = 0.8128`**. That Clean `NormNLL` caused `E14c` Cell 5 to pick `Core5_NoE13c` (dropping `E13c 0.8811`), whereas unsubmitted **`Pure4_DINOv3`** (`E14b+E13b+E14c+E13d`) achieved `Clean 0.8843 / ShV2 0.8840` (`0.88495 / 0.88728` with `HGB depth=2`).
- **Measured Covariate Extrapolation & Pool Size (`4 -> 8`)**: In `Stacker_C002`, raw `bg_r_med` (`-1.93σ` test min) only flipped `4–8` test predictions, while **`log1p(lap)` extrapolates `-3.58σ`** (`train p1=6.08` vs `test p1=4.48`) — both are cleanly resolved in `28_E14d` (`drop bg_r_med`, winsorize `log1p(lap)` to train `[p5, p95]`, rank pools by `0.5*NormNLL + 0.5*ShNLL`). Meanwhile adding `@256–@288` models (`E12b`, `E11d`) got only `0.04%–0.05%` BMA weight (zero gain), while **`E13b` (`EVA-02-L @336`)** still receives `28.8%–34.8%` weight across every pool — directly motivating **`E14d` (`EVA-02-L @ Native 448×448`)**.

#### `E13a` Decision-Theory Breakthrough (`0.8811` `#3` Podium!) & Parallel `E13b` + `E13c` (`v6.1 @336`) Design
- **`E13a` Kaggle A/B/C Verdict (`+0.0018` Jump in 20 Seconds, Zero Retraining)**:
  - `E13a_Swap_4L_static_bayes_opt` (`0.8801` Clean / `0.8831` Norm / `0.8755` `ShV2`, `5/5` folds `12:1`) surged from `0.8793` to **`0.8811`** (changing only `88/14,736` predictions, recovering `Class 0: 519 -> 575`, `3.52% -> 3.90%`).
  - `E13a_Swap_4L_grb_bayes_opt` jumped `+0.0020` over `E13a_Swap_4L_grb_argmax` (`0.8787 -> 0.8807`), confirming Zero-Param Bayes-Optimal W-F1 works across both pools, while `Swap_4L_static` decisively beat `Swap_4L_grb` both with `argmax` (`0.8793 > 0.8787`) and `BO` (`0.8811 > 0.8807`), guided 100% by `NormNLL` (`0.3486 < 0.3495`).
- **Why Parallel `E13b` + `E13c` from Clean Gen-5 (`100% Pure Swap_4L_static`)**: Training both independently from `Swap_4L_static` avoids teacher-cloning collapse between `EVA-02-L @336` and `DINOv2-L @336`, halves wall-clock time, and lets Cell 5 auto-detect when the sibling completes on Drive to build **`Swap4_v6_Trio` (`E12d@384 + E13b@336 + E13c@336 + E11d@256`) + `BO d=1.0`**.
- **Complete Validation of `v6` Recipe**: `E12d` beat its `256px` `v5` predecessor `E11a` by `+0.0095` Clean OOF, `+0.0188` `NormNLL` (`0.3761 -> 0.3573`), `+0.0149` `ShV2`, and **`+0.0020` Public LB (`0.8752 -> 0.8772`)**, absorbing **`56.7%`** of ensemble weight (`E11a` dropped to `0.02%`) and pushing solo `GRB=0.8541` higher than the entire `E12a` quartet (`0.8534`).
- **4 Quantitative Signals Guiding `E13a`–`E13d` (`v6.1` + Decision Theory)**:
  1. **Top-3 NLL EMA Soup Worked (`4/5` Folds Adopted)**: Averaging the Top-3 BFGS/NLL checkpoints improved `JointNLL` on Folds `0, 2, 3, 4` (`0.3381 -> 0.3343` on Fold 4!), while Fold 1's strict validation gate cleanly kept Top-1.
  2. **Why `Swap_4L_static (0.8793)` Beat `Core_5L_grb_perclass (0.8784)`**: Once `E12d` itself excelled on `GRB` (`0.8541`), fitting `50` Per-Class `W` parameters slightly overfit Clean OOF (`0.8779`) and slipped on `Shifted_v2` (`0.8717` vs **`0.8728`** for 4-weight `Swap_4L_static`) — also `Swap_4L_grb` (`Clean=0.8786`, `Norm=0.8817`, `ShV2=0.8727`, `4`+`4` weights) has NOT been submitted yet and is tested in **`E13a`**!
  3. **`3/5` Folds Peaked at Final Epoch `16/16`**: Training loss was still dropping smoothly (`0.359 -> 0.325` at Ep 16), confirming **`18–20` epochs** + `pl_ratio = 2.0` + **Greedy Top-4 EMA Soup** still has headroom in **`E13b`–`E13d`**.
  4. **Zero-Param Bayes-Optimal Weighted-F1 Lifted Both Pure Pools on `5/5` Folds**: On calibrated `Swap_4L_static`, Bayes-Optimal W-F1 raised Clean OOF `0.8770 -> 0.8801` and Normal-Noise `0.8797 -> 0.8831` (`Class 0: 0.5278 -> 0.5497`, modifying `88/14,736` test rows), and on `Swap_4L_grb` raised Clean `0.8786 -> 0.8802` and Norm `0.8817 -> 0.8842` (`5/5` folds, `98` test diffs) — tested cleanly A/B/C in **`E13a`** right now!
  5. **Only 1/4 Ensemble Pillars Uses `v6`**: Re-running `E11b` (`@336`, `E13b`), `E11c` (`@336`, `E13c`), and `SwinV2-L`/`SigLIP` (`@384`, `E13d`) from the **Gen-5 Teacher (`0.3478` NLL)** with `v6.1` upgrades all 4 ensemble pillars cleanly into `0.883+` territory!

#### `E11b` Forensics & `L4 Fast Engine v3/v4` Validation (`0.8769` `#4/149`, Nov 30)
- **Balanced 2-Family Large Synergy (`44.2% CNN-CLIP + 48.9% ViT-MIM38M -> 0.8769` LB)**: `E11b` dominated Clean/Sharp/Non-GRB (`0.8936`, `Class 0 = 0.5619`, `Class 4 = 0.8440`, `Class 7 = 0.8057`, `Class 9 = 0.9604`, `NormNLL = 0.3707`) and fixed **`133` `E11a` errors**, while `E11a` led smooth `[398, 712)` (`0.8646` vs `0.8625`) and fixed `89` `E11b` errors. Together in `Static6` they gained **`+0.0017` over `E11a` and `+0.0021` over `E11b`** (`NormNLL 0.3586`, `GRB 0.8554`, `Oracle 92.69%`, `Static6 > Gated2-6` on both `NormNLL` & LB!).
- **Proof of Mathematical Parity of Ludovico's `L4 Fast Engine v3`**: Folds 0–2 (`legacy grad_ckpt=24/24`, `391s/ep`) scored `0.8718 / 0.8745 / 0.8815`; Folds 3–4 (`L4 Fast Engine v3`, `grad_ckpt=0 + torch.compile`, `198s/ep`) scored `0.8717 / 0.8729` — achieving our lowest-ever cross-fold std (`0.0037`) while nearly doubling training speed!
- **Key Strategic Signal for Overnight Parallel Pair (`E11c` + `E11d`)**: (1) **`E08` (`SwinV2`) is the ONLY legacy Base model that retained real weight (`5.8%`)** alongside `E11a` + `E11b` (vs `E06 1.1%`, `E07 0%`, `E09 0%`), directly justifying **`E11d` (`SwinV2-Large @256`, `197M`, eager + selective/0 ckpt + BF16 super-batch TTA)**; (2) **`E11c` (`DINOv2-Large reg4 @252`, `304M`, Meta `LVD-142M` pure self-supervised)** introduces a 4th completely independent pretraining corpus & register-token ViT architecture; (3) both distill from our now-balanced **Gen-3 Teacher (`50/50 Static6 + Gated2-6`, `NormNLL = 0.3586`)** to prevent single-model confirmation bias!

#### `E11a` Breakthrough Forensics (`0.8752` Single / `0.8757` Ensemble `#5/142`, Nov 30)
- **Single-Model Revolution**: `ConvNeXt-Large CLIP LAION-2B @256` (`200.1M`) trained with full `14,731` calibrated `E10` Soft PLs + `domain_shift_v5` + 2-Stage 13-Depth `LLRD` **beat our entire previous 4-model `E10` ensemble (`0.8721`) by `+0.0031` all by itself (`0.8752` LB)**, slashing single-model `NormNLL` from `0.4348` down to **`0.37605`** (`-0.0587`!), lifting Ultra-Blurry `[0, 398)` to **`0.8743`**, and lifting `VSmooth < 712` in `Static5` to **`0.8689`** (`+0.0166`, eliminating the sharp/smooth error gap: `12.48%` vs `12.62%`!). 9 of 10 classes jumped (`Class 0 +0.0346`, `Class 7 +0.0164`, `Class 1 +0.0085`, `Class 5 +0.0076`).
- **Four Actionable Discoveries Powering `E11b`**:
  1. **Ensemble Weight Imbalance (`75%` on `E11a`)**: `E11a` is so much stronger than our 4 `Base` models that `Static5` put `75%` weight on `E11a` alone (limiting blend lift to `+0.0005`), even though `E09` (`EVA-02-Base`) still uniquely fixed `146` `E11a` errors! Pairing `E11a` with an orthogonal **`304M` `EVA-02-Large MIM-38M` ViT Student (`E11b`)** distilled from our **Gen-2 Teacher (`50/50 Static5+Gated2-5` = `0.8708` Clean / `0.8717` Norm / `0.3717` NormNLL)** unlocks balanced `~45%/45%` Large CNN+ViT ensembling!
  2. **Over-Regularized / Under-Trained (`ADVICE 01/12` Regularisation)**: `4/5` `E11a` folds peaked at Ep `11–12/12` (still improving!) with only `5.09 GB` PeakVRAM -> `E11b` eases `drop_path=0.25`, `drop_rate=0.0`, `wd=0.03`, `ls=0.03`, `RandomErasing=0.10`, and runs **`14` Stage-2 epochs**.
  3. **Center-Galaxy Confirmation (`AIRLab Official 762918`) & Residual `GRB` Gap (`+4.0%`)**: Host explicitly confirmed labels ALWAYS belong to the **center galaxy** -> `domain_shift_v5b` tightens `translate=0.03` & crop jitter `0.12` while boosting `GRB`-biased `ChannelPerm` to `p=0.25` (remaining error rate `GRB 15.16%` vs `Non-GRB 11.17%`).
  4. **Learned Multi-Scale Fusion**: On `E11a`, `Full-8v` (`0.8639` Clean / `0.8417` GRB) beat hardcoded `[0.60,0.20,0.20]` `12v MS` (`0.8621` / `0.8344`), while Nested-CV preferred `[0.63, 0.06, 0.31]` (`full` + tight `crop_200` on the center galaxy). `E11b` Cell 5 therefore learns Nested-CV scale weights automatically for both `E11a` & `E11b`!

#### `E09` & Pre-`E10` Deep Forensic Audit (`ADVICE 28/11` & `ADVICE 29/11`)
- **`E09` Validated Clean ViT Hypothesis Standalone, While Revealing New Ceiling (`0.8713` LB, `#6 / 111` on Nov 28)**:
  - Removing `MixUp` + `domain_shift_v4` jumped `EVA-02-Base @336` by **`+0.0086` LB** (`0.8533 -> 0.8619`), taking **`#1` single on the hardest defocused test quartile `lap [0, 398)` at `0.8824` (`+0.0589` vs `E05`!)**, `#1` on `lap [1342, 2255)` (`0.8743`), and `Class 9 = 0.9545`.
  - Pure modern **`E09_ens4` (`0.32*E06 + 0.15*E07_tta + 0.26*E08 + 0.27*E09`) hit `0.8713` LB** (`#6 / 111`, only `-0.0038` from `#1` `0.8751`, `Oracle = 91.36%`, `9,553/14,736` unanimous `>= 0.90`), again outperforming 5-model `E09_ens5` (`0.8709` LB) where `E03` absorbed `32%` weight and hurt `NormNoise`/`NormTPr`.
- **Five Quantified Forensic Discoveries Guiding `E09b` & `E10`**:
  1. **`ADVICE 28/11` (*Confident Mistakes*)**: Out of `522` Quartet Clean errors, **`146` (`28%`) are unanimous across all 4 modern families (`conf >= 0.85`, uniform `27–32` per fold)**, with **`Class 0` hitting `21.86%` (`40/183`)** and `75` samples where even frozen **DINOv2 Linear Probe** agrees with all 4 models *against* `train.csv` (`~1.88%–3.6%` suspected label noise / boundary ambiguity; `75` errors vs `train.csv` must be inspected blindly via `E09b` before using Clean OOF weighting!).
  2. **Extreme OOD Test Sub-Regimes (`0%` in Normal-Noise Clean Train)**: **`11.82%` (`1,742` imgs) of test has dark sky `bg_r_med < 28` (`0.00%` in train!)**, **`9.36%` (`1,379` imgs) has ultra-blur `lap < 200` (`0.00%` in train!)**, and **`40.61%` (`5,984` imgs) has `GRB/GBR/BGR` bright channel order** where Quartet mean confidence drops to **`0.8491`** (`18.87%` below `0.70`, `Pred C7 = 21.81%`).
  3. **Known Train-Noise Class-Prior Bias + Real Test Prior Shift (Bayes Math)**: Dropping the `734` high-speckle train images (`{2,3,5,6}`) proves `P_norm(y)/P_all(y)` shifts up **`{0,1,4,7,8,9}` by `+22.5%`**, and de-biased Saerens EM reveals test prior grows further on `Class 4` & `Class 7` (`Pred 15.49%` vs `11.14%` raw) while shrinking `Class 3`/`Class 6`. Applying **De-Biased Bayes Prior Shift (`alpha = 0.50`)** lifts `NormNoise` `+0.0013` (`0.8649 -> 0.8663`) & `EM-TestPrior` `+0.0054`!
  4. **2-Regime Sharpness-Gated Routing (`lap < 712` vs `>= 712`)**: Strictly inside Nested 5-Fold CV, routing `E06`/`E08`/`E09` heavier on smooth (`[0.42, 0.04, 0.26, 0.28]`) and `E07_tta` (`@384`) on sharp (`[0.20, 0.30, 0.26, 0.24]`) lifts Static Quartet `0.8652 -> 0.8661` Clean / `0.8641 -> 0.8651` Norm.
  5. **`ADVICE 29/11` (*Image Size*)**: Train off-center/diffuse galaxies (`centroid_dist > 15` = `0.8467`, `center64_energy < 0.25` = `0.8277`) plus `E07 @384` underperforming on `lap < 712` motivate `E09b`'s 2D Radial FFT spectrum & zero-retraining Multi-Scale Center-Crop (`full_256 + crop_224/200/176`) OOF probe on `E06`/`E08`/`E09`.

#### `E08` LB Breakthrough & Pure Modern Triad Validation (`0.8709` Public LB)
- **Why Pure Modern `E08_ens3` (`0.8709` LB) Beat 5-Arch `E08_ens5` (`0.8699` LB)**:
  - `E08` (`SwinV2-B @256 v4`) delivered exact orthogonal complementarity: `+0.0074` TTA-8 lift (`0.8482 -> 0.8556`), **`#1` single on blurry-mid test regime `lap [398,712)` (`0.8498`)**, strong **`Class 0 = 0.5067 (+0.0290)`** and **`Class 6 = 0.8004 (+0.0207)`**, and fixed `152` `E06` errors / `131` `E07_tta` errors (`E08 vs E06` Test agree `93.32%`).
  - Combining only the three modern `domain_shift_v3/v4` models (`0.41*E06 + 0.25*E07_tta + 0.34*E08`) broke **`0.87`** cleanly (**`0.8709` LB**, `Oracle = 90.56%`, `9,495/14,736` unanimous test predictions `>= 0.90`). Conversely, adding legacy `domain_shift_v2` `E03+E05` in `E08_ens5` looked better on Clean CV (`0.8661` vs `0.8646`) only because `Clean-CV NLL` shifted **`50%` weight back onto `E03 (0.30) + E05 (0.20)`**, diluting `E06+E07_tta+E08` from `100%` to `50%` and dropping LB `-0.0010`.
- **Two Remaining Gaps Defining `E09` (`EVA-02-Base @336 v4` Without `MixUp`)**:
  - On the hardest `25%` defocused test quartile **`lap [0, 398)`**, `E08` scored `0.7431` while legacy `v2` **`E05` (`0.8235`)** and `E06` (`0.8137`) still lead — and `E06`/`E07_tta` (`0.8421`/`0.8496`) cover `Class 4` where `E08` dipped (`0.7928`). Upgrading `EVA-02-Base @336` onto **`domain_shift_v4` (`RandomDownscaleBlur p=0.30`), ZERO `MixUp`, `25` epochs, `LLRD=0.80`, eager NCHW** gives a **Pure Modern 4-Family Quartet (`E06 + E07_tta + E08 + E09`)** before `E10–E11` Semi-Supervised Soft Pseudo-Labeling.

#### `E07b` LB Audit & Sharpness-Mirror Breakthrough (`ADVICE 27/11` Proof)
- **Why `E06` (`0.8672` LB) Crushed `E07` (`0.8574` LB) — `48×` Smoothness Domain Shift**: Real test `laplacian_var` quartiles are `25% = 398`, `50% = 712`, `75% = 1,342`. In Norm-noise Clean Train (`n=3,261`), **`lap [0, 398)` is `25.0%` of Test (`3,688` imgs) vs only `0.5%` (`17` imgs) of Train (`48.01×` ratio!)**, and combined `VerySmooth (<712)` is **`50.0%` of Test** vs **`18.2%` (`729` imgs) of Clean Train**:
  - `lap [398, 712)` (`n=712`, 25% of test): **`E06 = 0.8483`** > `E03 = 0.8436` > `E05 = 0.8300` > `E07_tt = 0.8250` > `E07_nt = 0.8209` (`E06` leads `E07` by **`+0.0233–0.0274`**!).
  - `lap [0, 398)` (`n=17`, 25% of test): **`E05 (MIM+CLIP) = 0.8235`** & **`E06 (FCMAE+GRN) = 0.8137`** beat `E07_nt = 0.7948`, `E07_tt = 0.7542`, `E03 = 0.6660`.
  - `Shifted OOF (VerySmooth <712)`: **`E06 = 0.8332`** > `E05 = 0.8240` > `E03 = 0.8198` > **`E07 = 0.8061`** (`+0.0271` gap). On sharper `lap [712, 1342)`, `E07_tt` leads (`0.8609`), showing `39M` supervised `CAFormer-S36` upscaled `1.5×` to `@384` relies on sharp high-frequency edges whereas `~88M` self-supervised `FCMAE+GRN` / `MIM+CLIP` preserve low-frequency structure under heavy blur.
- **100% Single-Model Rank Alignment (`NormTPr`) & Exact Cause of `E07b_ens4` (`0.8674` vs `0.8690`)**: Reweighting Normal-noise Clean W-F1 by Test class priors (**`NormTPr`**) ranks all 4 single models identically to Public LB (`Pearson r = +0.8330` across all 10 submissions): **`E06 (0.8562 -> 0.8672) > E03 (0.8536 -> 0.8619) > E07_nt (0.8506 -> 0.8574) > E05 (0.8475 -> 0.8533)`**. Meanwhile `E07_tta` had zero bugs (`94.82%` test agreement with `E06` vs `94.37%` for `E07_nt`), but `DeterministicShiftedTransform` (`ShiftedVal`) was still a **`domain_shift_v2` mirror** (`0%` ChannelPerm, `10%` blur, `15%` noise). Minimizing Smooth-NLL on `0.5*NormNoise + 0.5*old_ShiftedVal` therefore rewarded `E03` (`26% -> 36%`) and `E07_tta` (`9% -> 24%`) while **halving `E06` (`40% -> 20%`)** — directly confirming **`ADVICE 27/11`** (*"Make me unfair, and I lie on command"*). (`E07b_ens2` vs `E07_ens2` differed on only `143/14,736` rows = `0.97%`, `0.8678` vs `0.8683`, as `E06` share shifted `53.5% -> 49%`.)

#### `E07`, `E07_tta` Audit & Nov 27 Leaderboard Takeaways (`#2 / 79` Teams, `0.8690` LB)
- **Live Kaggle Leaderboard (`2026-11-27 09:58 CET`, 79 teams)**: `#1 The purrceptron 0.8731 [28, 4 members]`, **`#2 TheRegressors 0.8690 [11, 3 avatars!]`**, `#3 SilkNode 0.8671 [34]`, `#4 Tired Neurons 0.8665 [17]`, `#5 Epoch-i ma buoni 0.8665 [14]`, `#6 FeetForward 0.8665 [12]`. Gap to `#1` is down to **`-0.0041`**. *(URGENT: only Gabriele, Ludovico, and Daria appear on Kaggle — `Luca Lorusso` must join team & submit >=1 entry!)*
- **`E07` Resolved the `{5, 6}` Morphological Ceiling**: `CAFormer-S36 @384` (Depthwise SepConv + Self-Attention) lifted `Class 5 = 0.8230 (+0.0277 vs E06)` and `Class 6 = 0.7956 (+0.0159)`, taking the pure-`v3` `E06+E07` blend past `E06` (`0.8683`) and lifting the 4-model blend to **`0.8690` (`#2`, `4M Oracle = 91.51%`)**.
- **Critical `E07_notta` vs `E07_tta` Catch (Zero Retraining Unlocked `0.8647` Clean / `0.3962` NLL)**: Cell 5 chose `notta` (`0.8557`) over `tta` (`0.8537`) solely due to an extreme high-noise fluke (`n=734`, `0.13%` of test: `0.8781 -> 0.8545`). On **`Normal-noise` (`n=3,261`, `99.87%` of test)** and calibration (`NLL`), **`E07_tta` decisively wins**: Norm-noise `0.8535` (vs `0.8507`, new #1 single!), Norm-Shifted `0.8427` (vs `0.8394`), Clean NLL `0.4309` (`-0.0296` vs `0.4605`!), `Class 4 = 0.8496 (+0.0177)`, lifting **Pure-`v3` `E06+E07_tta` -> `0.8628` Clean / `0.8624` Norm-noise** and **NLL-opt 4M -> `0.8647 ± 0.0075` Clean / `0.8605` Shifted / `0.3962` NLL** (`9,500` unanimous test consensus images at `96.76%` OOF accuracy). Both zero-retraining CSVs are saved in `06_submissions/`!

#### `E06` & Leaderboard Standings Takeaways (`#2 / 68` Teams, `0.8672` LB)
- **Live Kaggle Leaderboard Snapshot (`2026-11-26 19:20 CET`)**: `#1 The purrceptron 0.8723 [13]`, **`#2 TheRegressors 0.8672 [8]`**, `#3 Tired Neurons 0.8665 [17]`, `#4 FeetForward 0.8665 [6]`, `#5 BatchSize4 0.8654 [2]`, `#6 Epoch-i ma buoni 0.8640 [11]`. Gap to `#1` is only `0.0051`. *(Action item: Kaggle currently displays 3 avatars under `TheRegressors` — verify all 4 members are joined and have >=1 submission before Dec 8!)*
- **Why `domain_shift_v3` Delivered `+0.0136` Real Test Lift (`0.8536` OOF -> `0.8672` LB)**: `E06` beat `E03` on the normal-noise clean subset representing `99.87%` of test (`0.8533` vs `0.8512`), gained strongly on `Class 4 (+0.0564 -> 0.8421)` and `Class 7 (+0.0109 -> 0.7603)`, beat/tied `E03` on 4 of 5 folds (Fold 0 `+0.0077`, Fold 1 `+0.0006`, Fold 3 `+0.0069`, Fold 4 `-0.0008`, with only Fold 2 dipping `0.8346`), and showed near-ideal calibration (`T = 0.9976`), proving `RandomChannelPermutation + blur p=0.40 + soft noise p=0.25` aligns far closer to the real test distribution than `domain_shift_v2`.
- **Why `E06_ens3` (`0.8659` LB) Trailed `E06` Standalone (`0.8672` LB)**: `E06_ens3` gave **`70%` blend weight to older `domain_shift_v2` models (`0.32*E03 + 0.38*E05`, including `38%` to `E05` at `0.8533` LB!)** and only `30%` to `E06` (`0.8672` LB), partly because `E03` leads on the `734` extreme-noise train images (`0.8711` vs `0.8552`) that barely exist (`0.13%`) in test. **Lesson for `E07+`**: train `E07` (`CAFormer-S36 @384`) on **`domain_shift_v3`**, and evaluate both pure `v3` blends (`E06 + E07`) and **Normal-noise Clean + Shifted OOF** ensemble weighting!
- **L4 Fast Engine v2 Verified**: Folds 1–4 + Cells 5–6 finished in **`69.8 min` total (`17.4 min/fold`)** — **`3.3×` faster** than Fold 0 (`57.2m`), while `3-model strict consensus (p >= 0.90)` already yields **`9,445` test images at `96.41%` OOF accuracy** for `E08` Pseudo-Labeling!

#### `E05` & `E03+E05` Key Takeaways + New Forensic Insights for `E06`
- **Universal Cross-Architecture Gain**: Blending `E03` (local CNN `@256`) + `E05` (global MIM+CLIP ViT `@336`) via Nested-CV geometric log-prob (`0.69*E03 + 0.31*E05`) improved **all 10/10 classes** (`c0: +0.0369`, `c4: +0.0388`, `c7: +0.0203`, `c1: +0.0107`) and **all 5/5 folds**, cutting Clean OOF NLL `0.4187 -> 0.4085` and lifting Public LB `0.8619 -> 0.8635`. OOF agreement is `90.94%` (`89.49%` acc when agreeing) and 2-model Oracle accuracy is **`89.24%`** (`E05` uniquely fixes `133` errors made by `E03`).
- **Why `E05` Under-Fitted Standalone (`0.8432` OOF / `0.8533` LB)**: Stacked `MixUp(0.20, p=0.35)` + `LS=0.05` + `domain_shift_v2` + `LLRD(0.75)` over `20` epochs (`~990` optimizer steps with `grad_accum=2`) kept final `train_loss=0.73` (vs `E03`'s `0.56`) and inflated entropy (`0.6006` OOF / `0.6285` test; `T_opt=0.8725`). Notice temperature-calibrating `E05` (`T=0.87`) lifts Nested Shifted OOF further (`0.8539 -> 0.8557`).
- **Noise-Regime Asymmetry (Patch-14 ViT vs CNN)**: On `Normal-noise clean val` (`n=3,261`, representing **`99.87%`** of test images!), `E05=0.8464` nearly matches `E03=0.8512` (blend **`0.8616` = `+0.0103`!**). On `High-noise clean val` (`n=734`), pure `14×14` patch ViT drops `-0.0415` (`0.8296` vs `0.8711`) because fine-grained `14×14` non-overlapping patches lack convolutional early-stage denoising.
- **Two Newly Quantified Train-vs-Test Shifts (`domain_shift_v3`)**:
  1. **Test is `2.3×` Smoother Globally**: Clean train median `laplacian_var = 1,663` & `hotpixel_mean = 8.00` vs test median `laplacian_var = 712` & `hotpixel_mean = 5.77` (`25th` pct `398` vs `801`) — test images are broadly softer, not only the extreme `1,081` blurred subset.
  2. **Exact RGB Channel Permutations (`8×` More Frequent in Test)**: `bright_ch_order` in `{RBG, BRG}` occurs in `6.92% / 6.27%` of test vs only `0.85% / 0.78%` of clean train (`8.14×` / `8.04×` higher). Adding explicit `RandomChannelPermutation(p=0.15)` alongside `hue=0.50` fixes exact channel swaps (`RBG`, `BRG`, `BGR`) directly.
- **True Test Prior Shift & Pseudo-Label Readiness (`E08`)**: Both `E03` and `E05` independently agree on test class proportions (`92.75%` test agreement): noisy `{2,3,5,6}` drops from `61.10%` clean train to `~49.4%` test, while `{1,4,7,8,9}` increase `+32%–52%`. Strict consensus `E03 == E05 & P >= 0.90` covers `8,869` test images (`60.2%`) at `97.10%` OOF accuracy — ideal for a multi-model Teacher→Student semi-supervised round in `E08`.

#### `E04` Visual & Diagnostic Findings (`figures_E04/` Ready for Overleaf)
- **Clever-Hans Removal Visually Proven (`03_gradcam_e02a_vs_e03_color_shift.png`)**: On strongly cyan/magenta interacting twin galaxies (`test_02407`, `test_01047`, `test_05550`), `E02a` collapsed to `Class 0` (`0.47–0.64`) while `E03` locked directly onto the twin nuclei (`Class 1: Gemelli`, `0.97–0.98`). On pink barred spirals (`test_10750`, `test_09255`), `E02a` missed the bar (`Class 6`/`7`) while `E03` locked onto the central bar (`Class 5`, `0.97–0.98`). On `test_11839`, `E02a` drifted toward a neighboring edge object while `E03` isolated the core (`Class 2`, `0.97`).
- **Remaining Morphological Ceilings (`02_e03_high_conf_disagreements.png` & `04_gradcam_e03_hard_pairs.png`)**: `173` high-confidence OOF disagreements (`4.33%`; `{0: 49, 6: 40, 5: 27, 7: 24}`), dominated by `6<->5` (`106` errors: overexposed/subtle central bars), `0<->7` (`78` errors: small faint galaxies occupying ~60–90 px), and `6<->7` (`71` errors).
- **Out-of-Fold Fine-Tuned Latent Space (`05_e03_latent_tsne.png`)**: Cosine `5-NN` achieves `0.8356` W-F1 vs Linear Head `0.8549`; `{1, 2, 3, 4, 8, 9}` form crisp clusters while `{0, 5, 6, 7}` lie along a continuous morphological bridge — motivating `@336` higher resolution + global ViT attention (`EVA-02-Base` in `E05`).
- **Nested-CV Calibration (`01_calibration_nested_cv.png`)**: `T = 0.9762` (NLL `0.4190` vs `0.4187`); all class multiplier regularizations `reg=0.0..0.05` degraded `Shifted OOF` (`-0.0011` to `-0.0029`), confirming why single-model multipliers were rejected.

#### `E03` Key Takeaways & Domain-Shift Breakthrough (`+0.0318` Public LB!)
- **Massive Test Generalization Jump (`0.8301 -> 0.8619` LB, `+0.0318`)**: Breaking the ~25.6% color-shift barrier, ~7.4–10.1% smooth/blur shift, and `{2,3,5,6}` noise shortcut boosted **both** Clean OOF (`0.8441 -> 0.8549`, `+0.0108`, with lower fold std `0.0132 -> 0.0088`) and Shifted Val OOF (`0.8105 -> 0.8491`, **`+0.0386`**). Notice **Public LB (`0.8619`) now exceeds Clean OOF (`0.8549`)** because our clean validation set has 0% aliens and normal colors, whereas 8-view TTA + domain-shift robustness thrives on the cleaner test testbed once color/blur artifacts are neutralized.
- **9 of 10 Classes Improved (`E02a -> E03`)**: `c0: 0.4848 (+0.0114)`, `c1: 0.9079 (+0.0219)`, `c2: 0.9418 (+0.0072)`, `c3: 0.9417 (-0.0018)`, `c4: 0.7857 (+0.0109)`, `c5: 0.8108 (+0.0048)`, `c6: 0.7825 (+0.0214)`, `c7: 0.7494 (+0.0169)`, `c8: 0.9208 (+0.0098)`, `c9: 0.9565 (+0.0177)`.
- **8-View $D_4$ TTA Consistently Helps**: `+0.0047` on Clean OOF (`0.8503 -> 0.8549`) and `+0.0055` on Shifted OOF (`0.8436 -> 0.8491`). Keep `8-view D4 TTA` standard for all downstream models (`E04+`).
- **Live Test-Regime Stabilization**: On the 3,767 color-shifted test images, `E03` suppressed the spurious `Class 0` surge (`4.65% -> 2.92%`) and lifted `Class 6` recall (`4.46% -> 4.91%`), while keeping `Smooth/Blurred` (1,084 images) well balanced (`c0=3.60%`, `c6=11.72%`). Note `label_smoothing=0.05` deliberately raises mean probability entropy (`~0.29 -> ~0.41–0.50`), so any future **threshold/multiplier calibration or pseudo-labeling** should tune temperatures/thresholds directly on OOF probabilities.

#### `E01` → `E02a` vs `E02b` Key Takeaways
- **Perfect CV–LB Rank Consistency**: `E02a` beats `E01` and `E02b` on **both** Clean CV (`0.8441 > 0.8377` / `0.8395`) and Public LB (`0.8301 > 0.8289 > 0.8274`), confirming that our frozen `folds.csv` validation is trustworthy.
- **Uniform Weights Win (`E02a` > `E02b`)**: `1/dup_group_size` downweighting hurt both Clean CV (`-0.0046`) and Public LB (`-0.0027`, and `-0.0015` below raw `E01`), reducing per-class F1 on Classes `1, 3, 4, 5, 7`. Keep **clean train (`3,989` rows) with uniform weights (`E02a`)** for `E03+` and discard `dup_weighting`.
- **Why `+0.0064` Clean CV Only Gave `+0.0012` Public LB (CV–LB Gap `-0.0088 -> -0.0140`)**:
  - Without color/blur/noise augmentations or label smoothing, removing the 332 random-label aliens eliminated implicit label-noise regularization: `E02a` got sharper on clean training colors (`+0.0064` Clean CV), **but became slightly more brittle on the 25.6% color-shifted test images** (test color-shift entropy increased from `0.3567` in `E01` to **`0.3739`** in `E02a`), eroding ~`0.005` of the gain on Public LB.
  - Furthermore, `E02` ran for only 15 epochs with `label_smoothing = 0.0` (peaking at epochs 14–15) and single-view inference (no $D_4$ TTA).
- **Per-Class Clean F1 Progression (`E01` / `E02a` / `E02b`)**:
  - `0`: `0.4955` / `0.4734` / `0.4793` | `1`: `0.8696` / `0.8860` / `0.8683` | `2`: `0.9375` / `0.9346` / `0.9371` | `3`: `0.9322` / `0.9435` / `0.9312` | `4`: `0.7477` / `0.7748` / `0.7547`
  - `5`: `0.7906` / `0.8060` / `0.7996` | `6`: `0.7658` / `0.7611` / `0.7627` | `7`: `0.7071` / `0.7325` / `0.7194` | `8`: `0.9136` / `0.9110` / `0.9212` | `9`: `0.9354` / `0.9388` / `0.9369`
- **Remaining Bottleneck Confirmed**: On the ~25.6% color-shifted test images, `E02a` still shows high entropy (`0.3739`), Class `0` inflation (`8.60%` vs `4.4%` normal), and Class `6` collapse (`5.52%` vs `9.9%` normal). Addressing this in `E03` is the highest-leverage next step.
- **OOF Label-Noise Candidates (`E01`)**: **245** clean-train images (`6.13%`) had high-confidence model disagreement (`P(pred) > 0.90` & `P(true) < 0.05`), heavily concentrated in `{0: 51, 5: 52, 6: 56, 7: 41}`.

---

## 7. Actionable Next-Step Roadmap

0. **Initialize Private GitHub Repo (`AN2DL_TheRegressors_26-27`) — DONE**:
   - Confirmed remote repo is **Private**, organized `src/`, `notebooks/`, `splits/`, `results/`, `.gitignore`, and `requirements.txt`, verified with local smoke tests, and pushed initial commit to `origin/main`.
1. **`E02` — Data Cleaning & Duplicate Downweight — DONE**:
   - Dropped 332 aliens, 1 blank, and 6 conflicting-label duplicate rows (`3,989` clean rows).
   - Validated `E02a` (uniform weights: **`0.8441` CV / `0.8301` LB**) vs `E02b` (`1/dup_group_size` weights: `0.8395` CV / `0.8274` LB); **adopted `E02a` (clean training + uniform weights) as the baseline** and discarded dup-weighting.
2. **`E03` — Domain-Shift Augmentations + Training Recipe + 8-View $D_4$ TTA — DONE (`0.8549` Clean CV / `0.8491` Shifted CV / `0.8619` Public LB)**:
   - Validated `domain_shift_v2` + `LS=0.05` + `drop_path=0.25` + `ModelEMA(0.990)` + `25 epochs` + `8-view D4 TTA` on `E02a` clean train (`3,989` uniform rows): lifted Clean OOF `+0.0108` (`0.8441 -> 0.8549`), Shifted Val OOF `+0.0386` (`0.8105 -> 0.8491`), and **Public LB `+0.0318` (`0.8301 -> 0.8619`)**. **Keep `domain_shift_v2` + `EMA` + `LS=0.05` + `8-view D4 TTA` as the standard recipe for all future models.**
3. **`E04` — Explainability (Augmented Grad-CAM), Nested-CV Calibration Audit & Error Analysis — DONE**:
   - Completed on `NVIDIA L4` (`CUDA 13.0`, `PyTorch 2.14.1+cu130`): archived exact GPU versions, confirmed Nested-CV Temp Scaling (`T=0.9762`) & rejected single-model multipliers, visually proved Clever-Hans removal (`E02a` vs `E03`), audited `173` disagreements & `{6<->5, 0<->7, 6<->7}` pairs, measured OOF `5-NN = 0.8356`, and exported 5 Overleaf figures to `07_report_and_final_zip/figures_E04/`.
4. **`E05` — Diverse ViT @336 (`EVA-02-Base` + `LLRD` + `MixUp` + Live `E03+E05` Ensemble) — DONE (`0.8432` / `0.8533` LB; Ensemble `0.8616` CV / `0.8635` LB)**:
   - Completed on L4 via [`07_E05_eva02_base_336.ipynb`](https://colab.research.google.com/drive/1XLPqMsTZKoJWDMbKRJWMR6Scxhd_YDER): standalone `E05` reached `0.8432` Clean OOF / `0.8533` Public LB, and Nested-CV log-prob blend `0.69*E03 + 0.31*E05` achieved **new best `0.8616 ± 0.0099` Nested Clean OOF and `0.8635` Public LB**, lifting 10/10 classes.
5. **`E06` — `ConvNeXtV2-Base @288` + `domain_shift_v3` + L4 Fast Engine v2 — DONE (`0.8536` OOF / **`0.8672` Public LB, #2 / 68 Teams**)**:
   - Completed on L4 via [`08_E06_convnextv2_base_288.ipynb`](https://colab.research.google.com/drive/11rQ-PKwyLYxawxYYrqHS101K6QXoIrqu) (`17.4 min/fold` Folds 1–4): standalone `E06` jumped to **`0.8672` Public LB** (`0.8533` normal-noise OOF, `Class 4 = 0.8421`), while Nested-CV calibrated `E06_ens3` reached `0.8628` Nested OOF / `0.8659` LB.
### Phase 1 — High-Resolution (`384×384`) Orthogonal Backbones on `domain_shift_v3` (`Nov 27 – Nov 30`)
6. **`E07` — `CAFormer-S36 @ 384×384` (`caformer_s36.sail_in22k_ft_in1k_384`) + `domain_shift_v3` — DONE (`0.8557` / `0.8574` LB; `E07_ens2 = 0.8683` LB; `E07_ens4 = 0.8690` LB `#2/79`)**:
   - Completed all 5 folds on L4 via [`09_E07_caformer_s36_384.ipynb`](https://colab.research.google.com/drive/19zy0NMQzCIoEBMd-97-COPi9G4GgF46w); `E07_tta` forensic audit unlocked bonus NLL-calibrated blends (`0.8628` pure-`v3`, **`0.8647` Clean / `0.8605` Shifted / `0.3962` NLL** 4-model).
7. **`E08` — `SwinV2-Base @ 256×256` (`swinv2_base_window12to16_192to256.ms_in22k_ft_in1k`) + `domain_shift_v4` + `ShiftedVal_v2` — DONE (`0.8556` OOF / `0.8622` LB; `E08_ens3 = 0.8709` NEW BEST LB!; `E08_ens5 = 0.8699` LB)**:
   - Executed all 5 folds cleanly on L4 in eager contiguous NCHW via [`10_E08_swinv2_base_256.ipynb`](https://colab.research.google.com/drive/1ph0XJxMEv8RfS7ALq3hlxnjYJT_ysg3k): **`0.8556` Clean OOF (`+0.0074` D4 TTA-8) / `0.8521` Shifted_v2 / `0.8600` NormTPr / `0.8622` Public LB** (`#1` single on `lap [398,712)` = `0.8498`, `Class 0 = 0.5067`, `Class 6 = 0.8004`, fixes `152` `E06` & `131` `E07_tta` errors).
   - Pure modern `v3/v4` Test-Aligned Nested-CV NLL blend **`E08_ens3` (`0.41*E06 + 0.25*E07_tta + 0.34*E08`) broke `0.87` at `0.8709` Public LB (`-0.0022` from `#1` `0.8731`!)**, beating `E08_ens5` (`0.8699` LB, `0.8661` OOF) where legacy `v2` models pulled `50%` weight back.
8. **`E09` — Clean `EVA-02-Base @336` (`domain_shift_v4`, ZERO `MixUp`, `25` epochs, `LLRD=0.80`) — DONE (`0.8527` / `0.8619` LB; `E09_ens4 = 0.8659` / `0.8713` LB `#6/111`, `-0.0038` from `#1`!)**:
   - Executed via [`11_E09_eva02_base_336_v4.ipynb`](https://colab.research.google.com/drive/16JZuOQq6VrXVU0-NNPui0EucjLsaOM_P): standalone `E09` jumped **`+0.0086` LB over `E05`** (`0.8619` LB, **`#1` single on `lap [0,398)` = `0.8824` (`+0.0589`)** & `Class 9 = 0.9545`), while Pure Modern Quartet `E09_ens4` (`0.32*E06 + 0.15*E07_tta + 0.26*E08 + 0.27*E09`) set our **all-time team best `0.8713` Public LB** (`Oracle = 91.36%`, `9,553/14,736` unanimous `>= 0.90`).
8b. **`E09b` — Deep Forensic Audit & Zero-Retraining Lab (`ADVICE 28/11` & `29/11`) — DONE (`0.8713` / **`0.8720` NEW BEST LB, `#5 / 116`**)**:
   - Executed via [`11b_E09b_forensic_deep_audit_and_lab.ipynb`](https://colab.research.google.com/drive/1ftC7pVZ8jNXIM0LfxBrd43GolNFEw8OZ): **`E09b_g2p` (`2-Regime Gating + De-Biased Prior Shift alpha=0.25`) jumped `+0.0007` LB to `0.8720`** (lowest `NormNLL=0.4057`), visual grids exposed crowdsourced `Class 0` (`21.31%`) & speckle `T:5/6` noise + dark-sky `bg<28` / green-tinted `GRB` test regimes (`0` test aliens), 2D FFT measured `~92.7px` (`lap<200`) / `~179.4px` (`[200,398)`), and **Multi-Scale OOF probe unlocked `+0.0025` Triad W-F1 / `-0.015..-0.026` NormNLL with zero retraining!**

### Phase 2 — Multi-Scale Teacher Upgrade & Semi-Supervised Soft Pseudo-Labeling (`Nov 28 – Dec 3`)
9. **`E10` — Multi-Scale `D4` TTA Upgrade (`E06–E09`) & Gold-Standard Soft Pseudo-Label Teacher Pool — DONE (`0.8721` NEW BEST LB / `0.8713` / `0.8711`)**:
   - Built, E2E-verified (`Pyflakes=0`), and uploaded as native Colab [`12_E10_multiscale_tta_and_teacher_pool.ipynb`](https://colab.research.google.com/drive/1kECLFH5DhhJIswpnwpjz-71kxkFGwbj1) (`~10–15 min` on L4, 100% resumable per fold): computes GPU-batched complementary multi-scale views (`crop_224 [orig,hflip]` + `crop_200 [rot90,rot270]` on all 4 models + `down192 [orig,hflip]` on `E08`), fuses with saved `full_256 D4 TTA-8` strictly in Nested 5-Fold CV, exports 2 upgraded submission CSVs (`E10_ms_gated2`, `E10_ms_gated2_prior025`), and saves the unshifted calibrated **Gold-Standard `E10` Teacher Soft Pseudo-Label Pool** (excluding `5` DINOv2 `cos<0.70` OOD/blank test frames) + **`ADVICE 28/11` `train_sample_weights_E10.csv`** (`0.25`/`0.50` downweight on unanimous loud train errors) for `E11` `domain_shift_v5` Students!
10. **`E11` — 4-Family `Large` Semi-Supervised Super-Quartet (`ALL 4 DONE` — Best Team LB `0.8785` `#3 / 154`)**:
    - **`E11a` (`DONE — 0.8752` single / `0.8757` `Gated2-5`)**: [`13_E11a_convnext_large_clip_noisy_student.ipynb`](https://colab.research.google.com/drive/1xeTTZUHXLmvs5CcBjYR07QRDZ2NflE2F) — `ConvNeXt-Large CLIP LAION-2B @256` (`200.1M`).
    - **`E11b` (`DONE — 0.8748` single / `0.8769` `Static6`)**: [`14_E11b_eva02_large_noisy_student.ipynb`](https://colab.research.google.com/drive/1OYxbju8KbxQttFLXDbLBq7arUCbeLuar) — `EVA-02-Large MIM-38M @280` (`304M`, `std=0.0037`, `NormNLL=0.3586`).
    - **`E11c` (`DONE — 0.8720` single / `0.8785` `Static7` NEW BEST `#3 / 154`!)**: [`15_E11c_dinov2_large_noisy_student.ipynb`](https://colab.research.google.com/drive/1Cto-kZ9uyjRkodg7zk64pY15SQpwa1Up) — `vit_large_patch14_reg4_dinov2.lvd142m` (`304M`, `@252` near-native `18×18`, `L4 Fast Engine v4`, `NormNLL = 0.3557`, `Oracle = 93.04%`, `[0,398) = 0.9020`).
    - **`E11d` (`DONE — 0.8689` single / `0.8775` `E11d_s7`)**: [`16_E11d_swinv2_large_noisy_student.ipynb`](https://colab.research.google.com/drive/1Tsf8FWYmDl7DUFXznrKioYDefBOG9x9b) — `swinv2_large_window12to16_192to256.ms_in22k_ft_in1k` (`197M`, native `@256`, `#1` on `[2255,inf)` = `0.8770`, fixes `66` `E11b_s6` errors).

### Phase 3 — Super-Ensembling, Gen-4 Student Expansion & Explainability (`Dec 1 – Dec 5`)
11. **`E12a` — 4-Family Large & 8-Model Super-Ensemble + Calibration Lab — `DONE` (`0.8789` NEW BEST LB / `0.8787` Anchor / `0.8786`)**:
    - Executed [`17_E12a_super_ensemble_gating_and_calibration.ipynb`](https://colab.research.google.com/drive/19OdD5uJ9dvQFY8FCwXE2AQyVzTFjfhKH) cleanly: `E12a_4large_grb_perclass` (`NormNLL=0.3535`) raised our team best to **`0.8789` (`#3/154`)**, `E12a_4large_static` (`0.8787`) established a rock-solid Anti-Shakeup Anchor, and **Gen-4 Super-Teacher (`NormNLL=0.3542`)** is archived on Drive.
11b. **`E12b` — `ConvNeXtV2-Large (FCMAE) @288` Gen-4 Student — `DONE` (`0.8730` `#3` Single / `0.8785` `5-Large GRB+PC` / `0.8784` `Static5`)**:
    - Executed on `NVIDIA A100-SXM4-40GB` (`bs=32×2`, `eval_chunk=128`) via [`18_E12b_convnextv2_large_fcmae_noisy_student.ipynb`](https://colab.research.google.com/drive/1yd8KKPnnfP7_hYKUQYe-rRshHkJpVE7C): achieved `#3` strongest single model (`0.8730` LB), while `E12a` (`0.8789` / `0.3535 NormNLL`) remained ahead of `5-Large` (`0.8785` / `0.3541 NormNLL`).
11c. **`E12c` — `SigLIP 2 SO400M @256` (`vit_so400m_patch16_siglip_256.v2_webli`, `412.9M`) Gen-4 Student — `DONE` (`0.8734` `#3` Single / `0.8785` Blends)**:
    - Executed on `NVIDIA L4` (`bs=32×2`, `ckpt=0`, `compile=True`, `Auto-GPU Engine v5`) via [`19_E12c_siglip2_so400m_noisy_student.ipynb`](https://colab.research.google.com/drive/1dvRVFHZ2PJ44cx_ilw5HJUJYsO8R2WVr); 5-point autopsy diagnosed test-PL double corruption, Gen-4 cloning (`0.8%–1.0%` static wt), under-convergence (`loss=0.487`), & `16×16` patch ceiling.
11d. **`E12d` — Native `@384` `ConvNeXt-Large CLIP` (`v6` Breakthrough) — `DONE` (`0.8772` `#1` Single / **`0.8793` NEW ALL-TIME BEST `Swap_4L_static`**)**:
    - Executed cleanly on `NVIDIA L4` (`bs=16×4`, `ckpt=0`, `compile=True`) via [`20_E12d_convnext_large_clip_384_noisy_student.ipynb`](https://colab.research.google.com/drive/1Mn9P2lxqDY1Pi9ZVCqXIG21Nw6aHkWBT): shattered single-model record (`0.8772`, `NormNLL=0.3573`, `GRB=0.8541`) and pushed `Swap_4L_static` (`NormNLL=0.3486`, `ShV2=0.8728`) to **`0.8793` (`#4/160`)**, generating **Gen-5 Teacher (`0.3478` NLL)**!
### Phase 4 — High-Resolution `v6.1` & Decision-Theory Era (`E13`, `Dec 2 – Dec 5`)
12. **`E13a` — Zero-Parameter Bayes-Optimal Weighted-F1 & `Swap_4L_grb` Micro-Lab — `DONE` (`0.8811` NEW ALL-TIME RECORD `#3` PODIUM! / `0.8807` / `0.8787`)**:
    - Executed [`21_E13a_bayes_optimal_wf1_and_swap4_lab.ipynb`](https://colab.research.google.com/drive/11H4vQBeNJfcD8r2YA8nlixWE1V2g2E3u) in `~20s` CPU: `E13a_Swap_4L_static_bayes_opt` hit **`0.8811` Public LB (`+0.0018`, `5/5` folds)**, `E13a_Swap_4L_grb_bayes_opt` hit `0.8807`, `E13a_Swap_4L_grb_argmax` `0.8787`. Established `100% Pure Swap_4L_static` as Clean Gen-5 Teacher.
13. **`E13b` & `E13c` (Parallel `v6.1 @336`) — `DONE` on `A100 80GB` (**`0.8826` NEW ALL-TIME RECORD** / **`0.8815` & `0.8811` #1/#2 Single Models!**)**:
    - Executed [`22_E13b_eva02_large_336_v6_noisy_student.ipynb`](https://colab.research.google.com/drive/1uuIXd_MsHiHp8AL8U6Vw9LZefrYKMc6R) (`EVA-02-L @336 = 0.8815` solo, `Add5_argmax = 0.8804`, **`Add5_bo = 0.8826`**) and [`23_E13c_dinov2_large_336_v6_noisy_student.ipynb`](https://colab.research.google.com/drive/1iaXUAnpefCZtXIst2kxklaoKeb4w3LWy) (`DINOv2-L @336 = 0.8811` solo, `Swap4_bo = 0.8813`). Discovered `Add5 0.8826` does not even use `E13c 0.8811` and `E13c` peaked `5/5` at `ep 18/18` (`NormNLL 0.3668`).
14. **`E13d` (4th Orthogonal `@384` Pillar) — `DONE` on `A100 80GB` (**`0.8840` `#2 / 167`** / **`0.8818` #1 SINGLE!**)**:
    - Executed [`24_E13d_siglip2_so400m_384_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1tmBTcoGk5gN2nF79KtHJ0uBZvsxi_Cey): `MultiLayerDenseHead` + `@384` + `ADVICE 02/12` jumped `+0.0084` over `E12c` (`0.8818` solo); `WSD Cooldown` stopped folds at `[23, 25, 26, 26, 26]` (`3/5` peaked in cooldown, `4/5` Greedy Soup); **`Quartet_v6_Pure_static_reg_bayes_opt` hit `0.8840` (`#2 / 167`, `NormNLL=0.34395`)**.
15. **`E14a` — Zero-Retraining Full-8v + Linear Prob-BMA + Saerens EM + Meta-Stacker + Confident-Noise `v2` Lab — `DONE` (**`0.8865` ALL-TIME RECORD!** / **`0.8845` Pure ProbBMA** / **`0.8826` Argmax Record!**)**:
    - Executed [`25_E14a_full8_saerens_stacker_noise_lab.ipynb`](https://colab.research.google.com/drive/1LimpQySKWYIZb0owwYya8Fut1eIT3NhV): **`Stacker_C002_bayes_opt` surged `+0.0025` to `0.8865` (`NormNLL=0.34055`, ALL-TIME LOWEST; `C0_BO=0.5806`, `ShV2=0.8807`)** by combining `70% Q4_OptMS_ProbBMA_NoSW` + `30% L2-LogReg(C=0.02)` over `Full-8v` (tidal-tail preservation) + `TidalSafe [full,c224]` + `Opt-MS` (`c200` sharpness) + forensic covariates (`log1p(lap)`, `bg_r`, `grb_flag`, entropies, `D_JS`). Zero-extra-param **`Q4_OptMS_ProbBMA_NoSW`** also set records (`0.8845` BO / `0.8826` Argmax, `NormNLL=0.34179`), confirming dropping `smooth_weight=2.5` fixes `E13c` starvation (`11.5% -> 18.5%`) and `Saerens EM` hurts `NormNLL`. Exported Clean Gen-7 Teacher + `train_sample_weights_v2.csv` (`80/108/91` noisy rows).
16. **`E14b` & `E14c` (Parallel `DINOv3 LVD-1689M` `v7.1` Wave @ `384x384`)**:
    - **`E14b` (`convnext_large.dinov3_lvd1689m @384`) — `DONE` (`0.8843` NEW #1 SINGLE / `0.8853` Pure `ProbBMA_BO` / `0.8859` Stacker)**: [`26_E14b_convnext_large_dinov3_384_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1XQqnOvooOriNOQOFCCb8B1_SdrL5KOHm) (`MultiStageDenseConvNeXt` `2688-d`, `[0,398)=0.9608`, `C4=0.9044`, `Soup 4/5`). Also diagnosed `bg_r_med` `-4σ` linear OOD extrapolation in `E14b` Stacker.
    - **`E14c` (`vit_large_patch16_dinov3.lvd1689m @384`) — `DONE` (`0.8809` Solo `#1 NormNLL 0.3570` / `0.8842` BMA / `0.8857` Stacker)**: [`27_E14c_vit_large_dinov3_384_dense_wsd_student.ipynb`](https://colab.research.google.com/drive/1-ye2sdmxJxTvLMCa4ZKK05WfZMtIkhHY) (`MultiLayerDenseViT` `5120-d`, `24` RoPE + `4` register blocks, `Tesla T4`).
17. **`E14d` (`EVA-02-Large Native @448` `v7.2` + Meta-Engine v2) — `DONE` (`0.8866` ALL-TIME RECORD!) & `E15a` / `E14e` Final Push (`Dec 4 – Dec 6`)**:
    - **`E14d` (`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` Native `@448`, `DONE` on `A100-40GB` [`28_E14d...`](https://colab.research.google.com/drive/1Pq3nTu99KoZNHL9GUVIscYUsBlelBrgh))**: `#1` CV single (`0.8823` Clean / `0.8867` Norm / `0.8022` `Hard4`), pushed **`Grand7_AllHiRes_StackerV2 + BO`** to **`0.8866` Public LB (NEW RECORD!)** and **`0.33624` All-Time Lowest `NormNLL` (`JointNLL=0.34242`)**.
    - **`E15a` — Zero-Retrain `D_8` Diagonal TTA + Embedding/Transductive Graph Lab (`DONE` — **`0.8876` NEW ALL-TIME RECORD (+0.0010 LB!)** & **`0.8855` NEW PURE `ProbBMA_BO` RECORD** [`30_E15a...`](https://colab.research.google.com/drive/1bcCB9O_vDDsB33Pw3nsn0udw7OM76gMM))**: All `5/5` models (`25/25` folds) maxed out `alpha_d8 = 0.35`, cutting `ShNLL -0.00121` & `JointNLL 0.34242 -> 0.34178` (`NormNLL 0.33616`), lifting `D4+D8 StackerV2` and `GrandMeta` to **`0.8876` LB** (`ProbBMA_BO` to **`0.8855` LB**).
    - **`E14e` — `Meta PE-Core-Large @336` `v7.3` Anti-Echo-Chamber Student (`DONE` on `NVIDIA L4` — **`0.8881` NEW ALL-TIME RECORD**, **`0.8877` NEW #1 SINGLE MODEL EVER**, **`0.8865` NEW PURE `ProbBMA` RECORD** [`29_E14e...`](https://colab.research.google.com/drive/1e6aMQZrIeuoI-GYfzIuoQf8fn1Sk6rhK))**: `Opt-MS16 Clean=0.87984`, **`NormNLL=0.35061`** solo (`0.8877` LB solo!), lifted `Core6_Top` `ProbBMA + BO` to **`0.8865` LB** and `StackerV2 + BO` (`C=0.03`) to **`0.8881` LB** (`NormNLL 0.33373`, `JointNLL 0.33966`) on `D4`-only!
    - **`E15b` — Zero-Retrain Full 8-View `D_8` (`24v`) + Symmetric `Prob`-Space `Core6_Top / Pure5 / Grand8` Meta-Lab (`DONE` on `NVIDIA L4` -> **`0.8887` NEW ALL-TIME RECORD `Core6_Top MultiC123_a35`**, **`0.8868` NEW PURE `ProbBMA` RECORD `Pure5_V7_Elite`**, **`0.8879` `Grand8_LR_C003`** [`31_E15b...`](https://colab.research.google.com/drive/1JLMYBWsjTaTLFKhICST0yRMQno0cGVc3))**: Adopted `6/6` core models (`halfA==halfB = 99.01%..99.33%`), broke `0.350` solo `NormNLL` on `E14e` (`0.34856` fixed `0.30`), beat `0.8881` by `+0.0006`, and archived all `Pure5 / Core6 / Grand8` `.npy` candidate tensors for `E16`.
    - **`E16` (Planned Final CPU Audit, `Dec 6–7`) — Final Private-LB Safety Check, `ADVICE 06/12` Alignment & 2-Submission Freeze**: Combines `E15b` `.npy` arrays on CPU (`~2 min`) after `ADVICE 06/12` full text arrives, tests Multi-Pool Consensus StackerV2 (`JointNLL 0.33910`, `89.4%` bootstrap win) + `Core6/Grand8 FullD8 ProbBMA_NoSW` (`JointNLL 0.34284 / 0.34280`) + fixed-alpha `D4+D8` audit, verifies Public LB if needed, and freezes the **2 final Private-LB (`60%`) submissions** (Slot 1 Max-Generalization StackerV2 + Slot 2 Zero-Extra-Param `ProbBMA_NoSW`), ahead of Dec 7–8 Overleaf 3-page report & `.zip` delivery!

### Phase 5 — Competition Closure, Rules Verification & Final Delivery (`Dec 6 – Dec 8, 23:59 CET`)
- **Team & Individual Rule Check**: Verify **all 4 members** (`Gabriele`, `Ludovico`, `Luca`, `Daria`) appear in Kaggle team `TheRegressors` and each makes **>= 1 Kaggle submission**.
- **Anti-Shakeup 2 Final Submissions (Complementary Pair Strategy)**:
  1. **Slot 1 (Maximum Generalization & Calibration)**: `E15b_Core6_Top_MultiC123_a35_FullD8_StackerV2_bayes_opt_cv0.8827.csv` (**`0.8887` LB**, `BO_Norm=0.88672`, `#1` 500× bootstrap, `BO_ShV2=0.88467`, `Core6_Top Full 24v D4+D8`) — or `E16` Multi-Pool Consensus StackerV2 *only if* it beats `0.8887+` on Kaggle and dominates all CV/bootstrap gates.
  2. **Slot 2 (Zero-Extra-Param Anti-Shakeup Insurance)**: `E15b_Pure5_V7_Elite_FullD8_ProbBMA_NoSW_bayes_opt_cv0.8837.csv` (**`0.8868` LB** pure record, zero meta-stacker/covariate parameters, **`104` test diffs** vs `0.8887`, `BO_Clean=0.88368`, `Oracle=91.79%`) — or `E16` `Core6_Top / Grand8 FullD8 ProbBMA_NoSW` (`JointNLL 0.34280`) if it improves both `JointNLL` & Public LB.
- **Reproducible `.zip` + 3-Page Overleaf PDF + Email**: Clean fully executed English notebooks (all outputs visible; **EXCLUDE `ORAL_STUDY_GUIDE.md` & `L4_GPU_OPTIMIZATION_GUIDE.md`**), strict 3-page main body + References + Appendix A (1 line/member) + Appendix B (`APPENDIX_B_AI_USAGE.md`) + Appendix C, email to `airlab.official.polimi@gmail.com` (`AN2DL2627 - Challenge`) + oral defense prep via `ORAL_STUDY_GUIDE.md`.
