# AN2DL [2026-2027] — Team TheRegressors

Shared workspace (GitHub + Google Drive) for the Kaggle competition **AN2DL [2026-2027]: Image Classification** (`an2dl2627`).

---

## 1. Quick Setup for Every Team Member

### A. Google Drive Shortcut (One-Time Setup for Colab)
So that **every notebook runs out-of-the-box without editing paths** on any teammate's Colab account:

1. Open Google Drive → **Shared with me**.
2. Right-click the folder **`AN2DL - TheRegressors`**.
3. Click **Organize → Add shortcut**.
4. Select **My Drive** and confirm.

After mounting Drive in Colab, every member accesses the shared Drive folder via the exact same path:
```text
/content/drive/MyDrive/AN2DL - TheRegressors
```

### B. Private GitHub Repository & Token Setup (One-Time Guide)

- **Repository**: `https://github.com/gabrielemartorano04/AN2DL_TheRegressors_26-27` (**MUST stay strictly PRIVATE** during the competition!).

#### Step 1 — Accept Repository Access
- The repository owner (`gabrielemartorano04`) invites each teammate via **Settings → Collaborators → Add people** on GitHub.
- Each teammate accepts the invitation from email or GitHub notifications.

#### Step 2 — Generate Your Personal Access Token (PAT) on GitHub
> **Important GitHub Rule**: GitHub **Fine-grained PATs** can only target repositories owned by your own account (or an Organization). Therefore, use **2a** if you own the repo, and **2b** if you are an invited teammate on a personal private repo.

- **2a. Repository Owner (`gabrielemartorano04`) — Fine-grained PAT**:
  1. Click your GitHub profile avatar (top-right) → **Settings**.
  2. Scroll all the way down the left sidebar → click **Developer settings**.
  3. Open **Personal access tokens → Fine-grained tokens** → click **Generate new token**.
  4. **Token name**: e.g., `an2dl-2627-colab`.
  5. **Expiration**: `30 days` (or custom `2026-12-15`, safely after the Dec 8 deadline).
  6. **Resource owner**: `gabrielemartorano04`.
  7. **Repository access**: select **Only select repositories** → pick `gabrielemartorano04/AN2DL_TheRegressors_26-27`.
  8. **Permissions → Repository permissions**: set **Contents** to **Read and write** *(or **Read-only** if you only pull from Colab; `Metadata: Read-only` is added automatically)*.
  9. Click **Generate token** and **copy the token immediately** (`github_pat_...`) — GitHub will never display it again.

- **2b. Invited Teammates (Collaborators) — Classic PAT**:
  1. Click your GitHub profile avatar (top-right) → **Settings** → **Developer settings** (bottom-left).
  2. Open **Personal access tokens → Tokens (classic)** → click **Generate new token** → **Generate new token (classic)**.
  3. **Note**: e.g., `an2dl-2627-colab`.
  4. **Expiration**: `30 days` (or custom date right after Dec 8).
  5. **Select scopes**: check **ONLY `repo`** (needed to clone/pull private repositories).
  6. Click **Generate token** and **copy the token immediately** (`ghp_...`).

#### Step 3 — Store `GITHUB_TOKEN` in Google Colab Secrets
1. Open Google Colab (`https://colab.research.google.com/`).
2. On the left vertical sidebar, click the **key icon (🔑 Secrets)**.
3. Click **+ Add new secret**.
4. Set **Name** = `GITHUB_TOKEN` *(exact uppercase spelling)* and **Value** = the GitHub token you just copied.
5. Toggle **Notebook access** to **ON**. *(Note: the very first time you open a different Colab notebook, Colab may ask you to toggle Notebook access ON again for that notebook.)*

#### Step 4 — Security Rules
- **NEVER** paste, hardcode, `print()`, or commit your token inside any notebook cell, script, or team chat.
- Always load it through `google.colab.userdata.get('GITHUB_TOKEN')` or `src.config.sync_github_repo()`.
- Revoke/delete the token in GitHub Developer settings once the exam/challenge is over.

---

## 2. GitHub + Google Drive Hybrid Workflow

We split responsibilities cleanly between **GitHub** (lightweight code & versioning) and **Google Drive** (large datasets, model weights, and heavy outputs):

| Platform | What Goes Here | What Does NOT Go Here |
| :--- | :--- | :--- |
| **GitHub (Private)** | `.gitignore`, `README.md`, `PROJECT_CONTEXT.md`, reusable `src/` modules (`config.py`, `dataset.py`, `augmentations.py`, `metrics.py`, `build_frozen_folds.py`), numbered `notebooks/`, `splits/folds.csv`, and lightweight JSON results (`metrics.json`, `config.json`, `eda_summary.json`). | **NEVER** commit `*.zip`, dataset `*.png`, `*.pt`/`*.pth` checkpoints, `*.npy` probabilities/embeddings, or `kaggle.json` (blocked via `.gitignore`). |
| **Google Drive** | `01_data/an2dl2627.zip`, `02_splits/folds.csv`, `03_notebooks/` (Colab links + fully executed outputs for the final `.zip`), `04_eda_outputs/`, `05_experiments/` (checkpoints, `oof_probs.npy`, `test_probs.npy`), `06_submissions/`, `07_report_and_final_zip/`, and `experiment_log` Google Sheet. | Do not edit shared `.py` modules directly on Drive; pull them from GitHub instead. |

### What Is Automatic vs. Manual?
- **Automatic**:
  - Cell 1 of every Colab notebook reads `GITHUB_TOKEN` from Colab Secrets and runs `git clone` / `git pull` into `/content/repo` (via `src.config.sync_github_repo`) so all shared `src/` utilities (`config.py`, `dataset.py`, `augmentations.py`, `metrics.py`) are always up-to-date.
  - Training notebooks automatically extract `01_data/an2dl2627.zip` to local Colab SSD (`/content/an2dl_data/`) and save heavy checkpoints, `oof_probs.npy`, `test_probs.npy`, plots, and submission CSVs to Google Drive.
- **Manual (Commits)**:
  - Code or notebook edits made inside Google Colab **do NOT auto-commit** to GitHub. When you finish editing or running a notebook in Colab, save it to GitHub via **`File → Save a copy in GitHub`** (2 clicks), or let the maintainer/AI commit and push from the local mirror (`/Users/gabriele/.gemini/antigravity/scratch/an2dl2627/`) and sync to Drive.
  - To avoid merge conflicts, create **one numbered notebook per experiment** (`04_E02_...ipynb`, `05_E03_...ipynb`) or work on a dedicated branch (`exp/E02-cleaning`, `exp/E04-dinov2`) before merging to `main`.

### GitHub Repository Layout
```text
AN2DL_TheRegressors_26-27/
├── .gitignore                          # Blocks *.zip, dataset *.png, *.pt, *.npy, kaggle.json
├── requirements.txt                    # Python dependencies (PyTorch, timm, cv2, etc.)
├── README.md                           # Quick setup, hybrid workflow & rules
├── PROJECT_CONTEXT.md                  # Full technical handoff & living state doc
├── APPENDIX_B_AI_USAGE.md              # Mandatory Overleaf Appendix B AI/models/tools audit log
├── ORAL_STUDY_GUIDE.md                 # Internal Italian oral-exam Q&A guide (exclude from final .zip)
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, seeding, AMP/GPU helper, SSD unpack, GitHub sync, runtime version logger
│   ├── dataset.py                      # RAM preloader + GalaxyDataset + frozen folds.csv & test loader
│   ├── augmentations.py                # d4_baseline & domain_shift_v1..v5b + DownscaleBlur + ShiftedVal_v1/v2 + TTA
│   ├── explainability.py               # GradCAM, D4 Augmented Grad-CAM, overlay helper & Nested-CV calibration audit
│   ├── ensembling.py                   # Leakage-free Nested-CV temp calibration & Test-Aligned weighted NLL ensembling
│   ├── metrics.py                      # Weighted F1, full OOF report, confusion matrix, training curves, submission check
│   └── build_frozen_folds.py           # Reproducible StratifiedGroupKFold (cos>=0.990) generator
├── splits/
│   └── folds.csv                       # Frozen 5-fold CV split (zero duplicate leakage)
├── notebooks/
│   ├── 01_eda_forensic.ipynb
│   ├── 02_eda_deep_dive.ipynb
│   ├── 03_E01_splits_and_baseline.ipynb
│   ├── 04_E02_data_cleaning.ipynb
│   ├── 05_E03_domain_augmentations.ipynb
│   ├── 06_E04_explainability_and_error_audit.ipynb
│   ├── 07_E05_eva02_base_336.ipynb
│   ├── 08_E06_convnextv2_base_288.ipynb
│   ├── 09_E07_caformer_s36_384.ipynb
│   ├── 09b_E07_tta_audit_and_nll_blend.ipynb
│   ├── 10_E08_swinv2_base_256.ipynb
│   ├── 11_E09_eva02_base_336_v4.ipynb
│   ├── 11b_E09b_forensic_deep_audit_and_lab.ipynb
│   ├── 12_E10_multiscale_tta_and_teacher_pool.ipynb
│   ├── 13_E11a_convnext_large_clip_256_student_v5.ipynb
│   ├── 14_E11b_eva02_large_mim38m_280_student_v5b.ipynb
│   ├── 14b_E11b_eva02_large_mim38m_280_student_v5b_fast.ipynb
│   ├── 15_E11c_dinov2_large_reg4_252_student_v5b.ipynb
│   └── 16_E11d_swinv2_large_256_student_v5b.ipynb
├── L4_GPU_OPTIMIZATION_GUIDE.md        # L4 GPU Fast Engine v3/v4 throughput & VRAM playbook
└── results/
    ├── auto_runs_log.csv
    ├── eda/                                    # Lightweight JSON/CSV EDA summaries
    ├── E01_convnext_small_baseline/            # config.json & metrics.json
    ├── E02a_convnext_small_clean/              # config.json & metrics.json
    ├── E02b_convnext_small_clean_dupweight/    # config.json & metrics.json
    ├── E03_convnext_small_domain_augs/         # config.json & metrics.json
    ├── E04_explainability_and_error_audit/     # summary_E04.json, calibration_ablation.json & gpu_runtime_versions.json
    ├── E05_eva02_base_336/                     # config.json, metrics.json & ensemble_E03_E05_summary.json
    ├── E06_convnextv2_base_288/                # config.json, metrics.json & ensemble_E03_E05_E06_summary.json
    ├── E11a_convnext_large_clip_256_student_v5/# config.json, metrics.json & gpu_runtime_versions.json
    ├── E11b_eva02_large_mim38m_280_student_v5b/# config.json, metrics.json & gpu_runtime_versions.json
    ├── E07_caformer_s36_384/                   # config.json, metrics.json, ensemble summaries & runtime log
    ├── E08_swinv2_base_256/                    # config.json, metrics.json, ensemble_E08_summary.json & runtime log
    ├── E09_eva02_base_336_v4/                  # config.json, metrics.json, ensemble_E09_summary.json & runtime log
    ├── E09b_forensic_audit/                    # e09b_forensic_audit_summary.json, e09b_multiscale_probe.json & runtime log
    └── E10_multiscale_teacher/                 # e10_multiscale_teacher_summary.json & gpu_runtime_versions.json
```

**Colab Cell 1 boilerplate (syncs latest `src/` from Private GitHub in 3 lines)**:
```python
from google.colab import userdata
!git clone -q https://x-access-token:{userdata.get('GITHUB_TOKEN')}@github.com/gabrielemartorano04/AN2DL_TheRegressors_26-27.git /content/repo 2>/dev/null || git -C /content/repo pull -q --ff-only
import sys; sys.path.insert(0, '/content/repo')
```

---

## 3. Google Drive Folder Structure

| Folder / File | Purpose |
| :--- | :--- |
| `01_data/` | Store **only the competition `.zip` archive** (`an2dl2627.zip`, ~2.69 GB) downloaded once from Kaggle. **Never unzip the 19,000+ PNGs into Google Drive!** Notebooks copy and extract the zip to Colab's local SSD (`/content/`) in ~15–20s. |
| `02_splits/` | Frozen `folds.csv` (StratifiedGroupKFold 5-Fold CV shared across all team members). |
| `03_notebooks/` | Numbered Colab notebooks (`01_eda_forensic.ipynb`, `02_eda_deep_dive.ipynb`, `03_E01_splits_and_baseline.ipynb`, ...), fully written in English and well-commented with `#`. |
| `04_eda_outputs/` | Diagnostic figures, forensic CSV tables (`train_forensic_stats.csv`, `test_forensic_stats.csv`), DINOv2 embeddings, and `eda_summary.json` / `deep_dive_summary.json`. |
| `05_experiments/` | One folder per experiment (`E01_convnext_small_baseline/`, `E02_.../`), storing `oof_probs.npy`, `test_probs.npy`, `metrics.json`, `config.json`, and checkpoints. |
| `06_submissions/` | Ready-to-upload Kaggle submission CSVs (e.g. `E01_convnext_small_baseline_cv0.8377.csv`). |
| `07_report_and_final_zip/` | Publication-ready figures for Overleaf, report PDF drafts, and fully executed final notebooks (with all outputs visible) for the `.zip` email submission. |
| `experiment_log` (Google Sheet) | Central experiment tracker aligned with the Overleaf `Variant \| Offline \| Public LB` table and Appendix A. Edit directly in Google Sheets! |
| `PROJECT_CONTEXT` *(Google Doc)* | Native Google Doc on Drive (synced from `PROJECT_CONTEXT.md` on GitHub via `pandoc`) with full technical context, rules, Drive IDs, splits, metrics, and roadmap for teammates or any LLM. |
| `APPENDIX_B_AI_USAGE` *(Google Doc)* | Native Google Doc on Drive (synced from `APPENDIX_B_AI_USAGE.md` on GitHub via `pandoc`) tracking exact AI assistants, pretrained weights, library versions, and external tools for Overleaf **Appendix B**. |
| `ORAL_STUDY_GUIDE` *(Google Doc)* | Native Google Doc on Drive (synced from `ORAL_STUDY_GUIDE.md` on GitHub via `pandoc`) explaining every `src/` module, experiment rationale, and oral-exam Q&A (**exclude from final `.zip`**). |
| `README.md` *(Markdown)* | Kept as `.md` on both GitHub and Google Drive for quick project overview, setup guide, and repository rules. |

---

## 4. Competition Rules Checklist

- **Hard Deadline**: **December 8, 2026, 23:59 CET** (both Kaggle and email with PDF + `.zip`).
- **Evaluation Metric**: **Weighted F1-Score** (`Public LB` ≈ 40% test, `Private LB` ≈ 60% test).
- **Mandatory Individual Submission**: **every team member** must make **at least 1 Kaggle submission** before the deadline (otherwise **0 points**).
- **Kaggle Limits**: max **20 submissions/day** per team; manually select up to **2 final submissions** for the Private Leaderboard.
- **External Data**: **STRICTLY PROHIBITED** (no external datasets, no hand-labeling of validation/test data).
- **Pretrained Models**: **PERMITTED**.
- **Anti-Plagiarism**: zero sharing of code/data outside the team (keep any Kaggle notebooks and the GitHub repo **Private**).
- **Overleaf Report**:
  - Max **3 pages** main body (excluding References & Appendix); do **not** edit `an2dl.sty`.
  - **Appendix A (mandatory)**: individual team member contributions.
  - **Appendix B (mandatory)**: exact name, version, and usage of all AI models/external tools used.
- **Final Email Submission** (one email per team to `airlab.official.polimi@gmail.com`, subject `AN2DL2627 - Challenge`, exact required body format with no extra text): attach **report `.pdf`** + **`.zip` of fully executed notebooks with all outputs visible**.

---

## 5. Team Workflow Conventions

1. **Check Prof. Lomurno's `Logbook`** (`https://docs.google.com/document/d/1cT5GYReh-sJcn__1TwDsN3SzjSfok1MXo9M94wS7K70/edit`) before every new experiment for host hints, data advice, or competition communications.
2. **Optimize for NVIDIA L4 (`22.5 GB VRAM`, `53 GB RAM`, `~2.33 CU/hr`)**: A100 is rarely available on Colab Pro; for `E06+`, stage `fold{k}_best.pt` on local SSD (`/tmp/`) and copy once/fold to Drive, preload train PNGs into RAM (`~850 MB`), and enable `persistent_workers=True` with `batch_size=128` test inference.
3. **Never modify `02_splits/folds.csv`** once frozen: every model must be evaluated on the exact same folds.
4. **Every experiment** gets a sequential ID (`E01`, `E02`, ..., `E07`–`E13`), saves `oof_probs.npy` `(4328, 10)` and `test_probs.npy` `(14736, 10)` inside `05_experiments/<EXP_ID>/`, and is logged in the `experiment_log` Google Sheet (notebooks also append automatically to `05_experiments/auto_runs_log.csv`).
5. **All code, comments (`#`), plots, and markdown** must be written in **English** so notebooks are immediately ready for the final `.zip` submission.
6. **Update all 6 Living Files after every experiment or structural change** *(for teammates & any AI/LLM)*:
   - `PROJECT_CONTEXT.md`, `APPENDIX_B_AI_USAGE.md`, `ORAL_STUDY_GUIDE.md` *(internal study guide — exclude from final `.zip`)*, `README.md`, `results/auto_runs_log.csv` (+ `results/<EXP>/`), and the `experiment_log` Google Sheet. Sync the 3 `.md` living docs to their native Google Docs via `pandoc` + `gdrive mutate update`, update `README.md` as `.md` on Drive, and push to `origin/main`.
