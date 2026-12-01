"""Central configuration, hardware/AMP setup, seeding, Drive SSD unpacking, and GitHub sync helpers."""

import importlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

# ==============================================================================
# Competition Constants & Canonical Paths
# ==============================================================================
NUM_CLASSES = 10
NUM_TRAIN = 4328
NUM_TEST = 14736

# Official 10 galaxy morphology classes from Kaggle Data Description
CLASS_NAMES = {
    0: "0: Spaghetti alla rinfusa",
    1: "1: Gemelli",
    2: "2: Gnocchi",
    3: "3: Ravioli",
    4: "4: Penne",
    5: "5: Fusilli con la sbarra",
    6: "6: Fusilli stretti",
    7: "7: Riccioli",
    8: "8: Linguine",
    9: "9: Lasagna",
}

# Standard ImageNet normalization statistics used by pretrained timm backbones
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Default Google Drive workspace root and fast local Colab SSD dataset path
PROJECT_DRIVE_DIR = Path("/content/drive/MyDrive/AN2DL - TheRegressors")
LOCAL_DATA_DIR = Path("/content/an2dl_data")
DEFAULT_GITHUB_SLUG = "gabrielemartorano04/AN2DL_TheRegressors_26-27"


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    # Seed Python built-in PRNG and NumPy
    random.seed(seed)
    np.random.seed(seed)
    # Seed CPU and all CUDA devices
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Enable cuDNN autotuner for fixed 256x256 inputs while keeping fast kernels
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device_and_amp():
    """Detect compute device, preferred AMP dtype, and whether GradScaler is needed."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Require Compute Capability >= 8.0 (Ampere/Ada L4/A100) for hardware bfloat16;
    # older Turing GPUs like Tesla T4 (CC 7.5) emulate bf16 slowly and perform best with float16 + GradScaler.
    if device.type == "cuda":
        cc_major, _ = torch.cuda.get_device_capability(0)
        if cc_major >= 8 and torch.cuda.is_bf16_supported():
            return device, torch.bfloat16, False
        return device, torch.float16, True
    return device, torch.float32, False


def ensure_local_dataset(
    data_drive_dir: Path = PROJECT_DRIVE_DIR / "01_data",
    local_data_dir: Path = LOCAL_DATA_DIR,
) -> Path:
    """Copy and extract the competition .zip archive from Drive to fast local Colab SSD."""
    # Return early if already unpacked in the current Colab runtime
    if (local_data_dir / "train.csv").exists():
        print(f"Dataset already unpacked on local SSD: {local_data_dir}")
        return local_data_dir

    # Locate competition zip file on Google Drive
    zip_files = sorted(Path(data_drive_dir).glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError(
            f"No dataset .zip archive found in {data_drive_dir}. "
            "Upload an2dl2627.zip to 01_data/ on Google Drive first."
        )

    zip_path = zip_files[0]
    local_data_dir = Path(local_data_dir)
    local_data_dir.mkdir(parents=True, exist_ok=True)
    local_zip = local_data_dir.parent / zip_path.name

    # Copy archive to local SSD first to avoid slow Google Drive FUSE random reads
    if not local_zip.exists():
        print(f"Copying {zip_path.name} ({zip_path.stat().st_size / 1e9:.2f} GB) to local SSD...")
        shutil.copy(zip_path, local_zip)

    # Extract all PNGs and CSVs onto local SSD
    print(f"Extracting {local_zip.name} to {local_data_dir}...")
    with zipfile.ZipFile(local_zip, "r") as zf:
        zf.extractall(local_data_dir)

    # Flatten directory automatically if archive contains a single top-level wrapper folder
    if not (local_data_dir / "train.csv").exists():
        for subdir in [p for p in local_data_dir.iterdir() if p.is_dir()]:
            if (subdir / "train.csv").exists():
                for item in subdir.iterdir():
                    shutil.move(str(item), str(local_data_dir / item.name))
                break

    print("Dataset extraction complete!")
    return local_data_dir


def sync_github_repo(
    repo_dir: str = "/content/repo",
    repo_slug: str = DEFAULT_GITHUB_SLUG,
    branch: str = "main",
) -> Path:
    """Clone or pull the private GitHub repository in Colab using GITHUB_TOKEN from Colab Secrets."""
    repo_path = Path(repo_dir)

    # Read PAT from Google Colab Secrets (fallback to environment variable if set)
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        try:
            from google.colab import userdata  # type: ignore

            token = userdata.get("GITHUB_TOKEN")
        except Exception:
            token = None

    if not token:
        raise RuntimeError(
            "GITHUB_TOKEN not found. In Google Colab, open Secrets (key icon) -> "
            "add 'GITHUB_TOKEN' (Fine-grained PAT for this private repo) and enable Notebook access."
        )

    # Construct authenticated HTTPS URL strictly in memory (never log or persist token!)
    auth_url = f"https://x-access-token:{token}@github.com/{repo_slug}.git"

    if (repo_path / ".git").exists():
        # Update existing clone cleanly to latest remote commit
        subprocess.run(
            ["git", "-C", str(repo_path), "remote", "set-url", "origin", auth_url],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo_path), "pull", "--ff-only", "origin", branch],
            check=True,
        )
    else:
        # Fresh shallow clone of the target branch
        repo_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--branch", branch, auth_url, str(repo_path)],
            check=True,
        )

    # Strip token from git remote config on disk after clone/pull for extra safety
    clean_url = f"https://github.com/{repo_slug}.git"
    subprocess.run(
        ["git", "-C", str(repo_path), "remote", "set-url", "origin", clean_url],
        check=True,
    )

    # Prepend repo root to sys.path so `import src...` works immediately
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    return repo_path


def log_runtime_versions(
    save_path: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, str]:
    """Capture and optionally save exact Python/ML library versions for Appendix B reproducibility."""
    versions: Dict[str, str] = {
        "python": platform.python_version(),
        "torch": getattr(torch, "__version__", "unknown"),
        "cuda": str(getattr(torch.version, "cuda", None) or "cpu"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }

    # Probe each competition dependency defensively without failing if an optional library is absent
    for mod_name in ["torchvision", "timm", "cv2", "sklearn", "numpy", "pandas", "PIL", "scipy", "matplotlib", "seaborn"]:
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[mod_name] = "not_installed"

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(versions, f, indent=2)

    if verbose:
        summary = " | ".join(f"{k}={v}" for k, v in versions.items())
        print(f"[Runtime Versions for Appendix B] {summary}")

    return versions


def detect_gpu_profile(
    eff_bs: int = 64,
    vram_gb: Optional[float] = None,
    cpu_count: Optional[int] = None,
    gpu_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Detect available GPU VRAM/CPU hardware and return an optimal training/eval profile.

    Keeps effective batch size (`batch_size * grad_accum == eff_bs`) invariant while scaling
    batch size, VRAM budget, eval chunk size, and DataLoader worker count automatically across
    Colab/Kaggle GPUs (H100 / A100-80GB / A100-40GB / L4-24GB / T4-16GB / low-VRAM or CPU).
    """
    eff_bs = max(1, int(eff_bs))
    has_cuda = torch.cuda.is_available()

    if vram_gb is None:
        vram = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if has_cuda else 0.0
    else:
        vram = float(vram_gb)

    if gpu_name is None:
        detected_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    else:
        detected_name = str(gpu_name)

    cpus = max(2, int(cpu_count if cpu_count is not None else (os.cpu_count() or 2)))

    if vram >= 70.0:
        tier = "A100_80GB_OR_H100"
        batch_size = min(eff_bs, 64)
        probe_candidates: List[int] = [64, 32, 16]
        eval_chunk = 256
        vram_budget = round(min(vram - 10.0, 68.0), 1)
        num_workers = min(10, max(2, cpus - 1))
    elif vram >= 35.0:
        tier = "A100_40GB"
        batch_size = min(eff_bs, 32)
        probe_candidates = [64, 32, 16, 8]
        eval_chunk = 128
        vram_budget = round(min(vram - 8.0, 31.5), 1)
        num_workers = min(10, max(2, cpus - 1))
    elif vram >= 20.0:
        tier = "L4_24GB"
        batch_size = min(eff_bs, 16)
        probe_candidates = [32, 16, 8]
        eval_chunk = 64
        vram_budget = round(min(vram - 4.2, 18.0), 1)
        num_workers = min(8, max(2, cpus - 1))
    elif vram >= 12.0:
        tier = "T4_16GB"
        batch_size = min(eff_bs, 8)
        probe_candidates = [16, 8, 4]
        eval_chunk = 32
        vram_budget = round(min(vram - 2.5, 12.5), 1)
        num_workers = min(4, max(2, cpus - 1))
    else:
        tier = "LOW_VRAM_OR_CPU"
        batch_size = min(eff_bs, 4)
        probe_candidates = [8, 4]
        eval_chunk = 16
        vram_budget = round(max(4.0, vram - 2.0), 1)
        num_workers = 0

    probe_candidates = [c for c in probe_candidates if c <= eff_bs and eff_bs % c == 0]
    if batch_size not in probe_candidates:
        divisors = [d for d in [64, 32, 16, 8, 4, 2, 1] if d <= eff_bs and eff_bs % d == 0]
        batch_size = min(divisors, key=lambda d: abs(d - batch_size))
        probe_candidates = [d for d in divisors if d >= batch_size] or [batch_size]

    grad_accum = max(1, eff_bs // max(1, batch_size))
    assert batch_size * grad_accum == eff_bs, f"Invalid eff_bs={eff_bs} vs bs={batch_size}*accum={grad_accum}"

    return {
        "tier": tier,
        "gpu_name": detected_name,
        "vram_gb": round(vram, 2),
        "eff_bs": eff_bs,
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "probe_bs_candidates": probe_candidates,
        "eval_img_chunk": int(eval_chunk),
        "vram_budget_gb": float(vram_budget),
        "num_workers": int(num_workers),
    }
