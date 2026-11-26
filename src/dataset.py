"""Dataset loading, frozen CV validation, and PyTorch Dataset utilities."""

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.config import LOCAL_DATA_DIR, NUM_TEST, NUM_TRAIN


def preload_images_to_ram(
    paths: Sequence[str],
    size: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Decode and cache a sequence of RGB images in a contiguous uint8 NumPy RAM buffer.

    Caching all 4,328 training 256x256x3 images consumes only ~850 MB (out of 53 GB Colab L4 RAM),
    eliminating repeated per-epoch PNG decoding and local disk I/O across all 5 folds.
    """
    n = len(paths)
    h, w = int(size[1]), int(size[0])
    arr = np.empty((n, h, w, 3), dtype=np.uint8)
    for idx, p in enumerate(paths):
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (int(size[0]), int(size[1])):
                rgb = rgb.resize((int(size[0]), int(size[1])), Image.Resampling.BICUBIC)
            arr[idx] = np.asarray(rgb, dtype=np.uint8)
    return arr


class GalaxyDataset(Dataset):
    """PyTorch Dataset reading 256x256 RGB galaxy PNGs from RAM buffer or fast local SSD."""

    def __init__(
        self,
        paths: Sequence[str],
        labels: Optional[Sequence[int]] = None,
        weights: Optional[Sequence[float]] = None,
        transform=None,
        images_array: Optional[np.ndarray] = None,
    ):
        # Store image paths, optional RAM array, optional integer targets, and optional weights
        self.paths = list(paths)
        self.images_array = images_array
        if self.images_array is not None:
            assert len(self.images_array) == len(self.paths), (
                f"RAM buffer length {len(self.images_array)} != paths length {len(self.paths)}"
            )
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        # Read from RAM cache when available, otherwise decode PNG from local SSD
        if self.images_array is not None:
            img = Image.fromarray(self.images_array[idx])
        else:
            with Image.open(self.paths[idx]) as im:
                img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        # Inference mode: return image tensor only
        if self.labels is None:
            return img

        # Weighted training mode: return (image, label, sample_weight)
        if self.weights is not None:
            return img, self.labels[idx], self.weights[idx]

        # Standard supervised mode: return (image, label)
        return img, self.labels[idx]


def load_frozen_folds(
    splits_path: Path,
    local_data_dir: Path = LOCAL_DATA_DIR,
) -> pd.DataFrame:
    """Load and strictly validate the frozen 5-fold CV table (folds.csv)."""
    folds_df = pd.read_csv(splits_path)

    # Assert exact row count, clean validation count, and zero duplicate leakage across folds
    assert len(folds_df) == NUM_TRAIN, f"Expected {NUM_TRAIN} train rows, got {len(folds_df)}"
    assert int(folds_df["is_clean_val"].sum()) == 3995, (
        f"Expected 3995 clean validation rows, got {int(folds_df['is_clean_val'].sum())}"
    )
    cross_fold_dups = int((folds_df.groupby("dup_group_id")["fold"].nunique() > 1).sum())
    assert cross_fold_dups == 0, f"Duplicate leakage detected across {cross_fold_dups} groups!"

    # Attach fast local SSD image file paths
    train_dir = Path(local_data_dir) / "train"
    folds_df["path"] = folds_df["id"].apply(lambda img_id: str(train_dir / f"{img_id}.png"))
    return folds_df


def load_test_df(local_data_dir: Path = LOCAL_DATA_DIR) -> pd.DataFrame:
    """Load sample_submission.csv and attach local SSD paths for all 14,736 test images."""
    local_data_dir = Path(local_data_dir)
    sub_df = pd.read_csv(local_data_dir / "sample_submission.csv")
    assert len(sub_df) == NUM_TEST, f"Expected {NUM_TEST} test rows, got {len(sub_df)}"

    # Attach fast local SSD test image paths
    test_dir = local_data_dir / "test"
    sub_df["path"] = sub_df["id"].apply(lambda img_id: str(test_dir / f"{img_id}.png"))
    return sub_df
