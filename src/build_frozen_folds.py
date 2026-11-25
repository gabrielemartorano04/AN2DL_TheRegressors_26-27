"""Generate the frozen, zero-leakage 5-fold CV split (splits/folds.csv) for Team TheRegressors."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def build_frozen_folds() -> None:
    """Reproduce the frozen 5-fold StratifiedGroupKFold split from deep-dive EDA artifacts."""
    # Resolve paths relative to repository root so script works regardless of cwd
    repo_root = Path(__file__).resolve().parent.parent
    eda_dir = repo_root / "eda_outputs"
    flags_path = eda_dir / "train_deep_dive_flags.csv"
    emb_path = eda_dir / "train_dinov2_emb.npy"
    out_path = repo_root / "splits" / "folds.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load per-image forensic flags and L2-normalized DINOv2 embeddings
    df = pd.read_csv(flags_path)
    emb = np.load(emb_path).astype(np.float32)
    assert len(df) == len(emb) == 4328, f"Expected 4328 rows, got df={len(df)}, emb={len(emb)}"

    # Compute exact pairwise cosine similarity matrix across all training images
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1.0)  # Exclude self-similarity on diagonal

    # Define confirmed train-only outlier flags from forensic deep-dive EDA
    is_alien = df["train_only_score"] > 0.15
    is_blank = df["id"] == "train_03848"
    is_clean_val = (~is_alien) & (~is_blank)

    assert int(is_alien.sum()) == 332, f"Expected 332 aliens, got {int(is_alien.sum())}"
    assert int(is_blank.sum()) == 1, f"Expected 1 blank image, got {int(is_blank.sum())}"
    assert int(is_clean_val.sum()) == 3995, f"Expected 3995 clean images, got {int(is_clean_val.sum())}"

    # Build tight duplicate connected components (cos >= 0.990) on non-alien images only
    # Zeroing out alien rows/cols keeps alien outliers as singletons so they never merge with real galaxies
    adj = (sim >= 0.990).astype(np.int8)
    alien_mask = is_alien.values
    adj[alien_mask, :] = 0
    adj[:, alien_mask] = 0
    _, dup_group_id = connected_components(csr_matrix(adj), directed=False)

    # Assign forensic group metadata columns
    df["dup_group_id"] = dup_group_id
    df["is_alien"] = is_alien.astype(int)
    df["is_blank"] = is_blank.astype(int)
    df["is_clean_val"] = is_clean_val.astype(int)

    # Compute group size and identify exact duplicate clusters with conflicting ground-truth labels
    grp_sizes = df.groupby("dup_group_id")["id"].transform("count")
    grp_n_labels = df.groupby("dup_group_id")["label"].transform("nunique")
    df["dup_group_size"] = grp_sizes
    df["is_dup_conflict"] = ((grp_sizes > 1) & (grp_n_labels > 1)).astype(int)
    assert int(df["is_dup_conflict"].sum()) == 6, (
        f"Expected 6 conflicting-label rows (3 groups), got {int(df['is_dup_conflict'].sum())}"
    )

    # Assign 5 folds cleanly:
    # 1) Split the 3,995 clean rows with StratifiedGroupKFold so duplicate clusters never leak across folds
    df["fold"] = -1
    clean_idx = df.index[df["is_clean_val"] == 1].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold_idx, (_, va_pos) in enumerate(
        sgkf.split(clean_idx, df.loc[clean_idx, "label"].values, groups=df.loc[clean_idx, "dup_group_id"].values)
    ):
        df.loc[clean_idx[va_pos], "fold"] = fold_idx

    # 2) Split the 333 outlier rows separately with StratifiedKFold on label
    outlier_idx = df.index[df["is_clean_val"] == 0].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold_idx, (_, va_pos) in enumerate(
        skf.split(outlier_idx, df.loc[outlier_idx, "label"].values)
    ):
        df.loc[outlier_idx[va_pos], "fold"] = fold_idx

    # Select and order canonical columns, preserving original train_00000..train_04327 order
    cols = [
        "id",
        "label",
        "fold",
        "is_clean_val",
        "is_alien",
        "is_blank",
        "dup_group_id",
        "dup_group_size",
        "is_dup_conflict",
        "hotpixel_mean",
        "flag_high_noise_12",
        "train_only_score",
        "sim_to_test_top5",
    ]
    out_df = df[cols].copy()

    # Run strict integrity assertions before writing CSV
    assert len(out_df) == 4328, f"Expected 4328 rows, got {len(out_df)}"
    assert set(out_df["fold"].unique()) == {0, 1, 2, 3, 4}, f"Unexpected folds: {out_df['fold'].unique()}"
    cross_fold_groups = int((out_df.groupby("dup_group_id")["fold"].nunique() > 1).sum())
    assert cross_fold_groups == 0, f"Duplicate leakage detected in {cross_fold_groups} groups!"
    assert int(out_df["is_alien"].sum()) == 332
    assert int(out_df["is_blank"].sum()) == 1
    assert int(out_df["is_clean_val"].sum()) == 3995

    out_df.to_csv(out_path, index=False)
    print(f"Saved frozen folds to {out_path} ({len(out_df)} rows)")


if __name__ == "__main__":
    build_frozen_folds()
