"""Competition evaluation metrics, OOF reporting, confusion matrix plotting, and submission validation."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.config import NUM_CLASSES, NUM_TEST


def compute_weighted_f1(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute the official competition metric: Weighted F1-Score across classes 0-9."""
    preds = np.asarray(probs).argmax(axis=1)
    return float(f1_score(y_true, preds, average="weighted"))


def compute_full_oof_report(
    folds_df: pd.DataFrame,
    oof_probs: np.ndarray,
    fold_metrics: Optional[List[Dict[str, Any]]] = None,
    exp_id: str = "",
    exp_name: str = "",
) -> Dict[str, Any]:
    """Compute Clean-Val, All-Val, Clean-Unique, Alien Acc, fold mean +/- std, and per-class F1."""
    y_true = folds_df["label"].values
    preds = oof_probs.argmax(axis=1)
    clean_mask = (folds_df["is_clean_val"].values == 1)
    alien_mask = (folds_df["is_alien"].values == 1) if "is_alien" in folds_df.columns else np.zeros(len(folds_df), dtype=bool)
    unique_mask = clean_mask & (~folds_df.duplicated("dup_group_id").values)

    # Primary competition-aligned CV metrics (evaluated on the 3,995 non-poisoned samples)
    oof_wf1_clean = float(f1_score(y_true[clean_mask], preds[clean_mask], average="weighted"))
    oof_wf1_all = float(f1_score(y_true, preds, average="weighted"))
    oof_wf1_unique = float(f1_score(y_true[unique_mask], preds[unique_mask], average="weighted"))
    alien_acc = float(accuracy_score(y_true[alien_mask], preds[alien_mask])) if alien_mask.any() else None

    # Compute per-fold mean and std across the 5 frozen folds
    if fold_metrics is not None and len(fold_metrics) > 0:
        clean_scores = [m["best_val_wf1_clean"] for m in fold_metrics]
        all_scores = [m["best_val_wf1_all"] for m in fold_metrics]
    else:
        clean_scores = [
            float(f1_score(y_true[clean_mask & (folds_df["fold"].values == f)], preds[clean_mask & (folds_df["fold"].values == f)], average="weighted"))
            for f in sorted(folds_df["fold"].unique())
        ]
        all_scores = [
            float(f1_score(y_true[folds_df["fold"].values == f], preds[folds_df["fold"].values == f], average="weighted"))
            for f in sorted(folds_df["fold"].unique())
        ]

    mean_clean, std_clean = float(np.mean(clean_scores)), float(np.std(clean_scores))
    mean_all, std_all = float(np.mean(all_scores)), float(np.std(all_scores))

    # Per-class F1 breakdown to monitor bottlenecks (classes 0, 4, 5, 6, 7)
    per_class_clean = f1_score(y_true[clean_mask], preds[clean_mask], average=None, labels=list(range(NUM_CLASSES)))
    per_class_all = f1_score(y_true, preds, average=None, labels=list(range(NUM_CLASSES)))

    return {
        "exp_id": exp_id,
        "exp_name": exp_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "oof_wf1_clean": round(oof_wf1_clean, 5),
        "fold_wf1_clean_mean": round(mean_clean, 5),
        "fold_wf1_clean_std": round(std_clean, 5),
        "oof_wf1_unique": round(oof_wf1_unique, 5),
        "oof_wf1_all": round(oof_wf1_all, 5),
        "fold_wf1_all_mean": round(mean_all, 5),
        "fold_wf1_all_std": round(std_all, 5),
        "aliens_acc": round(alien_acc, 5) if alien_acc is not None else None,
        "per_class_f1_clean": {str(c): round(float(per_class_clean[c]), 4) for c in range(NUM_CLASSES)},
        "per_class_f1_all": {str(c): round(float(per_class_all[c]), 4) for c in range(NUM_CLASSES)},
        "fold_metrics": fold_metrics or [],
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    probs: np.ndarray,
    title: str,
    save_path: Optional[Path] = None,
) -> None:
    """Plot and optionally save a row-normalized 10x10 confusion matrix."""
    preds = np.asarray(probs).argmax(axis=1)
    cm = confusion_matrix(y_true, preds, labels=list(range(NUM_CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=1.0, ax=ax)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    plt.show()


def save_and_verify_submission(
    sub_df: pd.DataFrame,
    test_probs: np.ndarray,
    out_path: Path,
    train_clean_labels: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Validate Kaggle submission format strictly, write CSV, and return class distribution table."""
    test_preds = np.asarray(test_probs).argmax(axis=1).astype(int)
    submission = pd.DataFrame({"id": sub_df["id"].values, "label": test_preds})

    # Enforce strict submission integrity assertions before writing to disk
    assert len(submission) == NUM_TEST, f"Expected {NUM_TEST} rows, got {len(submission)}"
    assert list(submission.columns) == ["id", "label"], f"Invalid columns: {list(submission.columns)}"
    assert (submission["id"].values == sub_df["id"].values).all(), "ID order mismatch with sample_submission.csv!"
    assert int(submission["label"].isna().sum()) == 0, "Submission contains NaN predictions!"
    assert submission["label"].isin(range(NUM_CLASSES)).all(), "Predictions outside valid range 0..9!"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)

    # Build predicted class distribution table for quick drift inspection
    dist_dict = {"test_pred_%": (submission["label"].value_counts(normalize=True).sort_index() * 100.0).round(2)}
    if train_clean_labels is not None:
        dist_dict["train_clean_%"] = (
            pd.Series(train_clean_labels).value_counts(normalize=True).sort_index() * 100.0
        ).round(2)
    return pd.DataFrame(dist_dict).fillna(0.0)


def append_auto_runs_log(auto_log_path: Path, row_dict: Dict[str, Any]) -> pd.DataFrame:
    """Append a single experiment summary row to auto_runs_log.csv cleanly."""
    auto_log_path = Path(auto_log_path)
    new_row = pd.DataFrame([row_dict])
    if auto_log_path.exists():
        prev_df = pd.read_csv(auto_log_path)
        combined = pd.concat([prev_df, new_row], ignore_index=True)
    else:
        combined = new_row
    combined.to_csv(auto_log_path, index=False)
    return new_row
