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


def plot_training_curves(
    history: Any,
    title: str = "Training & Validation Curves",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """Plot per-fold and fold-mean loss and Weighted-F1 curves across E01/E02/E03+ histories.

    Supports both dict histories keyed by fold (e.g., {'fold_0': [{'epoch': 1, ...}]})
    and lists of per-epoch dicts, gracefully handling Clean-Val, Shifted-Val, and Val-Loss keys.
    """
    # Normalize input history into an ordered list of (fold_label, list_of_epoch_dicts)
    fold_series: List[tuple] = []
    if isinstance(history, dict):
        for k in sorted(history.keys()):
            records = history[k]
            if isinstance(records, list) and len(records) > 0:
                fold_series.append((str(k), records))
    elif isinstance(history, list) and len(history) > 0:
        # Handle either a list of epoch dicts (single fold) or list of per-fold lists
        if isinstance(history[0], dict):
            fold_series.append(("fold_0", history))
        else:
            for idx, records in enumerate(history):
                if isinstance(records, list) and len(records) > 0:
                    fold_series.append((f"fold_{idx}", records))

    if not fold_series:
        raise ValueError("Empty or unsupported history structure passed to plot_training_curves().")

    def _extract_series(records: List[Dict[str, Any]], candidate_keys: List[str]):
        """Return (epochs, values) for the first matching metric key present in records."""
        matched_key = next((key for key in candidate_keys if key in records[0] and records[0][key] is not None), None)
        if matched_key is None:
            return None, None
        epochs = [int(r.get("epoch", i + 1)) for i, r in enumerate(records)]
        vals = [float(r[matched_key]) for r in records]
        return epochs, vals

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    train_losses, val_losses, clean_wf1s, shifted_wf1s = [], [], [], []
    ref_epochs_loss, ref_epochs_f1 = None, None

    for fold_name, records in fold_series:
        # Left panel metrics: training loss (and validation loss if logged)
        ep_tr, v_tr = _extract_series(records, ["train_loss", "loss"])
        if v_tr is not None:
            ax_loss.plot(ep_tr, v_tr, alpha=0.35, linewidth=1.2, label=f"{fold_name} train" if len(fold_series) <= 2 else None)
            train_losses.append(v_tr)
            ref_epochs_loss = ep_tr

        ep_vl, v_vl = _extract_series(records, ["val_loss", "valid_loss"])
        if v_vl is not None:
            ax_loss.plot(ep_vl, v_vl, linestyle="--", alpha=0.35, linewidth=1.2)
            val_losses.append(v_vl)

        # Right panel metrics: validation Clean W-F1 (and Shifted W-F1 when available, as in E03)
        ep_cf1, v_cf1 = _extract_series(records, ["val_clean_wf1", "val_wf1_clean", "val_wf1", "val_f1", "clean_wf1"])
        if v_cf1 is not None:
            ax_f1.plot(ep_cf1, v_cf1, alpha=0.38, linewidth=1.3)
            clean_wf1s.append(v_cf1)
            ref_epochs_f1 = ep_cf1

        ep_sf1, v_sf1 = _extract_series(records, ["val_shifted_wf1", "shifted_wf1"])
        if v_sf1 is not None:
            ax_f1.plot(ep_sf1, v_sf1, linestyle="--", alpha=0.30, linewidth=1.1)
            shifted_wf1s.append(v_sf1)

    # Overlay bold cross-fold means (nan-padded so Early Stopping folds plot seamlessly)
    def _nanmean_padded(series_list: List[List[float]]) -> np.ndarray:
        max_len = max(len(s) for s in series_list)
        mat = np.full((len(series_list), max_len), np.nan, dtype=np.float64)
        for idx_s, s in enumerate(series_list):
            mat[idx_s, : len(s)] = s
        return np.nanmean(mat, axis=0)

    if train_losses:
        mean_tr = _nanmean_padded(train_losses)
        ax_loss.plot(range(1, len(mean_tr) + 1), mean_tr, color="#1f77b4", linewidth=2.4, label="Mean Train Loss")
    if val_losses:
        mean_vl = _nanmean_padded(val_losses)
        ax_loss.plot(range(1, len(mean_vl) + 1), mean_vl, color="#d62728", linestyle="--", linewidth=2.2, label="Mean Val Loss")

    if clean_wf1s:
        mean_cf1 = _nanmean_padded(clean_wf1s)
        ax_f1.plot(range(1, len(mean_cf1) + 1), mean_cf1, color="#2ca02c", linewidth=2.5, label=f"Mean Clean W-F1 (peak={np.nanmax(mean_cf1):.4f})")
    if shifted_wf1s:
        mean_sf1 = _nanmean_padded(shifted_wf1s)
        ax_f1.plot(range(1, len(mean_sf1) + 1), mean_sf1, color="#ff7f0e", linestyle="--", linewidth=2.3, label=f"Mean Shifted W-F1 (peak={np.nanmax(mean_sf1):.4f})")

    ax_loss.set_title("Loss Progression Across Folds")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(alpha=0.25)
    if ax_loss.get_legend_handles_labels()[0]:
        ax_loss.legend(frameon=True)

    ax_f1.set_title("Validation Weighted F1 Across Folds")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Weighted F1")
    ax_f1.grid(alpha=0.25)
    if ax_f1.get_legend_handles_labels()[0]:
        ax_f1.legend(frameon=True)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)
