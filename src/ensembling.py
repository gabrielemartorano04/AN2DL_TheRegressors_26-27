"""Leakage-free Nested-CV temperature calibration, smooth NLL ensembling, and consensus helpers."""

from itertools import combinations_with_replacement
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, log_loss


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    """Scale class probabilities in float64 log-space by temperature T > 0."""
    # Promote to float64 to preserve numerical accuracy during scalar optimization
    log_p = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)) / float(temp)
    exp_p = np.exp(log_p - log_p.max(axis=1, keepdims=True))
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def fit_temperature_nll(
    probs: np.ndarray,
    y_true: np.ndarray,
    bounds: Tuple[float, float] = (0.40, 2.50),
) -> float:
    """Fit an optimal calibration temperature minimizing Negative Log-Likelihood (log-loss)."""
    # Use Brent bounded scalar search on float64 probabilities (immune to float32 underflow)
    res = minimize_scalar(
        lambda t: log_loss(y_true, apply_temperature(probs, float(t))),
        bounds=(float(bounds[0]), float(bounds[1])),
        method="bounded",
    )
    return float(res.x)


def blend_probs(
    prob_list: Sequence[np.ndarray],
    weights: Sequence[float],
    mode: str = "logprob",
) -> np.ndarray:
    """Combine calibrated model probabilities via linear ('prob') or geometric ('logprob') averaging."""
    if mode == "prob":
        blended = np.zeros_like(prob_list[0], dtype=np.float64)
        for p, w in zip(prob_list, weights):
            if float(w) > 0.0:
                blended += float(w) * np.asarray(p, dtype=np.float64)
        return blended / np.clip(blended.sum(axis=1, keepdims=True), 1e-12, None)

    if mode == "logprob":
        # Geometric mean in probability space corresponds to a convex sum of log-probabilities
        log_mix = np.zeros_like(prob_list[0], dtype=np.float64)
        for p, w in zip(prob_list, weights):
            if float(w) > 0.0:
                log_mix += float(w) * np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0))
        exp_mix = np.exp(log_mix - log_mix.max(axis=1, keepdims=True))
        return exp_mix / exp_mix.sum(axis=1, keepdims=True)

    raise ValueError(f"Unsupported blend mode '{mode}'. Expected 'prob' or 'logprob'.")


def build_simplex_grid(n_models: int, step: float = 0.1) -> List[Tuple[float, ...]]:
    """Build a deterministic grid of non-negative weights summing to 1.0 over the probability simplex."""
    n_steps = int(round(1.0 / float(step)))
    assert abs(n_steps * float(step) - 1.0) < 1e-6, f"step={step} must divide 1.0 evenly"

    grid: List[Tuple[float, ...]] = []
    for cuts in combinations_with_replacement(range(n_steps + 1), n_models - 1):
        bounds = (0,) + cuts + (n_steps,)
        counts = [bounds[i + 1] - bounds[i] for i in range(n_models)]
        weights = tuple(round(c * float(step), 4) for c in counts)
        grid.append(weights)
    return grid


def run_nested_cv_nll_blend(
    model_names: Sequence[str],
    clean_list: Sequence[np.ndarray],
    shift_list: Sequence[np.ndarray],
    test_list: Sequence[np.ndarray],
    y_clean: np.ndarray,
    folds_clean: np.ndarray,
    normal_mask: np.ndarray,
    weight_candidates: Sequence[Tuple[float, ...]],
    mode: str = "logprob",
) -> Dict[str, Any]:
    """Fit per-model temperatures and test-aligned blend weights strictly inside Nested 5-Fold CV.

    For each outer validation fold k:
      1) Calibrates each model's temperature T_m on inner Normal-noise Clean rows (folds != k & normal_mask).
      2) Searches simplex weights minimizing 0.5 * NLL(inner Normal-noise Clean) + 0.5 * NLL(inner Shifted).
      3) Applies the fitted (T_m, w) out-of-fold to outer fold k without any leakage.
    Finally averages the 5 fold temperatures and normalized weights to score the competition test set.
    """
    n_samples = len(y_clean)
    n_classes = clean_list[0].shape[1]
    oof_clean = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_shifted = np.zeros((n_samples, n_classes), dtype=np.float64)

    fold_temps: List[List[float]] = []
    fold_weights: List[List[float]] = []
    fold_clean_wf1s: List[float] = []
    fold_norm_wf1s: List[float] = []

    for k in sorted(np.unique(folds_clean)):
        tr_mask = folds_clean != k
        va_mask = folds_clean == k
        tr_norm_mask = tr_mask & normal_mask

        # Step 1: Fit calibration temperatures strictly on inner Normal-noise Clean fold data
        temps_k = [fit_temperature_nll(p[tr_norm_mask], y_clean[tr_norm_mask]) for p in clean_list]
        fold_temps.append([round(t, 4) for t in temps_k])

        tr_norm_cal = [apply_temperature(p[tr_norm_mask], t) for p, t in zip(clean_list, temps_k)]
        tr_shift_cal = [apply_temperature(p[tr_mask], t) for p, t in zip(shift_list, temps_k)]
        va_clean_cal = [apply_temperature(p[va_mask], t) for p, t in zip(clean_list, temps_k)]
        va_shift_cal = [apply_temperature(p[va_mask], t) for p, t in zip(shift_list, temps_k)]

        # Step 2: Select simplex weights using smooth, convex joint NLL loss on Normal-noise + Shifted
        best_w = min(
            weight_candidates,
            key=lambda w: (
                0.5 * log_loss(y_clean[tr_norm_mask], blend_probs(tr_norm_cal, w, mode=mode))
                + 0.5 * log_loss(y_clean[tr_mask], blend_probs(tr_shift_cal, w, mode=mode))
            ),
        )
        fold_weights.append([round(float(x), 4) for x in best_w])

        # Step 3: Evaluate strictly out-of-fold on held-out fold k
        oof_clean[va_mask] = blend_probs(va_clean_cal, best_w, mode=mode)
        oof_shifted[va_mask] = blend_probs(va_shift_cal, best_w, mode=mode)

        fold_clean_wf1s.append(
            float(f1_score(y_clean[va_mask], oof_clean[va_mask].argmax(axis=1), average="weighted"))
        )
        va_norm_sub = normal_mask[va_mask]
        fold_norm_wf1s.append(
            float(
                f1_score(
                    y_clean[va_mask][va_norm_sub],
                    oof_clean[va_mask][va_norm_sub].argmax(axis=1),
                    average="weighted",
                )
            )
        )

    # Average fold temperatures and normalized simplex weights for final test prediction
    mean_temps = [round(float(x), 4) for x in np.mean(fold_temps, axis=0)]
    mean_weights_raw = np.mean(fold_weights, axis=0)
    mean_weights = [round(float(x), 4) for x in (mean_weights_raw / mean_weights_raw.sum())]

    test_cal = [apply_temperature(tp, t) for tp, t in zip(test_list, mean_temps)]
    test_probs = blend_probs(test_cal, mean_weights, mode=mode).astype(np.float32)

    nested_clean_wf1 = float(f1_score(y_clean, oof_clean.argmax(axis=1), average="weighted"))
    nested_norm_wf1 = float(f1_score(y_clean[normal_mask], oof_clean[normal_mask].argmax(axis=1), average="weighted"))
    nested_shifted_wf1 = float(f1_score(y_clean, oof_shifted.argmax(axis=1), average="weighted"))
    nested_clean_nll = float(log_loss(y_clean, np.clip(oof_clean, 1e-7, 1.0)))

    return {
        "models": list(model_names),
        "mode": mode,
        "mean_temps": mean_temps,
        "mean_weights": mean_weights,
        "fold_temps": fold_temps,
        "fold_weights": fold_weights,
        "fold_clean_wf1s": [round(x, 5) for x in fold_clean_wf1s],
        "fold_clean_mean": round(float(np.mean(fold_clean_wf1s)), 5),
        "fold_clean_std": round(float(np.std(fold_clean_wf1s)), 5),
        "fold_norm_clean_mean": round(float(np.mean(fold_norm_wf1s)), 5),
        "nested_clean_oof_wf1": round(nested_clean_wf1, 5),
        "nested_normal_noise_oof_wf1": round(nested_norm_wf1, 5),
        "nested_shifted_oof_wf1": round(nested_shifted_wf1, 5),
        "nested_clean_nll": round(nested_clean_nll, 5),
        "oof_clean_probs": oof_clean,
        "oof_shifted_probs": oof_shifted,
        "test_probs": test_probs,
    }


def compute_consensus_stats(
    oof_list: Sequence[np.ndarray],
    test_list: Sequence[np.ndarray],
    blended_oof: np.ndarray,
    blended_test: np.ndarray,
    y_clean: np.ndarray,
    threshold: float = 0.90,
) -> Dict[str, Any]:
    """Compute multi-model oracle accuracy and strict unanimous high-confidence consensus coverage."""
    oracle_hits = np.zeros(len(y_clean), dtype=bool)
    agree_oof = np.ones(len(y_clean), dtype=bool)
    agree_test = np.ones(len(blended_test), dtype=bool)

    ref_oof_pred = oof_list[0].argmax(axis=1)
    ref_test_pred = test_list[0].argmax(axis=1)
    for oof_p, test_p in zip(oof_list, test_list):
        pred_o = oof_p.argmax(axis=1)
        pred_t = test_p.argmax(axis=1)
        oracle_hits |= pred_o == y_clean
        agree_oof &= pred_o == ref_oof_pred
        agree_test &= pred_t == ref_test_pred

    pool_oof = agree_oof & (blended_oof.max(axis=1) >= float(threshold))
    pool_test = agree_test & (blended_test.max(axis=1) >= float(threshold))
    pool_oof_acc = float((blended_oof[pool_oof].argmax(axis=1) == y_clean[pool_oof]).mean()) if pool_oof.any() else 0.0

    return {
        "oracle_acc": round(float(oracle_hits.mean()), 5),
        "unanimous_threshold": float(threshold),
        "oof_pool_count": int(pool_oof.sum()),
        "oof_pool_acc": round(pool_oof_acc, 5),
        "test_pool_count": int(pool_test.sum()),
        "test_pool_pct": round(float(pool_test.mean() * 100.0), 2),
    }
