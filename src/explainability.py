"""Explainability (Grad-CAM & D4 Augmented Grad-CAM) and nested-CV calibration audit helpers."""

from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import f1_score, log_loss


class GradCAM:
    """Pure-PyTorch Grad-CAM extractor for NCHW convolutional feature maps (e.g., ConvNeXt stages[-1]).

    Registers forward and full backward hooks on `target_layer` and supports context-manager
    cleanup so hooks and GPU tensors never leak across models or folds.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self, _module: nn.Module, _grad_input: Any, grad_output: Tuple[torch.Tensor, ...]
    ) -> None:
        self._gradients = grad_output[0].detach()

    def remove(self) -> None:
        """Detach registered PyTorch hooks immediately."""
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None
        if self._bwd_handle is not None:
            self._bwd_handle.remove()
            self._bwd_handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.remove()

    def __call__(
        self, img_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute normalized [0, 1] Grad-CAM heatmap (H, W) and softmax probabilities for a (1, C, H, W) input."""
        if img_tensor.ndim != 4 or img_tensor.size(0) != 1:
            raise ValueError(f"GradCAM expects shape (1, C, H, W), got {tuple(img_tensor.shape)}")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        with torch.enable_grad():
            logits = self.model(img_tensor)
            probs = torch.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
            cls_idx = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
            score = logits[0, cls_idx]
            score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("GradCAM hooks failed to capture activations or gradients.")

        # Channel-wise global average pooling of gradients weights each feature map
        weights = self._gradients.float().mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations.float()).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=img_tensor.shape[-2:], mode="bilinear", align_corners=False)

        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        self.model.zero_grad(set_to_none=True)
        return cam_np.astype(np.float32), probs


def apply_d4_view(tensor: torch.Tensor, view_idx: int) -> torch.Tensor:
    """Apply lossless dihedral D4 transformation `view_idx` in 0..7 to a tensor with spatial dims (-2, -1)."""
    if not (0 <= view_idx < 8):
        raise ValueError(f"view_idx must be in 0..7, got {view_idx}")
    if view_idx < 4:
        return torch.rot90(tensor, k=view_idx, dims=[-2, -1])
    k = view_idx - 4
    flipped = torch.flip(tensor, dims=[-1])
    return torch.rot90(flipped, k=k, dims=[-2, -1])


def invert_d4_view(tensor: torch.Tensor, view_idx: int) -> torch.Tensor:
    """Invert dihedral D4 transformation `view_idx` in 0..7 back to canonical orientation."""
    if not (0 <= view_idx < 8):
        raise ValueError(f"view_idx must be in 0..7, got {view_idx}")
    if view_idx < 4:
        return torch.rot90(tensor, k=(-view_idx) % 4, dims=[-2, -1])
    k = view_idx - 4
    unrotated = torch.rot90(tensor, k=(-k) % 4, dims=[-2, -1])
    return torch.flip(unrotated, dims=[-1])


def augmented_grad_cam_d4(
    cam_engine: GradCAM,
    img_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute D4 8-view Augmented Grad-CAM by averaging aligned heatmaps across all 8 dihedral views.

    Inspired by Augmented Grad-CAM (AN2DL Lecture 09): equivariant ensembling of class-activation
    maps reduces single-orientation spatial variance and sharpens galaxy morphology localization.
    """
    if img_tensor.ndim != 4 or img_tensor.size(0) != 1:
        raise ValueError(f"augmented_grad_cam_d4 expects shape (1, C, H, W), got {tuple(img_tensor.shape)}")

    # Compute canonical view first if target_class is unspecified so all 8 views explain the same class
    cam_0, probs_0 = cam_engine(img_tensor, target_class=target_class)
    chosen_class = int(np.argmax(probs_0)) if target_class is None else int(target_class)

    aligned_maps: List[np.ndarray] = [cam_0]
    prob_sum = probs_0.astype(np.float64)

    for view_idx in range(1, 8):
        view_tensor = apply_d4_view(img_tensor, view_idx)
        cam_v, probs_v = cam_engine(view_tensor, target_class=chosen_class)
        # Invert heatmap back to original coordinates before averaging
        cam_v_t = torch.from_numpy(cam_v).unsqueeze(0).unsqueeze(0)
        cam_aligned = invert_d4_view(cam_v_t, view_idx)[0, 0].numpy()
        aligned_maps.append(cam_aligned)
        prob_sum += probs_v.astype(np.float64)

    avg_map = np.mean(np.stack(aligned_maps, axis=0), axis=0)
    m_min, m_max = float(avg_map.min()), float(avg_map.max())
    if m_max - m_min > 1e-8:
        avg_map = (avg_map - m_min) / (m_max - m_min)
    else:
        avg_map = np.zeros_like(avg_map, dtype=np.float32)

    return avg_map.astype(np.float32), (prob_sum / 8.0).astype(np.float32)


def overlay_heatmap(
    rgb_uint8: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_INFERNO,
) -> np.ndarray:
    """Blend a normalized [0, 1] saliency map cleanly on top of a uint8 RGB galaxy image."""
    base = np.asarray(rgb_uint8, dtype=np.float32)
    heat_u8 = np.clip(np.asarray(heatmap_01, dtype=np.float32) * 255.0, 0.0, 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, colormap)
    heat_rgb = heat_bgr[:, :, ::-1].astype(np.float32)
    blended = (1.0 - float(alpha)) * base + float(alpha) * heat_rgb
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _fit_class_multipliers_coord_ascent(
    probs: np.ndarray,
    y_true: np.ndarray,
    reg: float = 0.01,
    n_rounds: int = 3,
    grid_pts: int = 31,
) -> np.ndarray:
    """Optimize positive per-class probability multipliers via regularized coordinate ascent on W-F1."""
    num_classes = probs.shape[1]
    w = np.ones(num_classes, dtype=np.float64)
    grid = np.exp(np.linspace(-0.55, 0.55, grid_pts))

    for _ in range(n_rounds):
        for c in range(num_classes):
            best_obj = -1e9
            best_wc = w[c]
            for wc in grid:
                w_try = w.copy()
                w_try[c] = wc
                preds = (probs * w_try[None, :]).argmax(axis=1)
                wf1 = f1_score(y_true, preds, average="weighted", zero_division=0)
                penalty = float(reg) * float(np.sum(np.log(w_try) ** 2))
                obj = wf1 - penalty
                if obj > best_obj:
                    best_obj = obj
                    best_wc = float(wc)
            w[c] = best_wc
        # Normalize geometric mean to 1.0 to remove scale invariance ambiguity
        w /= np.exp(np.mean(np.log(w)))
    return w


def fit_nested_cv_calibration(
    oof_clean: np.ndarray,
    oof_shifted: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    regs: Iterable[float] = (0.0, 0.005, 0.01, 0.02, 0.05),
    n_rounds: int = 3,
    grid_pts: int = 31,
) -> Dict[str, Any]:
    """Run leak-free nested 5-fold CV calibration audit (Temperature Scaling + Class Multipliers).

    Multipliers are optimized jointly on inner (Clean + Shifted) folds and strictly evaluated on
    the held-out outer fold so any overfitting to clean priors surfaces immediately.
    """
    oof_clean = np.asarray(oof_clean, dtype=np.float64)
    oof_shifted = np.asarray(oof_shifted, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    folds = np.asarray(folds, dtype=np.int64)
    unique_folds = sorted(int(f) for f in np.unique(folds))

    base_clean_wf1 = float(f1_score(y_true, oof_clean.argmax(axis=1), average="weighted"))
    base_shifted_wf1 = float(f1_score(y_true, oof_shifted.argmax(axis=1), average="weighted"))
    base_clean_nll = float(log_loss(y_true, np.clip(oof_clean, 1e-7, 1.0)))

    # 1) Nested-CV Temperature Scaling on Clean OOF log-probabilities
    logp_clean = np.log(np.clip(oof_clean, 1e-7, 1.0))
    temps: List[float] = []
    cal_probs_temp = np.zeros_like(oof_clean)

    for k in unique_folds:
        tr, va = (folds != k), (folds == k)

        def _nll_fn(t_arr: np.ndarray) -> float:
            scaled = np.exp(logp_clean[tr] / float(t_arr[0]))
            scaled /= scaled.sum(axis=1, keepdims=True)
            return float(log_loss(y_true[tr], scaled))

        res = minimize(_nll_fn, x0=np.array([1.0]), bounds=[(0.2, 3.0)])
        t_opt = float(res.x[0])
        temps.append(round(t_opt, 4))
        q = np.exp(logp_clean[va] / t_opt)
        cal_probs_temp[va] = q / q.sum(axis=1, keepdims=True)

    temp_nll = float(log_loss(y_true, np.clip(cal_probs_temp, 1e-7, 1.0)))

    # 2) Nested-CV Regularized Coordinate-Ascent Class Multipliers (fitted on Clean + Shifted)
    multiplier_results: List[Dict[str, Any]] = []
    for reg in regs:
        nested_clean_pred = np.zeros(len(y_true), dtype=np.int64)
        nested_shifted_pred = np.zeros(len(y_true), dtype=np.int64)
        fold_ws: List[np.ndarray] = []

        for k in unique_folds:
            tr, va = (folds != k), (folds == k)
            p_inner = np.vstack([oof_clean[tr], oof_shifted[tr]])
            y_inner = np.concatenate([y_true[tr], y_true[tr]])
            wk = _fit_class_multipliers_coord_ascent(
                p_inner, y_inner, reg=float(reg), n_rounds=n_rounds, grid_pts=grid_pts
            )
            fold_ws.append(wk)
            nested_clean_pred[va] = (oof_clean[va] * wk[None, :]).argmax(axis=1)
            nested_shifted_pred[va] = (oof_shifted[va] * wk[None, :]).argmax(axis=1)

        clean_wf1 = float(f1_score(y_true, nested_clean_pred, average="weighted"))
        shifted_wf1 = float(f1_score(y_true, nested_shifted_pred, average="weighted"))
        mean_w = np.exp(np.mean(np.log(np.stack(fold_ws, axis=0)), axis=0))
        multiplier_results.append(
            {
                "reg": float(reg),
                "nested_clean_wf1": round(clean_wf1, 5),
                "delta_clean_wf1": round(clean_wf1 - base_clean_wf1, 5),
                "nested_shifted_wf1": round(shifted_wf1, 5),
                "delta_shifted_wf1": round(shifted_wf1 - base_shifted_wf1, 5),
                "mean_multipliers": [round(float(x), 4) for x in mean_w],
            }
        )

    return {
        "baseline": {
            "clean_oof_wf1": round(base_clean_wf1, 5),
            "shifted_oof_wf1": round(base_shifted_wf1, 5),
            "clean_nll": round(base_clean_nll, 5),
        },
        "temperature_scaling": {
            "fold_temperatures": temps,
            "mean_temperature": round(float(np.mean(temps)), 4),
            "nested_clean_nll": round(temp_nll, 5),
        },
        "multiplier_results": multiplier_results,
    }
