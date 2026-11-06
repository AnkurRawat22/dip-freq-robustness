"""
Metrics for the project. No torch needed; everything is numpy / scikit-image.

  drift      1 - cosine similarity of clean vs perturbed embeddings (your D_f).
             With one perturbed version, drift = 2 x R_cs from Liu et al.
  psnr       pixel-energy distortion, in dB (images in [0, 1])
  ssim       structural similarity with the settings of Wang et al. (2004)
  flip_rate  fraction of images whose CLIP prediction changes
  accuracy   top-1 accuracy
"""

import numpy as np
from skimage.metrics import structural_similarity


def drift(e_clean: np.ndarray, e_pert: np.ndarray) -> np.ndarray:
    """Per-image 1 - cos(e_clean, e_pert). Inputs (N, D), L2-normalized. Computed in float64."""
    a = e_clean.astype(np.float64)
    b = e_pert.astype(np.float64)
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return 1.0 - cos


def r_cs(drift_values: np.ndarray) -> np.ndarray:
    """The paper's cosine robustness metric for the pair {clean, perturbed}: R_cs = drift / 2."""
    return drift_values / 2.0


def psnr(clean: np.ndarray, pert: np.ndarray) -> float:
    """PSNR in dB for one image pair in [0, 1] (peak = 1). Identical images give inf."""
    mse = np.mean((clean.astype(np.float64) - pert.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))


def ssim(clean: np.ndarray, pert: np.ndarray) -> float:
    """SSIM for one RGB image pair in [0, 1], standard Gaussian-window settings."""
    return float(structural_similarity(
        clean.astype(np.float64), pert.astype(np.float64),
        data_range=1.0, channel_axis=-1,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
    ))


def psnr_batch(clean: np.ndarray, pert: np.ndarray) -> np.ndarray:
    return np.array([psnr(c, p) for c, p in zip(clean, pert)])


def ssim_batch(clean: np.ndarray, pert: np.ndarray) -> np.ndarray:
    return np.array([ssim(c, p) for c, p in zip(clean, pert)])


def accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(np.asarray(preds) == np.asarray(labels)))


def flip_rate(pred_clean: np.ndarray, pred_pert: np.ndarray) -> float:
    """Fraction of images whose predicted class changed (more sensitive than accuracy)."""
    return float(np.mean(np.asarray(pred_clean) != np.asarray(pred_pert)))
