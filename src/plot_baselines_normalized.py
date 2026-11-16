"""
Sun 8 Nov: first plots from results/baseline_results.csv.

Run from the project root:
    python src/plot_baselines_normalized.py

(Same as plot_baselines.py, but with drift normalized; it overwrites the same three figures.)

Writes
  figures/baseline_drift_vs_level.png   mean drift vs severity, one panel per model
  figures/baseline_clip_accuracy.png    CLIP accuracy and flip rate vs severity
  figures/baseline_drift_vs_psnr.png    mean drift vs mean PSNR (preview of the thesis)
Error bars are 95% bootstrap confidence intervals over images.

Drift is NORMALIZED, as in every later figure: divided by the median drift between two
different clean images (CLIP and DINOv2 spread images very differently, so raw drift
can't be compared across models). 1 = as different as an unrelated image.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Fixed categorical order (validated palette): one colour + marker per perturbation.
STYLE = {
    "jpeg":           {"color": "#2a78d6", "marker": "o", "label": "JPEG"},
    "gaussian_noise": {"color": "#eb6834", "marker": "s", "label": "Gaussian noise"},
    "defocus_blur":   {"color": "#1baf7a", "marker": "^", "label": "Defocus blur"},
}
MODELS = {"drift_clip": "CLIP ViT-B/32", "drift_dino": "DINOv2 ViT-S/14"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def load(path):
    cols = defaultdict(list)
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols[k].append(v)
    out = {k: np.array(v) for k, v in cols.items()}
    for k in ["level", "label", "correct", "flipped", "index"]:
        out[k] = out[k].astype(int)
    for k in ["psnr", "ssim", "drift_clip", "drift_dino"]:
        out[k] = out[k].astype(float)
    return out


def mean_ci(x, n_boot=2000, seed=0):
    """Mean and 95% bootstrap CI over images."""
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def summarise(d, col):
    """{perturbation: (levels, means, lo, hi)}"""
    out = {}
    for name in STYLE:
        stats = [mean_ci(d[col][(d["perturbation"] == name) & (d["level"] == l)]) for l in range(1, 6)]
        m, lo, hi = map(np.array, zip(*stats))
        out[name] = (np.arange(1, 6), m, lo, hi)
    return out


def style_axes(ax, xlabel, ylabel, title):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)


def plot_series(ax, summary):
    for name, (x, m, lo, hi) in summary.items():
        st = STYLE[name]
        ax.errorbar(x, m, yerr=[m - lo, hi - m], color=st["color"], marker=st["marker"],
                    markersize=7, linewidth=2, capsize=3, label=st["label"])
    ax.set_xticks(range(1, 6))


def inter_image_drift(emb):
    """Median 1 - cos over all pairs of different clean images."""
    e = emb.astype(np.float64)
    sims = e @ e.T
    return float(np.median(1.0 - sims[np.triu_indices(len(e), k=1)]))


def main():
    d = load(Path("results") / "baseline_results.csv")
    for col, m in [("drift_clip", "clip"), ("drift_dino", "dino")]:
        d[col] = d[col] / inter_image_drift(np.load(Path("results") / f"emb_clean_{m}.npy"))
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)

    # 1. drift vs level, one panel per model (each with its own y-scale: two charts, not a dual axis)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)   # normalized: same scale for both
    for ax, (col, title) in zip(axes, MODELS.items()):
        plot_series(ax, summarise(d, col))
        style_axes(ax, "Severity level (1 = mild, 5 = strong)", "Normalized drift", title)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_drift_vs_level.png", dpi=150)

    # 2. CLIP accuracy and flip rate vs level
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    clean_acc = d["pred_clean"].astype(int) == d["label"]
    for ax, (col, ylabel, title) in zip(axes, [("correct", "Top-1 accuracy", "CLIP zero-shot accuracy"),
                                               ("flipped", "Fraction of predictions changed", "CLIP flip rate")]):
        plot_series(ax, summarise({**d, col: d[col].astype(float)}, col))
        style_axes(ax, "Severity level (1 = mild, 5 = strong)", ylabel, title)
    axes[1].set_ylim(bottom=0)
    axes[0].axhline(clean_acc.mean(), color=MUTED, linestyle="--", linewidth=1)
    axes[0].text(1, clean_acc.mean(), "  clean", color=MUTED, va="bottom", fontsize=9)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_clip_accuracy.png", dpi=150)

    # 3. mean drift vs mean PSNR: do different perturbations at the same PSNR drift the same?
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (col, title) in zip(axes, MODELS.items()):
        for name, st in STYLE.items():
            sel = d["perturbation"] == name
            px = [d["psnr"][sel & (d["level"] == l)].mean() for l in range(1, 6)]
            py = [d[col][sel & (d["level"] == l)].mean() for l in range(1, 6)]
            ax.plot(px, py, color=st["color"], marker=st["marker"], markersize=7, linewidth=2, label=st["label"])
            ax.annotate("L5", (px[-1], py[-1]), textcoords="offset points", xytext=(6, 0),
                        fontsize=8, color=MUTED, va="center")
        ax.invert_xaxis()  # left = mild (high PSNR), right = strong (low PSNR)
        style_axes(ax, "Mean PSNR (dB), worse distortion to the right", "Normalized drift", title)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_drift_vs_psnr.png", dpi=150)

    print("Saved figures/baseline_drift_vs_level.png, baseline_clip_accuracy.png, baseline_drift_vs_psnr.png")


if __name__ == "__main__":
    main()
