"""
Fri 6 Nov visual check: one image under every baseline perturbation and severity.

Run from the project root:
    python src/preview_perturbations.py            # uses image 0
    python src/preview_perturbations.py --index 512

Writes figures/baseline_grid.png (rows = perturbation, columns = clean + levels 1..5)
and prints the mean PSNR of each setting over 50 images, which should fall
steadily as severity rises.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from perturb import SEVERITIES, perturb_batch, to_float


def psnr(clean: np.ndarray, pert: np.ndarray) -> float:
    mse = np.mean((clean.astype(np.float64) - pert.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    images = np.load(Path(args.data) / "images.npy")
    i = args.index
    clean = to_float(images[i])
    names = list(SEVERITIES)
    labels = {"jpeg": "JPEG quality", "gaussian_noise": "noise σ", "defocus_blur": "disk radius"}

    fig, axes = plt.subplots(len(names), 6, figsize=(15, 2.9 * len(names)))
    for r, name in enumerate(names):
        axes[r, 0].imshow(clean)
        axes[r, 0].set_title("clean", fontsize=9)
        axes[r, 0].set_ylabel(name, fontsize=10)
        for level in range(1, 6):
            pert = perturb_batch(images[i:i + 1], i, name, level)[0]
            ax = axes[r, level]
            ax.imshow(pert)
            ax.set_title(f"{labels[name]} {SEVERITIES[name][level - 1]}\n"
                         f"PSNR {psnr(clean, pert):.1f} dB", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out = Path("figures") / "baseline_grid.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")

    print("\nMean PSNR over 50 images (should fall as level rises):")
    sub = images[:1000:20]
    clean_sub = sub.astype(np.float32) / 255.0
    for name in names:
        vals = []
        for level in range(1, 6):
            pert = perturb_batch(sub, 0, name, level)
            vals.append(np.mean([psnr(c, p) for c, p in zip(clean_sub, pert)]))
        print(f"  {name:<15} " + "  ".join(f"L{l}: {v:5.1f}" for l, v in enumerate(vals, 1)))


if __name__ == "__main__":
    main()
