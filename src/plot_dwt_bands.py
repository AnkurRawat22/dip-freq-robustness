"""
Thu 12 Nov figures and band-energy statistics for the DWT bands.

Run from the project root:
    python src/plot_dwt_bands.py              # example image 0
    python src/plot_dwt_bands.py --index 512

Writes
  figures/dwt_band_images.png    the image split into DC + A3, D3, D2, D1
  figures/dwt_coefficients.png   the coefficient pyramid (log magnitude) with band outlines
  results/dwt_band_energy.csv    per-image band energies
and prints the band-energy table, plus a cross-check against the DCT bands.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from bands import (DWT_BAND_NAMES, DWT_BAND_SIZES, DWT_PERIODS, band_energy_batch,
                   dwt_band_energy_batch, dwt_components, dwt_forward)

INK, MUTED = "#1f1f1e", "#6b6a64"
N_PIXELS = 3 * 224 * 224


def fig_band_images(img, out):
    dc, parts = dwt_components(img)
    total = sum(np.sum(p ** 2) for p in parts)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.6), layout="constrained")
    panels = [(img, "original"), (np.clip(dc, 0, 1), "DC (mean colour)")]
    for k, p in enumerate(parts):
        if k == 0:                                   # A3 still looks like a (blurred) image
            panels.append((np.clip(dc + p, 0, 1), f"A3: {DWT_PERIODS[k]} (shown with DC added)\n"
                                                   f"{100 * np.sum(p ** 2) / total:.1f}% of energy"))
            continue
        gain = 0.25 / (p.std() + 1e-12)
        panels.append((np.clip(0.5 + gain * p, 0, 1),
                       f"{DWT_BAND_NAMES[k]}: {DWT_PERIODS[k]}\n"
                       f"{100 * np.sum(p ** 2) / total:.1f}% of energy, ×{gain:.0f} contrast"))
    for ax, (im, title) in zip(axes.ravel(), panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("DWT band decomposition (db2, 3 levels, periodization); DC + bands sum exactly to the original",
                 fontsize=10, color=MUTED)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_coefficients(img, out):
    lum = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    arr = dwt_forward((lum - lum.mean())[..., None])[..., 0]
    fig, ax = plt.subplots(figsize=(6.4, 6), layout="constrained")
    im = ax.imshow(np.log10(np.abs(arr) + 1e-4), cmap="magma", vmin=-3)
    for s, name in [(28, "A3"), (56, "D3"), (112, "D2"), (224, "D1")]:
        ax.add_patch(Rectangle((-0.5, -0.5), s, s, fill=False, edgecolor="white", linewidth=1))
    for (x, y, name) in [(14, 14, "A3"), (42, 14, "D3"), (84, 28, "D2"), (168, 56, "D1")]:
        ax.text(x, y, name, color="white", fontsize=10, ha="center", va="center")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("DWT coefficients of luminance (log10 |coefficient|)", fontsize=10, color=INK, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    images = np.load(Path(args.data) / "images.npy")
    img = images[args.index].astype(np.float64) / 255.0
    fig_dir, res_dir = Path("figures"), Path("results")
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)
    fig_band_images(img, fig_dir / "dwt_band_images.png")
    fig_coefficients(img, fig_dir / "dwt_coefficients.png")

    print("Computing DWT band energies for all images...")
    E = dwt_band_energy_batch(images)
    with open(res_dir / "dwt_band_energy.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index"] + [f"energy_{n}" for n in DWT_BAND_NAMES])
        for i, row in enumerate(E):
            w.writerow([i] + [f"{v:.6e}" for v in row])

    share = 100 * E / E.sum(axis=1, keepdims=True)
    print(f"\n{'band':<5}{'period':>10}{'coeffs':>8}{'energy %':>10}"
          f"{'removal PSNR':>14}{'reach 30 dB':>13}{'reach 35 dB':>13}")
    for k, n in enumerate(DWT_BAND_NAMES):
        removal = 10 * np.log10(N_PIXELS / E[:, k])
        print(f"{n:<5}{DWT_PERIODS[k]:>10}{DWT_BAND_SIZES[k]:>8}{share[:, k].mean():>9.1f}%"
              f"{np.median(removal):>11.1f} dB{100 * np.mean(removal <= 30):>12.0f}%"
              f"{100 * np.mean(removal <= 35):>12.0f}%")

    # Cross-check: the two transforms should broadly agree on where the energy is.
    dct = band_energy_batch(images)
    dct_share = 100 * dct / dct.sum(axis=1, keepdims=True)
    groups = [("A3", "B1+B2+B3", dct_share[:, :3].sum(axis=1)), ("D3", "B4", dct_share[:, 3]),
              ("D2", "B5", dct_share[:, 4]), ("D1", "B6", dct_share[:, 5])]
    print("\nCross-check with the DCT bands (mean energy share; should be similar, not identical):")
    for k, (dwt_name, dct_name, s) in enumerate(groups):
        print(f"  DWT {dwt_name:<3} {share[:, k].mean():5.1f}%   vs   DCT {dct_name:<9} {s.mean():5.1f}%")
    print("\nSaved figures/dwt_band_images.png, dwt_coefficients.png and results/dwt_band_energy.csv")


if __name__ == "__main__":
    main()
