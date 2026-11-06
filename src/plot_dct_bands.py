"""
Wed 11 Nov figures and band-energy statistics for the DCT bands.

Run from the project root:
    python src/plot_dct_bands.py              # example image 0
    python src/plot_dct_bands.py --index 512

Writes
  figures/dct_band_images.png   the image split into DC + 6 band images
  figures/dct_spectrum.png      log-magnitude DCT spectrum (one image + mean of all) with band edges
  figures/dct_band_energy.png   share of energy per band and energy per coefficient (all 1000 images)
  results/dct_band_energy.csv   per-image band energies (used again in Week 3)
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bands import (BAND_EDGES, BAND_NAMES, BAND_SIZES, band_components,
                   band_energy_batch, dct2)

INK, MUTED, GRID, BLUE = "#1f1f1e", "#6b6a64", "#e4e3dd", "#2a78d6"
N_PIXELS = 3 * 224 * 224


def period_label(k):
    lo, hi = BAND_EDGES[k], BAND_EDGES[k + 1]
    if k == 0:
        return "> 64 px"
    if np.isinf(hi):
        return "< 4 px"
    return f"{2 / hi:.0f}–{2 / lo:.0f} px"


def style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)


def fig_band_images(img, out):
    dc, parts = band_components(img)
    total_ac = sum(np.sum(p ** 2) for p in parts)
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.6), layout="constrained")
    panels = [(img, "original"), (np.clip(dc, 0, 1), "DC (mean colour)")]
    for k, p in enumerate(parts):
        gain = 0.25 / (p.std() + 1e-12)        # stretch each band to be visible
        share = 100 * np.sum(p ** 2) / total_ac
        panels.append((np.clip(0.5 + gain * p, 0, 1),
                       f"{BAND_NAMES[k]}: {period_label(k)}\n{share:.1f}% of energy, ×{gain:.0f} contrast"))
    for ax, (im, title) in zip(axes.ravel(), panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("DCT band decomposition (band images contrast-stretched for display; "
                 "DC + bands sum exactly to the original)", fontsize=10, color=MUTED)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def luminance(img):
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def fig_spectrum(img, images, out):
    one = np.log10(np.abs(dct2(luminance(img)[..., None])[..., 0]) + 1e-6)
    sub = images[::10].astype(np.float64) / 255.0
    mean = np.mean([np.log10(np.abs(dct2(luminance(im)[..., None])[..., 0]) + 1e-6) for im in sub], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    theta = np.linspace(0, np.pi / 2, 200)
    for ax, spec, title in [(axes[0], one, "One image"), (axes[1], mean, "Mean over 100 images")]:
        im = ax.imshow(spec, cmap="magma", vmin=-4, vmax=np.percentile(spec, 99.9), origin="upper")
        for edge in BAND_EDGES[1:-1]:
            rad = edge * 224
            ax.plot(rad * np.sin(theta), rad * np.cos(theta), color="white", linewidth=1)
        # label the bands that are big enough to read; B1-B2 are the tiny arcs at the corner
        for k in range(2, 6):
            lo, hi = BAND_EDGES[k], min(BAND_EDGES[k + 1], 1.0)
            mid = 0.5 * (lo + hi) * 224 / np.sqrt(2)
            ax.text(mid, mid, BAND_NAMES[k], color="white", fontsize=9, ha="center", va="center")
        ax.set_xlim(0, 223)
        ax.set_ylim(223, 0)
        style(ax, title, "horizontal frequency index v", "vertical frequency index u")
        fig.colorbar(im, ax=ax, fraction=0.046, label="log10 |coefficient|")
    fig.suptitle("DCT spectrum of luminance: low frequencies at top-left, white arcs are band edges "
                 "(B1 and B2 are the two smallest arcs in the corner)", fontsize=10, color=MUTED)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_energy(E, out):
    share = 100 * E / E.sum(axis=1, keepdims=True)
    per_coef = E / (3 * BAND_SIZES)[None, :]
    x = np.arange(6)
    labels = [f"{n}\n{period_label(k)}" for k, n in enumerate(BAND_NAMES)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))

    m = share.mean(axis=0)
    lo, hi = np.percentile(share, [10, 90], axis=0)
    axes[0].bar(x, m, width=0.6, color=BLUE)
    axes[0].errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK, capsize=3, linewidth=1)
    for xi, v, top in zip(x, m, hi):
        axes[0].text(xi, top + 1.5, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    axes[0].set_xticks(x, labels)
    axes[0].grid(axis="y", color=GRID)
    axes[0].set_axisbelow(True)
    style(axes[0], "Share of non-DC energy per band (mean, 10th–90th percentile)", "", "% of energy")

    pm = per_coef.mean(axis=0)
    plo, phi = np.percentile(per_coef, [10, 90], axis=0)
    axes[1].errorbar(x, pm, yerr=[pm - plo, phi - pm], fmt="o", color=BLUE, ecolor=INK,
                     markersize=8, capsize=3, linewidth=1)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, labels)
    axes[1].grid(axis="y", color=GRID, which="both")
    axes[1].set_axisbelow(True)
    style(axes[1], "Mean energy per coefficient (log scale)", "", "energy per coefficient")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return share, per_coef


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

    fig_band_images(img, fig_dir / "dct_band_images.png")
    fig_spectrum(img, images, fig_dir / "dct_spectrum.png")

    print("Computing band energies for all images...")
    E = band_energy_batch(images)
    with open(res_dir / "dct_band_energy.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index"] + [f"energy_{n}" for n in BAND_NAMES])
        for i, row in enumerate(E):
            w.writerow([i] + [f"{v:.6e}" for v in row])
    share, per_coef = fig_energy(E, fig_dir / "dct_band_energy.png")

    # Removing a band entirely adds MSE = band energy / N_pixels. If that is below the
    # target MSE, attenuation can never reach that PSNR (Week 3 will skip those pairs).
    print(f"\n{'band':<5}{'period':>11}{'coeffs':>8}{'energy %':>10}"
          f"{'removal PSNR':>14}{'reach 30 dB':>13}{'reach 35 dB':>13}")
    for k, n in enumerate(BAND_NAMES):
        removal_psnr = 10 * np.log10(N_PIXELS / E[:, k])
        print(f"{n:<5}{period_label(k):>11}{BAND_SIZES[k]:>8}{share[:, k].mean():>9.1f}%"
              f"{np.median(removal_psnr):>11.1f} dB"
              f"{100 * np.mean(removal_psnr <= 30):>12.0f}%{100 * np.mean(removal_psnr <= 35):>12.0f}%")
    print("\n'removal PSNR' = PSNR after deleting the whole band (median over images).")
    print("'reach X dB' = share of images where removing the band can bring PSNR down to X dB.")
    print("\nSaved figures/dct_band_images.png, dct_spectrum.png, dct_band_energy.png "
          "and results/dct_band_energy.csv")


if __name__ == "__main__":
    main()
