"""
Fri 13 Nov visual check: one image with noise in each band, at matched PSNR and matched in-band SNR.

Run from the project root:
    python src/preview_band_noise.py              # image 0
    python src/preview_band_noise.py --index 512

Writes figures/band_noise_psnr.png and figures/band_noise_snr.png (DCT bands; rows = level,
columns = band) and prints mean actual PSNR and SSIM per band over 50 images, for both
transforms. Equal PSNR with very different SSIM is expected, and is part of the story.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from band_noise import PSNR_LEVELS, SNR_LEVELS, TRANSFORMS, band_noise_batch
from metrics import psnr, ssim

INK, MUTED = "#1f1f1e", "#6b6a64"


def grid(images, i, mode, levels, out):
    names = TRANSFORMS["dct"]["names"]
    clean = images[i].astype(np.float64) / 255.0
    fig, axes = plt.subplots(len(levels), len(names), figsize=(2.3 * len(names), 2.55 * len(levels)),
                             layout="constrained")
    unit = "dB" if mode == "psnr" else "dB in-band SNR"
    for r, L in enumerate(levels):
        for b, name in enumerate(names):
            pert = band_noise_batch(images[i:i + 1], i, "dct", b, mode, L)[0]
            ax = axes[r, b]
            ax.imshow(pert)
            ax.set_title(f"{name}, {L} {unit}\nPSNR {psnr(clean, pert):.1f}, SSIM {ssim(clean, pert):.2f}",
                         fontsize=8, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
    label = "matched PSNR" if mode == "psnr" else "matched in-band SNR"
    fig.suptitle(f"Noise in one DCT band at a time, {label} (columns: coarse B1 to fine B6)",
                 fontsize=10, color=MUTED)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    images = np.load(Path(args.data) / "images.npy")
    Path("figures").mkdir(exist_ok=True)
    grid(images, args.index, "psnr", PSNR_LEVELS, Path("figures") / "band_noise_psnr.png")
    grid(images, args.index, "snr", SNR_LEVELS, Path("figures") / "band_noise_snr.png")
    print("Saved figures/band_noise_psnr.png and figures/band_noise_snr.png")

    sub = images[:1000:20]
    clean = sub.astype(np.float64) / 255.0
    for mode, L in [("psnr", 30), ("snr", 10)]:
        print(f"\nMean over 50 images, {'target PSNR 30 dB' if mode == 'psnr' else 'in-band SNR 10 dB'}:")
        for tname, t in TRANSFORMS.items():
            p_row, s_row = [], []
            for b in range(len(t["names"])):
                pert = band_noise_batch(sub, 0, tname, b, mode, L)
                p_row.append(np.mean([psnr(c, p) for c, p in zip(clean, pert)]))
                s_row.append(np.mean([ssim(c, p) for c, p in zip(clean, pert)]))
            print(f"  {tname.upper()} PSNR  " + "  ".join(f"{n}:{v:6.2f}" for n, v in zip(t["names"], p_row)))
            print(f"  {tname.upper()} SSIM  " + "  ".join(f"{n}:{v:6.3f}" for n, v in zip(t["names"], s_row)))


if __name__ == "__main__":
    main()
