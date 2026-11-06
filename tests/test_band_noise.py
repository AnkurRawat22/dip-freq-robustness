"""
Fri 13 Nov checks for band-limited noise.

Run from the project root:
    python tests/test_band_noise.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from band_noise import (PSNR_LEVELS, SNR_LEVELS, TRANSFORMS, add_band_noise,  # noqa: E402
                        band_noise_batch, target_energy, unit_band_noise, white_noise)
from metrics import psnr  # noqa: E402

counts = {"PASS": 0, "FAIL": 0}


def check(cond, msg, detail=""):
    counts["PASS" if cond else "FAIL"] += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}" + ("" if cond else f" -> {detail}"))


def raw_psnr(img, raw):
    return 10 * np.log10(1.0 / np.mean((raw - img) ** 2))


def main():
    images = np.load(ROOT / "data" / "images.npy")
    i = 7
    img = images[i].astype(np.float64) / 255.0
    w = white_noise(i)

    for tname, t in TRANSFORMS.items():
        print(f"\n== {tname.upper()} bands ==")
        masks, names = t["masks"], t["names"]
        for b, name in enumerate(names):
            n = unit_band_noise(w, tname, b)
            coef = t["forward"](n)
            outside = np.sqrt(np.sum(coef[~masks[b]] ** 2))
            check(outside < 1e-9, f"{name}: noise lies only inside its band", f"energy outside {outside:.1e}")
            check(np.abs(n.mean(axis=(0, 1))).max() < 1e-12, f"{name}: noise has zero mean (no brightness change)")

            ok_psnr = all(abs(raw_psnr(img, add_band_noise(img, n, target_energy(img, tname, b, "psnr", L))[1]) - L)
                          < 1e-9 for L in PSNR_LEVELS)
            check(ok_psnr, f"{name}: PSNR before clipping is exactly 35 / 30 / 25 dB")

            e_band = t["energy"](img)[b]
            snrs = []
            for L in SNR_LEVELS:
                _, raw = add_band_noise(img, n, target_energy(img, tname, b, "snr", L))
                snrs.append(10 * np.log10(e_band / np.sum((raw - img) ** 2)))
            check(np.allclose(snrs, SNR_LEVELS, atol=1e-9), f"{name}: in-band SNR is exactly 15 / 10 / 5 dB",
                  np.round(snrs, 4))

    print("\n== Pairing and reproducibility ==")
    a = band_noise_batch(images[:4], 0, "dct", 3, "psnr", 30)
    b = band_noise_batch(images[2:4], 2, "dct", 3, "psnr", 30)
    check(np.array_equal(a[2:], b), "noise for an image does not depend on how it is batched")
    n30 = unit_band_noise(white_noise(0), "dct", 3)
    check(np.allclose(n30, unit_band_noise(white_noise(0), "dct", 3)), "same image gives the same noise on rerun")
    check(not np.allclose(white_noise(0), white_noise(1)), "different images get different noise")
    out = band_noise_batch(images[:3], 0, "dwt", 0, "snr", 5)
    check(out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1, "output is float32 in [0, 1]")

    print("\n== Effect of clipping on actual PSNR (20 images; target 30 dB) ==")
    sub = images[:1000:50]
    for tname, t in TRANSFORMS.items():
        row = []
        for b in range(len(t["names"])):
            pert = band_noise_batch(sub, 0, tname, b, "psnr", 30)
            row.append(np.mean([psnr(c.astype(np.float64) / 255.0, p) for c, p in zip(sub, pert)]))
        print(f"  {tname.upper()}: " + "  ".join(f"{n} {v:.2f}" for n, v in zip(t["names"], row)))
        check(all(30 <= v < 31.5 for v in row), f"{tname.upper()}: actual PSNR stays within 1.5 dB above target",
              np.round(row, 2))

    print(f"\nSummary: {counts['PASS']} passed, {counts['FAIL']} failed")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
