"""
Thu 12 Nov checks for the DWT bands.

Run from the project root:
    python tests/test_dwt.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bands import (DWT_BAND_NAMES, DWT_BAND_SIZES, dwt_band_energy,  # noqa: E402
                   dwt_band_masks, dwt_components, dwt_forward, dwt_inverse)

counts = {"PASS": 0, "FAIL": 0}


def check(cond, msg, detail=""):
    counts["PASS" if cond else "FAIL"] += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}" + ("" if cond else f" -> {detail}"))


def main():
    images = np.load(ROOT / "data" / "images.npy")
    rng = np.random.default_rng(0)
    imgs = [images[i].astype(np.float64) / 255.0 for i in rng.choice(len(images), size=5, replace=False)]

    print("== Transform ==")
    arr = dwt_forward(imgs[0])
    check(arr.shape == (224, 224, 3), "periodization gives exactly 224 x 224 x 3 coefficients", str(arr.shape))
    for img in imgs[:2]:
        err = np.abs(dwt_inverse(dwt_forward(img)) - img).max()
        check(err < 1e-10, "inverse DWT returns the original image", f"max error {err:.1e}")
        e_pix, e_coef = np.sum(img ** 2), np.sum(dwt_forward(img) ** 2)
        check(abs(e_pix - e_coef) / e_pix < 1e-10, "Parseval: pixel energy = coefficient energy",
              f"ratio {e_coef / e_pix:.6f}")
        noise = rng.normal(0, 0.01, size=img.shape)
        e1, e2 = np.sum(noise ** 2), np.sum(dwt_forward(noise) ** 2)
        check(abs(e1 - e2) / e1 < 1e-10, "Parseval holds for added noise (basis of matched PSNR)")

    print("\n== Band masks ==")
    masks = dwt_band_masks()
    check(np.all(masks.sum(axis=0) == 1), "bands cover every coefficient exactly once")
    check(DWT_BAND_SIZES.tolist() == [784, 2352, 9408, 37632], "band sizes per channel", DWT_BAND_SIZES.tolist())
    const = np.full((224, 224, 3), 0.3)
    c = dwt_forward(const)
    check(np.abs(c[~masks[0]]).max() < 1e-12, "a constant image puts all its energy in A3 (DC lives in A3)")

    print("\n== Band decomposition ==")
    for img in imgs:
        dc, parts = dwt_components(img)
        err = np.abs(dc + sum(parts) - img).max()
        check(err < 1e-10, "DC + all band images sum to the original", f"max error {err:.1e}")
    dc, parts = dwt_components(imgs[0])
    check(all(np.abs(p.mean(axis=(0, 1))).max() < 1e-10 for p in parts), "every band image has zero mean")
    check(np.allclose(dc, imgs[0].mean(axis=(0, 1))), "DC part is the per-channel mean colour")
    e = dwt_band_energy(imgs[0])
    centred = imgs[0] - imgs[0].mean(axis=(0, 1))
    check(abs(e.sum() - np.sum(centred ** 2)) / np.sum(centred ** 2) < 1e-10,
          "band energies sum to the total non-DC energy")

    print("\n== Known-frequency test (wavelets leak more than the DCT, so > 60% is the bar) ==")
    y = np.arange(224)[:, None] * np.ones((1, 224))
    for period, expect in [(3, 3), (6, 2), (12, 1), (48, 0)]:
        img = np.repeat((0.5 + 0.25 * np.cos(2 * np.pi * y / period))[..., None], 3, axis=2)
        e = dwt_band_energy(img)
        share = e / e.sum()
        check(int(np.argmax(e)) == expect and share[expect] > 0.6,
              f"cosine with period {period} px lands mostly in {DWT_BAND_NAMES[expect]} "
              f"({100 * share[expect]:.0f}%)", f"shares {np.round(share, 3)}")

    print(f"\nSummary: {counts['PASS']} passed, {counts['FAIL']} failed")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
