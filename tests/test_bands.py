"""
Tue 10 / Wed 11 Nov checks for the DCT bands.

Run from the project root:
    python tests/test_bands.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bands import (BAND_EDGES, BAND_NAMES, BAND_SIZES, band_components,  # noqa: E402
                   band_energy, band_masks, dct2, dc_mask, idct2, radial_frequency)

counts = {"PASS": 0, "FAIL": 0}


def check(cond, msg, detail=""):
    counts["PASS" if cond else "FAIL"] += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}" + ("" if cond else f" -> {detail}"))


def main():
    images = np.load(ROOT / "data" / "images.npy")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(images), size=5, replace=False)
    imgs = [images[i].astype(np.float64) / 255.0 for i in idx]

    print("== Band masks ==")
    masks = band_masks()
    cover = masks.sum(axis=0) + dc_mask()
    check(np.all(cover == 1), "bands + DC cover every coefficient exactly once",
          f"min {cover.min()}, max {cover.max()}")
    check(not masks[:, 0, 0].any(), "DC coefficient is in no band")
    check(BAND_SIZES.tolist() == [42, 123, 474, 1876, 7440, 40220], "band sizes per channel",
          BAND_SIZES.tolist())
    r = radial_frequency()
    for k, m in enumerate(masks):
        lo, hi = BAND_EDGES[k], BAND_EDGES[k + 1]
        ok = np.all((r[m] >= lo) & (r[m] < hi))
        check(ok, f"{BAND_NAMES[k]} holds only r in [{lo:.4f}, {hi:.4f})")

    print("\n== Transform ==")
    for img in imgs[:2]:
        err = np.abs(idct2(dct2(img)) - img).max()
        check(err < 1e-10, "inverse DCT returns the original image", f"max error {err:.1e}")
        e_pix, e_coef = np.sum(img ** 2), np.sum(dct2(img) ** 2)
        check(abs(e_pix - e_coef) / e_pix < 1e-10, "Parseval: pixel energy = coefficient energy")
        noise = rng.normal(0, 0.01, size=img.shape)
        e1, e2 = np.sum(noise ** 2), np.sum(dct2(noise) ** 2)
        check(abs(e1 - e2) / e1 < 1e-10, "Parseval holds for added noise (basis of matched PSNR)")

    print("\n== Band decomposition ==")
    for img in imgs:
        dc, parts = band_components(img)
        err = np.abs(dc + sum(parts) - img).max()
        check(err < 1e-10, "DC + all band images sum to the original", f"max error {err:.1e}")
    dc, parts = band_components(imgs[0])
    check(all(abs(p.mean()) < 1e-10 for p in parts), "every band image has zero mean")
    check(np.allclose(dc, imgs[0].mean(axis=(0, 1))), "DC part is the per-channel mean colour")
    e = band_energy(imgs[0])
    total_ac = np.sum(dct2(imgs[0]) ** 2) - np.sum(dct2(imgs[0])[0, 0] ** 2)
    check(abs(e.sum() - total_ac) / total_ac < 1e-10, "band energies sum to the total non-DC energy")

    print("\n== Known-frequency test ==")
    # A pure cosine with period 2/r pixels must land in the band containing r.
    yy = np.arange(224)[:, None] * np.ones((1, 224))
    for r_test, expect in [(0.02, 0), (0.09, 2), (0.4, 4), (0.8, 5)]:
        u = r_test * 224
        if abs(u - round(u)) > 1e-9:
            u = round(u)
            r_test = u / 224
        wave = 0.5 + 0.25 * np.cos(np.pi * u * (2 * yy + 1) / (2 * 224))   # exactly DCT row u
        img = np.repeat(wave[..., None], 3, axis=2)
        e = band_energy(img)
        check(int(np.argmax(e)) == expect and e[expect] / e.sum() > 0.999,
              f"cosine with period {2 / r_test:.1f} px lands only in {BAND_NAMES[expect]}",
              f"energies {np.round(e / e.sum(), 4)}")

    print(f"\nSummary: {counts['PASS']} passed, {counts['FAIL']} failed")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
