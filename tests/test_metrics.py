"""
Sat 7 Nov checks for metrics.py (and, optionally, drift with the real models).

Run from the project root:
    python tests/test_metrics.py                # maths checks, seconds, no GPU
    python tests/test_metrics.py --with-models  # + drift sanity checks on 20 real images
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metrics import accuracy, drift, flip_rate, psnr, r_cs, ssim  # noqa: E402
from perturb import SEVERITIES, gaussian_noise, jpeg, perturb_batch, to_float  # noqa: E402

counts = {"PASS": 0, "FAIL": 0}


def check(cond, msg, detail=""):
    counts["PASS" if cond else "FAIL"] += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}" + ("" if cond else f" -> {detail}"))


def maths_checks(images):
    print("\n== Metric maths ==")
    img = to_float(images[0])

    check(psnr(img, img) == float("inf"), "PSNR of identical images is inf")
    shifted = np.clip(img + 0.1, 0, 1)
    flat = np.full_like(img, 0.4)
    check(abs(psnr(flat, flat + 0.1) - 20.0) < 1e-6, "PSNR of a 0.1 offset is exactly 20 dB",
          f"{psnr(flat, flat + 0.1)}")
    ref = peak_signal_noise_ratio(img.astype(np.float64), shifted.astype(np.float64), data_range=1.0)
    check(abs(psnr(img, shifted) - ref) < 1e-6, "PSNR matches scikit-image's implementation")

    check(abs(ssim(img, img) - 1.0) < 1e-9, "SSIM of identical images is 1")
    s = [ssim(img, perturb_batch(images[0:1], 0, "defocus_blur", l)[0]) for l in range(1, 6)]
    check(all(a > b for a, b in zip(s, s[1:])), "SSIM falls as blur grows", [round(v, 3) for v in s])
    check(all(0 < v < 1 for v in s), "SSIM stays in (0, 1) for perturbed images")

    rng = np.random.default_rng(0)
    e = rng.normal(size=(5, 16))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    check(np.allclose(drift(e, e), 0, atol=1e-12), "drift of identical embeddings is 0")
    check(np.allclose(drift(e, -e), 2), "drift of opposite embeddings is 2")
    x, y = np.eye(2)[None, 0], np.eye(2)[None, 1]
    check(np.allclose(drift(x, y), 1), "drift of orthogonal embeddings is 1")
    cos = np.sum(e[:4] * e[1:], axis=1)
    paper_rcs = (1 - cos) / 2                       # Liu et al. eq. (6) for K = {clean, perturbed}
    check(np.allclose(r_cs(drift(e[:4], e[1:])), paper_rcs), "drift / 2 equals the paper's R_cs")

    check(flip_rate([0, 1, 2, 3], [0, 1, 0, 0]) == 0.5, "flip rate counts changed predictions")
    check(accuracy([0, 1, 2, 3], [0, 1, 2, 0]) == 0.75, "accuracy counts correct predictions")


def model_checks(images, n=20):
    print(f"\n== Drift sanity checks on {n} real images (loads models) ==")
    import torch
    from models import load_clip, load_dino

    sub = images[:1000:1000 // n][:n]
    clean = sub.astype(np.float32) / 255.0
    for name, loader in [("CLIP", lambda: load_clip()[0]), ("DINOv2", load_dino)]:
        enc = loader()
        e_clean = enc.embed(sub)

        zero = np.stack([gaussian_noise(c, 0.0, np.random.default_rng(0)) for c in clean])
        d0 = drift(e_clean, enc.embed(zero)).max()
        check(d0 < 1e-6, f"{name}: noise with sigma = 0 gives drift 0", f"max {d0:.2e}")

        q95 = np.stack([jpeg(c, 95) for c in clean])
        d95 = drift(e_clean, enc.embed(q95)).mean()
        d_l1 = drift(e_clean, enc.embed(perturb_batch(sub, 0, "jpeg", 1))).mean()
        check(d95 < d_l1, f"{name}: JPEG quality 95 drifts less than quality 70",
              f"{d95:.4f} vs {d_l1:.4f}")

        print(f"       mean drift per level ({name}):")
        for pert in SEVERITIES:
            means = [drift(e_clean, enc.embed(perturb_batch(sub, 0, pert, l))).mean() for l in range(1, 6)]
            print(f"         {pert:<15} " + "  ".join(f"{m:.4f}" for m in means))
            check(means[-1] > means[0], f"{name}: {pert} drift at level 5 exceeds level 1")
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--with-models", action="store_true")
    args = parser.parse_args()

    images = np.load(Path(args.data) / "images.npy")
    maths_checks(images)
    if args.with_models:
        model_checks(images)
    print(f"\nSummary: {counts['PASS']} passed, {counts['FAIL']} failed")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
