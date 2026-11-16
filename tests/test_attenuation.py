"""
Tue 17 Nov checks for YOUR attenuation code (src/attenuation.py).

Run from the project root:
    python tests/test_attenuation.py

Each check tells you what it expects. Fix your code until everything passes.
"""

import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from attenuation import attenuate, attenuation_alpha  # noqa: E402
from band_noise import TRANSFORMS  # noqa: E402
from metrics import psnr  # noqa: E402

counts = {"PASS": 0, "FAIL": 0}
N = 3 * 224 * 224


def check(cond, msg, detail=""):
    counts["PASS" if cond else "FAIL"] += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}" + ("" if cond else f"\n        -> {detail}"))


def safe(fn, msg):
    try:
        fn()
    except NotImplementedError as e:
        counts["FAIL"] += 1
        print(f"[FAIL] {msg}\n        -> not written yet ({e})")
    except Exception as e:  # show the student where their code crashed
        counts["FAIL"] += 1
        print(f"[FAIL] {msg}\n        -> crashed: {type(e).__name__}: {e}")
        traceback.print_exc(limit=2)


def main():
    images = np.load(ROOT / "data" / "images.npy")
    img = images[7].astype(np.float64) / 255.0

    for tname, t in TRANSFORMS.items():
        print(f"\n== {tname.upper()} ==")
        for b, name in enumerate(t["names"]):
            def run(b=b, name=name):
                e_b = t["energy"](img)[b]

                out0 = attenuate(img, tname, b, 0.0)
                check(isinstance(out0, np.ndarray) and out0.dtype == np.float32 and out0.shape == img.shape,
                      f"{name}: returns a float32 array of shape (224, 224, 3)",
                      f"got {type(out0).__name__} {getattr(out0, 'dtype', '')} {getattr(out0, 'shape', '')}")
                check(np.abs(out0 - img).max() < 1e-5, f"{name}: alpha = 0 leaves the image unchanged",
                      f"max change {np.abs(out0 - img).max():.2e}")

                out1 = attenuate(img, tname, b, 1.0)
                left = t["energy"](out1.astype(np.float64))[b] / e_b
                check(left < 0.02, f"{name}: alpha = 1 removes (almost) all of the band's energy",
                      f"{100 * left:.1f}% of the band's energy is still there (clipping can leave a little)")

                # Squeeze the image into [0.2, 0.8] so clipping can't happen here: clipping saturated
                # pixels leaks a little energy into other bands, which is not what this check is about.
                mid = 0.2 + 0.6 * img
                out_half = attenuate(mid, tname, b, 0.5)
                others = [k for k in range(len(t["names"])) if k != b]
                e_before = t["energy"](mid)[others]
                e_after = t["energy"](out_half.astype(np.float64))[others]
                rel = np.abs(e_after - e_before) / e_before
                check(rel.max() < 1e-3, f"{name}: attenuating it leaves the other bands unchanged (no clipping)",
                      f"another band's energy changed by {100 * rel.max():.2f}%")
                dc_shift = np.abs(out_half.astype(np.float64).mean(axis=(0, 1)) - mid.mean(axis=(0, 1))).max()
                check(dc_shift < 1e-4, f"{name}: mean colour (DC) is not changed",
                      f"mean colour moved by {dc_shift:.2e}")

                for P in (35, 30):
                    a = attenuation_alpha(img, tname, b, P)
                    expect = np.sqrt(10 ** (-P / 10) * N / e_b)
                    check(np.isclose(a, expect, rtol=1e-6),
                          f"{name}: alpha for {P} dB is sqrt(MSE_target x N / E_b) = {expect:.4f}",
                          f"your alpha {a!r}")
                    if a <= 1:
                        out = attenuate(img, tname, b, a)
                        got = psnr(img, out)
                        check(P - 0.05 <= got < P + 1.0, f"{name}: attenuating with that alpha gives about {P} dB",
                              f"PSNR {got:.2f} dB (clipping may raise it slightly, never lower it much)")
            safe(run, f"{name}: your functions ran without crashing")

    print("\n== A band too weak to reach the target ==")

    def weak():
        yy, xx = np.mgrid[0:224, 0:224] / 223.0
        smooth = np.stack([0.3 + 0.4 * xx, 0.3 + 0.4 * yy, 0.5 + 0.0 * xx], axis=-1)   # almost no fine detail
        a = attenuation_alpha(smooth, "dct", 5, 35)
        check(a > 1, "B6 of a smooth gradient needs alpha > 1, and alpha is returned as is (not capped at 1)",
              f"your alpha {a!r}; the caller decides to skip pairs with alpha > 1")
    safe(weak, "attenuation_alpha handles a nearly empty band")

    print(f"\nSummary: {counts['PASS']} passed, {counts['FAIL']} failed")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
