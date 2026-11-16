"""
Sun 22 Nov: sensitivity check. Do the band rankings depend on choices we made?

  1. 3 DCT bands instead of 6 (octaves merged in pairs):
       B12 = B1+B2 (> 32 px),  B34 = B3+B4 (8-32 px),  B56 = B5+B6 (< 8 px)
  2. The haar wavelet instead of db2 (same 3-level periodized DWT, same A3/D3/D2/D1 layout).

Only the two headline settings are rerun: matched PSNR 30 dB and matched in-band SNR 10 dB,
on all 1,000 images, with the SAME white-noise fields as the main run (same seed), so the
comparison is paired with the main results.

Run from the project root (after run_band_noise.py):
    python src/run_sensitivity.py --n 50     # quick trial (~1 min)
    python src/run_sensitivity.py            # full run (~10 min); resumable like the others

Writes
  results/sensitivity_results.csv            same columns as band_noise_results.csv
  figures/sensitivity_wavelet.png            db2 vs haar, both models, both settings
  figures/sensitivity_dct3.png               3 merged DCT bands, both models, both settings
and prints the band rankings next to the main run's, with "same order: yes/no".
"""

import argparse
import csv
import time
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pywt
from scipy.stats import wilcoxon

import band_noise
import run_band_noise as rbn
from analyze_band_noise import ALPHA, MODEL_NAME, MUTED, boot_ci, holm, inter_image_drift, style
from bands import (DWT_LEVEL, DWT_MODE, _pack, _unpack, band_energy, band_masks, dct2, dwt_band_masks,
                   idct2)
from metrics import drift
from models import load_clip, load_dino, zero_shot_predict

MODELS = ["clip", "dino"]
SETTINGS = [("psnr", 30), ("snr", 10)]
SETTING_TITLE = {("psnr", 30): "matched PSNR 30 dB", ("snr", 10): "matched in-band SNR 10 dB"}

# ---- variant 1: 3 merged DCT bands ----
DCT3_EDGES = (0.0, 1 / 16, 1 / 4, np.inf)
DCT3_MASKS = band_masks(edges=DCT3_EDGES)
DCT3_NAMES = ("B12", "B34", "B56")
DCT3_LABELS = ["B1+B2\n>32 px", "B3+B4\n8–32 px", "B5+B6\n<8 px"]


def dct3_energy(img):
    return band_energy(img, DCT3_MASKS)


# ---- variant 2: haar wavelet ----
def haar_forward(img):
    return _pack(pywt.wavedec2(np.asarray(img, dtype=np.float64), "haar", mode=DWT_MODE,
                               level=DWT_LEVEL, axes=(0, 1)))


def haar_inverse(arr):
    return pywt.waverec2(_unpack(arr), "haar", mode=DWT_MODE, axes=(0, 1))


HAAR_MASKS = dwt_band_masks()


def haar_energy(img):
    img = np.asarray(img, dtype=np.float64)
    sq = haar_forward(img - img.mean(axis=(0, 1))) ** 2
    return np.array([sq[m].sum() for m in HAAR_MASKS])


# Register the variants so band_noise's functions (projection, exact energy matching) work unchanged.
band_noise.TRANSFORMS["dct3"] = {"forward": dct2, "inverse": idct2, "masks": DCT3_MASKS,
                                 "names": DCT3_NAMES, "energy": dct3_energy}
band_noise.TRANSFORMS["haar"] = {"forward": haar_forward, "inverse": haar_inverse, "masks": HAAR_MASKS,
                                 "names": ("A3", "D3", "D2", "D1"), "energy": haar_energy}
rbn.SETTINGS = SETTINGS          # run_band_noise.run_part reads this list; we only need two settings


# ---------------------------------------------------------------- run
def run(args):
    data, res = Path(args.data), Path(args.results)
    suffix = "" if args.n == 1000 else f"_n{args.n}"
    part_dir = res / f"sensitivity{suffix}"
    part_dir.mkdir(parents=True, exist_ok=True)

    images = np.load(data / "images.npy")[:args.n]
    labels = np.load(data / "labels.npy")[:args.n]
    e_clean = {m: np.load(res / f"emb_clean_{m}.npy")[:args.n] for m in MODELS}
    text_emb = np.load(res / "text_emb_clip.npy")
    pred_clean = zero_shot_predict(e_clean["clip"], text_emb)

    print("Loading models...")
    encoders = {"clip": load_clip()[0], "dino": load_dino()}
    for m, enc in encoders.items():
        d = drift(e_clean[m][:8], enc.embed(images[:8])).max()
        if d > 1e-5:
            raise SystemExit(f"{m}: cached clean embeddings differ from a fresh run (drift {d:.1e}); "
                             f"rerun src/run_clean.py")

    parts = [(t, b) for t in ["dct3", "haar"] for b in range(len(band_noise.TRANSFORMS[t]["names"]))]
    t_start, done_now = time.time(), 0
    print(f"\n{'setting':<22}{'PSNR':>7}{'SSIM':>7}{'SNRin':>8}{'drift CLIP':>11}{'drift DINO':>11}"
          f"{'acc':>7}{'flip':>7}")
    for tname, b in parts:
        band = band_noise.TRANSFORMS[tname]["names"][b]
        csv_path = part_dir / f"{tname}_{band}.csv"
        if csv_path.exists() and not args.overwrite:
            print(f"  {tname}_{band}: already done, skipping")
            continue
        rows, _ = rbn.run_part(tname, b, images, labels, e_clean, pred_clean, text_emb, encoders, args)
        tmp = csv_path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(rbn.FIELDS)
            w.writerows(rows)
        tmp.replace(csv_path)
        done_now += 1
        print(f"  -> {tname}_{band} saved ({(time.time() - t_start) / 60:.1f} min so far)\n")

    out = res / f"sensitivity_results{suffix}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(rbn.FIELDS)
        for tname, b in parts:
            with open(part_dir / f"{tname}_{band_noise.TRANSFORMS[tname]['names'][b]}.csv", newline="") as src:
                r = csv.reader(src)
                next(r)
                w.writerows(r)
    print(f"Done in {(time.time() - t_start) / 60:.1f} min. Results in {out}")
    return out


# ---------------------------------------------------------------- analysis
def load_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def per_band(rows, tname, mode, level, model, names, norm):
    """{band: normalized drift array ordered by image index}"""
    out = {}
    for b in names:
        sel = [r for r in rows if r["transform"] == tname and r["band"] == b and r["mode"] == mode
               and int(r["level"]) == level]
        sel.sort(key=lambda r: int(r["index"]))
        out[b] = np.array([float(r[f"drift_{model}"]) for r in sel]) / norm
    return out


def ranking(vals):
    names = list(vals)
    pairs = list(combinations(names, 2))
    padj = holm([wilcoxon(vals[a], vals[b]).pvalue for a, b in pairs])
    sig = {}
    for (a, b), pa in zip(pairs, padj):
        sig[(a, b)] = sig[(b, a)] = pa < ALPHA
    order = sorted(names, key=lambda b: -vals[b].mean())
    text = order[0]
    for prev, cur in zip(order, order[1:]):
        text += (" > " if sig[(prev, cur)] else " ≈ ") + cur
    # direction of every significant pair: +1 if a > b, -1 if a < b (pairs that are not significant are left out)
    signed = {(a, b): np.sign(vals[a].mean() - vals[b].mean()) for a, b in pairs if sig[(a, b)]}
    return text, signed


def reversals(signed1, signed2):
    """Pairs significantly ordered one way in one run and significantly the other way in the other."""
    return [pair for pair, s in signed1.items() if pair in signed2 and signed2[pair] == -s]


def analyse(sens_csv, main_csv, res, figs, n):
    norm = {m: inter_image_drift(np.load(res / f"emb_clean_{m}.npy")[:n]) for m in MODELS}
    sens, main = load_rows(sens_csv), load_rows(main_csv)
    main = [r for r in main if int(r["index"]) < n]
    rng = np.random.default_rng(0)
    dwt_names = ("A3", "D3", "D2", "D1")

    print("\n== Wavelet: db2 (main run) vs haar ('>' significant, '≈' not; paired Wilcoxon, Holm) ==")
    print("   'consistent' = no pair of bands is significantly ordered one way with db2 and the other way with haar")
    wav = {}
    for mode, L in SETTINGS:
        for m in MODELS:
            a = per_band(main, "dwt", mode, L, m, dwt_names, norm[m])
            h = per_band(sens, "haar", mode, L, m, dwt_names, norm[m])
            ta, sa = ranking(a)
            th, sh = ranking(h)
            wav[(mode, L, m)] = (a, h)
            rev = reversals(sa, sh)
            verdict = "consistent" if not rev else "REVERSED: " + ", ".join(f"{x}/{y}" for x, y in rev)
            print(f"  {SETTING_TITLE[(mode, L)]:<26} {MODEL_NAME[m]:<16} db2: {ta:<22} haar: {th:<22} {verdict}")

    print("\n== DCT: 6 octave bands (main run) vs 3 merged bands ==")
    dct3 = {}
    for mode, L in SETTINGS:
        for m in MODELS:
            six = per_band(main, "dct", mode, L, m, tuple(f"B{i}" for i in range(1, 7)), norm[m])
            three = per_band(sens, "dct3", mode, L, m, DCT3_NAMES, norm[m])
            t6, _ = ranking(six)
            t3, _ = ranking(three)
            dct3[(mode, L, m)] = three
            print(f"  {SETTING_TITLE[(mode, L)]:<26} {MODEL_NAME[m]:<16} 6 bands: {t6:<34} 3 bands: {t3}")

    # Figure 1: db2 vs haar
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharey="row", layout="constrained")
    x = np.arange(4)
    for r, (mode, L) in enumerate(SETTINGS):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            a, h = wav[(mode, L, m)]
            for vals, lab, col, mk in [(a, "db2 (main run)", "#2a78d6", "o"), (h, "haar", "#e87ba4", "s")]:
                mean = np.array([vals[b].mean() for b in dwt_names])
                ci = np.array([boot_ci(vals[b], rng) for b in dwt_names])
                ax.errorbar(x, mean, yerr=[mean - ci[:, 0], ci[:, 1] - mean], color=col, marker=mk,
                            markersize=7, markeredgecolor="white", linewidth=2, capsize=3, label=lab)
            ax.set_xticks(x, ["A3\n>16 px", "D3\n8–16", "D2\n4–8", "D1\n2–4 px"])
            ax.set_ylim(bottom=0)
            style(ax, f"{MODEL_NAME[m]} · {SETTING_TITLE[(mode, L)]}", "", "Normalized drift" if c == 0 else "")
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Does the wavelet matter? Same images, same noise fields, db2 vs haar (mean, 95% CI)",
                 fontsize=10, color=MUTED)
    fig.savefig(figs / "sensitivity_wavelet.png", dpi=150)
    plt.close(fig)

    # Figure 2: 3 merged DCT bands
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")   # own y-scale per setting
    x = np.arange(3)
    for ax, (mode, L) in zip(axes, SETTINGS):
        for m, col, mk in [("clip", "#2a78d6", "o"), ("dino", "#eb6834", "s")]:
            vals = dct3[(mode, L, m)]
            mean = np.array([vals[b].mean() for b in DCT3_NAMES])
            ci = np.array([boot_ci(vals[b], rng) for b in DCT3_NAMES])
            ax.errorbar(x, mean, yerr=[mean - ci[:, 0], ci[:, 1] - mean], color=col, marker=mk, markersize=7,
                        markeredgecolor="white", linewidth=2, capsize=3, label=MODEL_NAME[m])
        ax.set_xticks(x, DCT3_LABELS)
        ax.set_ylim(bottom=0)
        style(ax, f"3 DCT bands · {SETTING_TITLE[(mode, L)]}", "", "Normalized drift")
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(figs / "sensitivity_dct3.png", dpi=150)
    plt.close(fig)
    print("\nSaved figures/sensitivity_wavelet.png and figures/sensitivity_dct3.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0, help="must match the main run (default 0)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out = run(args)
    res = Path(args.results)
    main_csv = res / "band_noise_results.csv"
    if not main_csv.exists():
        raise SystemExit("results/band_noise_results.csv not found; run run_band_noise.py first")
    figs = Path("figures")
    figs.mkdir(exist_ok=True)
    analyse(out, main_csv, res, figs, args.n)


if __name__ == "__main__":
    main()
