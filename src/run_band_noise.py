"""
Sat 14 Nov: main run. Band-limited noise for every band of both transforms,
in both modes (matched PSNR 35/30/25 dB, matched in-band SNR 15/10/5 dB),
embedded by both models. 60 settings x 1,000 images.

Run from the project root (after run_clean.py):
    python src/run_band_noise.py --n 50        # quick trial first (~1-2 min)
    python src/run_band_noise.py               # full run (~40 min on a laptop GPU)

The run is RESUMABLE: each (transform, band) is saved to results/band_noise/ as soon
as it finishes. If the run stops, start the same command again and it skips the
finished parts. Use --overwrite to redo everything.

Final outputs
  results/band_noise_results.csv   one row per (image, transform, band, mode, level):
      index, label, transform, band, mode, level, psnr, ssim, inband_snr,
      drift_clip, drift_dino, pred_clean, pred_pert, correct, flipped
  results/band_noise/emb_<transform>_<band>.npz   perturbed embeddings per setting
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from band_noise import (PSNR_LEVELS, SNR_LEVELS, TRANSFORMS, add_band_noise, target_energy,
                        unit_band_noise, white_noise)
from metrics import drift, psnr, ssim
from models import load_clip, load_dino, zero_shot_predict

FIELDS = ["index", "label", "transform", "band", "mode", "level", "psnr", "ssim", "inband_snr",
          "drift_clip", "drift_dino", "pred_clean", "pred_pert", "correct", "flipped"]
SETTINGS = [("psnr", L) for L in PSNR_LEVELS] + [("snr", L) for L in SNR_LEVELS]


def run_part(tname, b, images, labels, e_clean, pred_clean, text_emb, encoders, args):
    """All 6 (mode, level) settings for one band of one transform. Returns rows and embeddings."""
    t = TRANSFORMS[tname]
    band = t["names"][b]
    n_set = len(SETTINGS)
    psnrs = np.zeros((n_set, len(images)))
    ssims = np.zeros_like(psnrs)
    snrs = np.zeros_like(psnrs)
    emb = {m: [[] for _ in SETTINGS] for m in encoders}

    for start in range(0, len(images), args.chunk):
        batch = images[start:start + args.chunk]
        clean = batch.astype(np.float64) / 255.0
        pert = np.empty((n_set,) + batch.shape, dtype=np.float32)
        for j, img in enumerate(clean):
            i = start + j
            unit = unit_band_noise(white_noise(i, args.seed), tname, b)   # reused for all 6 settings
            e_band = t["energy"](img)[b]
            for s, (mode, level) in enumerate(SETTINGS):
                out, _ = add_band_noise(img, unit, target_energy(img, tname, b, mode, level))
                pert[s, j] = out
                err = np.sum((out.astype(np.float64) - img) ** 2)
                psnrs[s, i] = psnr(img, out)
                ssims[s, i] = ssim(img, out)
                snrs[s, i] = 10 * np.log10(e_band / err)     # actual in-band SNR after clipping
        for m, enc in encoders.items():
            for s in range(n_set):
                emb[m][s].append(enc.embed(pert[s]))

    rows, stored = [], {m: {} for m in encoders}
    for s, (mode, level) in enumerate(SETTINGS):
        e = {m: np.concatenate(emb[m][s]) for m in encoders}
        dr = {m: drift(e_clean[m], e[m]) for m in e}
        pred = zero_shot_predict(e["clip"], text_emb)
        key = f"{mode}_{level}"
        for m in e:
            stored[m][key] = e[m]
        for i in range(len(images)):
            rows.append([i, int(labels[i]), tname, band, mode, level,
                         f"{psnrs[s, i]:.4f}", f"{ssims[s, i]:.5f}", f"{snrs[s, i]:.4f}",
                         f"{dr['clip'][i]:.6f}", f"{dr['dino'][i]:.6f}",
                         int(pred_clean[i]), int(pred[i]), int(pred[i] == labels[i]),
                         int(pred[i] != pred_clean[i])])
        print(f"  {tname}_{band}_{key:<9}{psnrs[s].mean():7.2f}{ssims[s].mean():7.3f}{snrs[s].mean():8.2f}"
              f"{dr['clip'].mean():11.4f}{dr['dino'].mean():11.4f}"
              f"{(pred == labels).mean():7.3f}{(pred != pred_clean).mean():7.3f}")
    return rows, stored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--n", type=int, default=1000, help="number of images (default all 1000)")
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--transforms", default="dct,dwt")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data, res = Path(args.data), Path(args.results)
    part_dir = res / ("band_noise" if args.n == 1000 else f"band_noise_n{args.n}")
    part_dir.mkdir(parents=True, exist_ok=True)

    images = np.load(data / "images.npy")[:args.n]
    labels = np.load(data / "labels.npy")[:args.n]
    e_clean = {"clip": np.load(res / "emb_clean_clip.npy")[:args.n],
               "dino": np.load(res / "emb_clean_dino.npy")[:args.n]}
    text_emb = np.load(res / "text_emb_clip.npy")
    pred_clean = zero_shot_predict(e_clean["clip"], text_emb)

    print("Loading models...")
    encoders = {"clip": load_clip()[0], "dino": load_dino()}
    for m, enc in encoders.items():
        d = drift(e_clean[m][:8], enc.embed(images[:8])).max()
        if d > 1e-5:
            raise SystemExit(f"{m}: cached clean embeddings differ from a fresh run (drift {d:.1e}); "
                             f"rerun src/run_clean.py")

    parts = [(tn, b) for tn in args.transforms.split(",") for b in range(len(TRANSFORMS[tn]["names"]))]
    t_start = time.time()
    done_now = 0
    print(f"\n{'setting':<22}{'PSNR':>7}{'SSIM':>7}{'SNRin':>8}{'drift CLIP':>11}{'drift DINO':>11}"
          f"{'acc':>7}{'flip':>7}")
    for k, (tname, b) in enumerate(parts):
        band = TRANSFORMS[tname]["names"][b]
        csv_path = part_dir / f"{tname}_{band}.csv"
        if csv_path.exists() and not args.overwrite:
            print(f"  {tname}_{band}: already done, skipping")
            continue
        t0 = time.time()
        rows, stored = run_part(tname, b, images, labels, e_clean, pred_clean, text_emb, encoders, args)
        for m in stored:
            np.savez_compressed(part_dir / f"emb_{m}_{tname}_{band}.npz", **stored[m])
        tmp = csv_path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            w.writerows(rows)
        tmp.replace(csv_path)            # written atomically, so a crash never leaves half a part
        done_now += 1
        per_part = (time.time() - t_start) / done_now
        left = sum(1 for tn, bb in parts[k + 1:]
                   if not (part_dir / f"{tn}_{TRANSFORMS[tn]['names'][bb]}.csv").exists() or args.overwrite)
        print(f"  -> {tname}_{band} saved in {(time.time() - t0) / 60:.1f} min; "
              f"about {left * per_part / 60:.0f} min left\n")

    # Merge all parts into one table.
    out = res / ("band_noise_results.csv" if args.n == 1000 else f"band_noise_results_n{args.n}.csv")
    n_rows = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for tname, b in parts:
            p = part_dir / f"{tname}_{TRANSFORMS[tname]['names'][b]}.csv"
            with open(p, newline="") as src:
                r = csv.reader(src)
                next(r)
                for row in r:
                    w.writerow(row)
                    n_rows += 1
    print(f"Done in {(time.time() - t_start) / 60:.1f} min. Merged {n_rows} rows into {out}")


if __name__ == "__main__":
    main()
