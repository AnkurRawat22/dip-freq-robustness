"""
Wed 18 Nov: attenuation run. Every band of both transforms is turned down just enough to
reach 35 dB (main) and 30 dB (secondary) PSNR, then embedded by both models.

Run from the project root (after run_clean.py):
    python src/run_attenuation.py --n 50       # quick trial (~1 min)
    python src/run_attenuation.py              # full run (~15 min)

Resumable like run_band_noise.py: each (transform, band) is saved when it finishes; rerun
the same command to continue. --overwrite redoes everything.

Image-band pairs that can't reach the target (alpha > 1) are recorded with reachable = 0
and left empty; they are not embedded. Bands are compared on the COMMON SUBSET: the
images that reach the target in every band of that transform (printed at the end).

Outputs
  results/attenuation_results.csv   one row per (image, transform, band, target):
      index, label, transform, band, target, alpha, reachable, psnr, ssim,
      drift_clip, drift_dino, pred_clean, pred_pert, correct, flipped
  results/attenuation/emb_<model>_<transform>_<band>.npz   embeddings of reachable images
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from attenuation import attenuate, attenuation_alpha
from band_noise import TRANSFORMS
from metrics import drift, psnr, ssim
from models import load_clip, load_dino, zero_shot_predict

TARGETS = (35, 30)
FIELDS = ["index", "label", "transform", "band", "target", "alpha", "reachable", "psnr", "ssim",
          "drift_clip", "drift_dino", "pred_clean", "pred_pert", "correct", "flipped"]


def run_part(tname, b, images, labels, e_clean, pred_clean, text_emb, encoders):
    band = TRANSFORMS[tname]["names"][b]
    rows, stored = [], {m: {} for m in encoders}
    for target in TARGETS:
        alphas = np.empty(len(images))
        idx, pert, ps, ss = [], [], [], []
        for i, im in enumerate(images):
            img = im.astype(np.float64) / 255.0
            a = attenuation_alpha(img, tname, b, target)
            alphas[i] = a
            if a <= 1.0:
                out = attenuate(img, tname, b, a)
                idx.append(i)
                pert.append(out)
                ps.append(psnr(img, out))
                ss.append(ssim(img, out))
        idx = np.array(idx, dtype=int)
        key = f"target_{target}"
        if len(idx):
            pert = np.stack(pert)
            e = {m: enc.embed(pert) for m, enc in encoders.items()}
            dr = {m: drift(e_clean[m][idx], e[m]) for m in e}
            pred = zero_shot_predict(e["clip"], text_emb)
            for m in e:
                stored[m][key] = e[m]
                stored[m][key + "_index"] = idx
        else:
            dr = {"clip": np.array([]), "dino": np.array([])}
            pred = np.array([], dtype=int)

        pos = {i: j for j, i in enumerate(idx)}
        for i in range(len(images)):
            base = [i, int(labels[i]), tname, band, target, f"{alphas[i]:.6f}"]
            if i in pos:
                j = pos[i]
                rows.append(base + [1, f"{ps[j]:.4f}", f"{ss[j]:.5f}", f"{dr['clip'][j]:.6f}",
                                    f"{dr['dino'][j]:.6f}", int(pred_clean[i]), int(pred[j]),
                                    int(pred[j] == labels[i]), int(pred[j] != pred_clean[i])])
            else:
                rows.append(base + [0, "", "", "", "", int(pred_clean[i]), "", "", ""])

        if len(idx):
            print(f"  {tname}_{band}_{target}dB  reachable {100 * len(idx) / len(images):5.1f}%"
                  f"  alpha {np.median(alphas):5.3f}  PSNR {np.mean(ps):6.2f}  SSIM {np.mean(ss):.3f}"
                  f"  drift CLIP {dr['clip'].mean():.4f}  DINO {dr['dino'].mean():.4f}"
                  f"  flip {np.mean(pred != pred_clean[idx]):.3f}")
        else:
            print(f"  {tname}_{band}_{target}dB  reachable   0.0%  (no image can reach this target)")
    return rows, stored


def common_subset_report(out_csv):
    """Mean drift per band on the images that reach the target in every band of a transform."""
    with open(out_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    print("\nCommon subset (images reaching the target in every band of that transform):")
    for tname, t in TRANSFORMS.items():
        for target in TARGETS:
            sel = [r for r in rows if r["transform"] == tname and int(r["target"]) == target]
            if not sel:
                continue
            ok = {}
            for r in sel:
                ok.setdefault(int(r["index"]), []).append(r["reachable"] == "1")
            common = {i for i, v in ok.items() if all(v) and len(v) == len(t["names"])}
            line = f"  {tname.upper()} {target} dB: {len(common)} of {len(ok)} images |"
            for name in t["names"]:
                d = [(float(r["drift_clip"]), float(r["drift_dino"])) for r in sel
                     if r["band"] == name and int(r["index"]) in common]
                if d:
                    c, n = np.mean(d, axis=0)
                    line += f" {name} {c:.4f}/{n:.4f}"
            print(line)
    print("  (each band shows mean drift CLIP/DINOv2)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--transforms", default="dct,dwt")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data, res = Path(args.data), Path(args.results)
    suffix = "" if args.n == 1000 else f"_n{args.n}"
    part_dir = res / f"attenuation{suffix}"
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
    t_start, done_now = time.time(), 0
    for k, (tname, b) in enumerate(parts):
        band = TRANSFORMS[tname]["names"][b]
        csv_path = part_dir / f"{tname}_{band}.csv"
        if csv_path.exists() and not args.overwrite:
            print(f"  {tname}_{band}: already done, skipping")
            continue
        t0 = time.time()
        rows, stored = run_part(tname, b, images, labels, e_clean, pred_clean, text_emb, encoders)
        for m in stored:
            np.savez_compressed(part_dir / f"emb_{m}_{tname}_{band}.npz", **stored[m])
        tmp = csv_path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            w.writerows(rows)
        tmp.replace(csv_path)
        done_now += 1
        left = sum(1 for tn, bb in parts[k + 1:]
                   if args.overwrite or not (part_dir / f"{tn}_{TRANSFORMS[tn]['names'][bb]}.csv").exists())
        print(f"  -> {tname}_{band} saved in {(time.time() - t0) / 60:.1f} min; "
              f"about {left * (time.time() - t_start) / done_now / 60:.0f} min left\n")

    out = res / f"attenuation_results{suffix}.csv"
    n_rows = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for tname, b in parts:
            with open(part_dir / f"{tname}_{TRANSFORMS[tname]['names'][b]}.csv", newline="") as src:
                r = csv.reader(src)
                next(r)
                for row in r:
                    w.writerow(row)
                    n_rows += 1
    print(f"Done in {(time.time() - t_start) / 60:.1f} min. Merged {n_rows} rows into {out}")
    common_subset_report(out)


if __name__ == "__main__":
    main()
