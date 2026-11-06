"""
Sun 8 Nov: full baseline run.
3 perturbations x 5 levels x 1,000 images, embedded by both models.

Run from the project root (after run_clean.py):
    python src/run_baselines.py
    python src/run_baselines.py --n 100     # quick trial on the first 100 images

Writes
  results/baseline_results.csv   one row per (image, perturbation, level):
        index, label, perturbation, level, param, psnr, ssim,
        drift_clip, drift_dino, pred_clean, pred_pert, correct, flipped
  results/emb_baseline_clip.npz  perturbed CLIP embeddings, key "<perturbation>_L<level>"
  results/emb_baseline_dino.npz  same for DINOv2
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from metrics import drift, psnr_batch, ssim_batch
from models import load_clip, load_dino, zero_shot_predict
from perturb import SEVERITIES, perturb_batch

FIELDS = ["index", "label", "perturbation", "level", "param", "psnr", "ssim",
          "drift_clip", "drift_dino", "pred_clean", "pred_pert", "correct", "flipped"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--results", default="results")
    parser.add_argument("--n", type=int, default=1000, help="number of images (default all 1000)")
    parser.add_argument("--chunk", type=int, default=100, help="images perturbed at once (memory)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data, res = Path(args.data), Path(args.results)
    images = np.load(data / "images.npy")[:args.n]
    labels = np.load(data / "labels.npy")[:args.n]
    e_clean = {"clip": np.load(res / "emb_clean_clip.npy")[:args.n],
               "dino": np.load(res / "emb_clean_dino.npy")[:args.n]}
    text_emb = np.load(res / "text_emb_clip.npy")

    print("Loading models...")
    encoders = {"clip": load_clip()[0], "dino": load_dino()}

    # Guard: the cached clean embeddings must match what these models produce now.
    for m, enc in encoders.items():
        d = drift(e_clean[m][:8], enc.embed(images[:8])).max()
        if d > 1e-5:
            raise SystemExit(f"{m}: cached clean embeddings differ from a fresh run (drift {d:.1e}); "
                             f"rerun src/run_clean.py")
    pred_clean = zero_shot_predict(e_clean["clip"], text_emb)

    rows, stored = [], {"clip": {}, "dino": {}}
    t_start = time.time()
    print(f"\n{'setting':<22}{'PSNR':>7}{'SSIM':>7}{'drift CLIP':>12}{'drift DINO':>12}{'acc':>7}{'flip':>7}")
    for name, params in SEVERITIES.items():
        for level in range(1, 6):
            ps, ss = [], []
            emb = {"clip": [], "dino": []}
            for start in range(0, len(images), args.chunk):
                batch = images[start:start + args.chunk]
                pert = perturb_batch(batch, start, name, level, seed=args.seed)
                clean = batch.astype(np.float32) / 255.0
                ps.append(psnr_batch(clean, pert))
                ss.append(ssim_batch(clean, pert))
                for m, enc in encoders.items():
                    emb[m].append(enc.embed(pert))
            ps, ss = np.concatenate(ps), np.concatenate(ss)
            emb = {m: np.concatenate(v) for m, v in emb.items()}
            dr = {m: drift(e_clean[m], emb[m]) for m in emb}
            pred = zero_shot_predict(emb["clip"], text_emb)
            key = f"{name}_L{level}"
            for m in emb:
                stored[m][key] = emb[m]

            for i in range(len(images)):
                rows.append([i, int(labels[i]), name, level, params[level - 1],
                             f"{ps[i]:.4f}", f"{ss[i]:.5f}", f"{dr['clip'][i]:.6f}", f"{dr['dino'][i]:.6f}",
                             int(pred_clean[i]), int(pred[i]), int(pred[i] == labels[i]),
                             int(pred[i] != pred_clean[i])])
            print(f"{key:<22}{ps.mean():7.2f}{ss.mean():7.3f}{dr['clip'].mean():12.4f}"
                  f"{dr['dino'].mean():12.4f}{(pred == labels).mean():7.3f}{(pred != pred_clean).mean():7.3f}")

    res.mkdir(exist_ok=True)
    with open(res / "baseline_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        w.writerows(rows)
    for m in stored:
        np.savez_compressed(res / f"emb_baseline_{m}.npz", **stored[m])

    print(f"\nClean CLIP accuracy: {(pred_clean == labels).mean():.3f}")
    print(f"Done in {(time.time() - t_start) / 60:.1f} min. Saved {len(rows)} rows to {res / 'baseline_results.csv'}")


if __name__ == "__main__":
    main()
