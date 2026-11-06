"""
Thu 5 Nov step: clean embeddings + clean CLIP zero-shot accuracy.

Run from the project root:
    python src/run_clean.py

Reads   data/images.npy, data/labels.npy, data/subset.csv
Writes  results/emb_clean_clip.npy   (1000, 512)
        results/emb_clean_dino.npy   (1000, 384)
        results/text_emb_clip.npy    (10, 512)
        results/zeroshot_clean.csv   index, label, pred, correct
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from models import (clip_text_embeddings, cosine_drift, get_device, load_clip,
                    load_dino, zero_shot_predict)


def class_names_from_csv(path: Path):
    names = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            names[int(row["label"])] = row["class_name"]
    return [names[i] for i in sorted(names)]


def determinism_check(encoder, images, n=64):
    a = encoder.embed(images[:n])
    b = encoder.embed(images[:n])
    return float(cosine_drift(a, b).max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--random-weights", action="store_true",
                        help="testing only: skip weight downloads (accuracy will be meaningless)")
    args = parser.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images = np.load(data / "images.npy")
    labels = np.load(data / "labels.npy")
    class_names = class_names_from_csv(data / "subset.csv")
    device = get_device()
    print(f"Images {images.shape}, {len(class_names)} classes, device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---------------- CLIP ----------------
    clip, clip_model, tokenizer = load_clip(device, pretrained=None if args.random_weights else "openai")
    t0 = time.time()
    emb_clip = clip.embed(images, args.batch_size)
    print(f"CLIP embeddings {emb_clip.shape} in {time.time() - t0:.1f}s")
    np.save(out / "emb_clean_clip.npy", emb_clip)

    text_emb = clip_text_embeddings(clip_model, tokenizer, class_names, device=device)
    np.save(out / "text_emb_clip.npy", text_emb)
    preds = zero_shot_predict(emb_clip, text_emb)
    correct = preds == labels
    print(f"\nCLIP zero-shot accuracy (clean): {correct.mean() * 100:.1f}%")
    for c, name in enumerate(class_names):
        print(f"  {name:<26} {correct[labels == c].mean() * 100:5.1f}%")

    with open(out / "zeroshot_clean.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "label", "pred", "correct"])
        for i, (y, p) in enumerate(zip(labels, preds)):
            w.writerow([i, int(y), int(p), int(y == p)])

    print(f"\nCLIP determinism check: max drift {determinism_check(clip, images):.2e} (should be < 1e-6)")
    del clip_model, clip
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- DINOv2 ----------------
    dino = load_dino(device, pretrained=not args.random_weights)
    t0 = time.time()
    emb_dino = dino.embed(images, args.batch_size)
    print(f"\nDINOv2 embeddings {emb_dino.shape} in {time.time() - t0:.1f}s")
    np.save(out / "emb_clean_dino.npy", emb_dino)
    print(f"DINOv2 determinism check: max drift {determinism_check(dino, images):.2e} (should be < 1e-6)")

    print(f"\nSaved clean embeddings, text embeddings and zero-shot results to {out}/")


if __name__ == "__main__":
    main()
