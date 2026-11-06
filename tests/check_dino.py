"""
Checks that DINOv2 (and, for comparison, CLIP) are loaded and used correctly.

Run from the project root (after run_clean.py):
    python tests/check_dino.py

1. Do the features recognise objects? k-nearest-neighbour accuracy on the cached clean
   embeddings. DINOv2 needs no text, so this is its equivalent of CLIP's zero-shot check.
   Random or wrongly loaded weights, or wrong normalization, give far lower accuracy.
2. Is it the intended model? DINOv2 ViT-S/14: patch size 14, 384-d output, about 22M parameters.
3. Is the embedding the CLS token? Compare with forward_features()["x_norm_clstoken"].
4. Does our preprocessing match an independent one? torchvision Resize + CenterCrop +
   Normalize on the original JPEGs should give almost the same embeddings as our pipeline.
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

counts = {"PASS": 0, "WARN": 0, "FAIL": 0}


def report(status, msg):
    counts[status] += 1
    print(f"[{status}] {msg}")


def knn_accuracy(emb, labels, k=20, temperature=0.07):
    """Leave-one-out k-NN with cosine similarity; returns (1-NN acc, weighted k-NN acc)."""
    sims = emb.astype(np.float64) @ emb.astype(np.float64).T
    np.fill_diagonal(sims, -np.inf)
    nn1 = labels[np.argmax(sims, axis=1)]
    top = np.argsort(-sims, axis=1)[:, :k]
    votes = np.zeros((len(emb), labels.max() + 1))
    w = np.exp(np.take_along_axis(sims, top, axis=1) / temperature)
    for c in range(votes.shape[1]):
        votes[:, c] = (w * (labels[top] == c)).sum(axis=1)
    return float(np.mean(nn1 == labels)), float(np.mean(votes.argmax(axis=1) == labels))


def check_knn(res, labels):
    print("== 1. Do the features recognise objects? (k-NN on clean embeddings) ==")
    for name, fname, bar in [("DINOv2", "emb_clean_dino.npy", 0.95), ("CLIP", "emb_clean_clip.npy", 0.90)]:
        emb = np.load(res / fname)
        acc1, acck = knn_accuracy(emb, labels)
        msg = f"{name}: 1-NN {acc1 * 100:.1f}%, 20-NN {acck * 100:.1f}% (chance is 10%)"
        if acck >= bar:
            report("PASS", msg)
        elif acck >= 0.8:
            report("WARN", msg + f" -> lower than expected (> {bar * 100:.0f}%)")
        else:
            report("FAIL", msg + " -> features look broken (weights or normalization)")


def check_model(images, rows, res):
    import torch
    from PIL import Image
    from torchvision import transforms

    from models import IMAGENET_MEAN, IMAGENET_STD, get_device, load_dino
    from metrics import drift

    device = get_device()
    enc = load_dino(device)
    model = enc.forward_fn

    print("\n== 2. Is it the intended model? ==")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    ok = getattr(model, "patch_size", None) == 14 and getattr(model, "embed_dim", None) == 384
    report("PASS" if ok else "FAIL", f"patch size {getattr(model, 'patch_size', '?')}, "
           f"embedding size {getattr(model, 'embed_dim', '?')} (expected 14 and 384)")
    report("PASS" if 20 < n_params < 24 else "FAIL", f"{n_params:.1f}M parameters (ViT-S/14 has about 22M)")
    report("PASS" if not model.training else "FAIL", "model is in eval mode (no dropout or randomness)")

    print("\n== 3. Is the embedding the CLS token? ==")
    idx = np.arange(0, 1000, 50)                       # 20 images, 2 per class
    x = torch.from_numpy(images[idx]).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    x = (x - enc.mean) / enc.std
    with torch.inference_mode():
        cls = model.forward_features(x)["x_norm_clstoken"]
        cls = torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy()
    d = drift(cls, enc.embed(images[idx])).max()
    report("PASS" if d < 1e-5 else "FAIL", f"embed() equals the normalized CLS token (max drift {d:.1e})")

    print("\n== 4. Does our preprocessing match an independent implementation? ==")
    ref_tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    paths = [Path(rows[i]["path"]) for i in idx]
    if not all(p.exists() for p in paths):
        report("WARN", "source JPEGs not found; skipped")
        return
    ref = torch.stack([ref_tf(Image.open(p).convert("RGB")) for p in paths]).to(device)
    with torch.inference_mode():
        ref_emb = torch.nn.functional.normalize(model(ref).float(), dim=-1).cpu().numpy()
    cached = np.load(res / "emb_clean_dino.npy")[idx]
    cos = 1 - drift(cached, ref_emb)
    msg = f"cosine between our and torchvision's embeddings: mean {cos.mean():.4f}, min {cos.min():.4f}"
    if cos.min() > 0.98:
        report("PASS", msg)
    elif cos.min() > 0.9:
        report("WARN", msg + " (small resize differences can cause this; mean should still be > 0.99)")
    else:
        report("FAIL", msg + " -> preprocessing differs (normalization or crop)")

    wrong = (torch.from_numpy(images[idx]).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0)
    with torch.inference_mode():
        raw = torch.nn.functional.normalize(model(wrong).float(), dim=-1).cpu().numpy()
    gap = drift(cached, raw).mean()
    report("PASS" if gap > 10 * (1 - cos.mean()) else "WARN",
           f"skipping normalization changes the embedding a lot (drift {gap:.3f}), "
           f"so check 4 really tests normalization")


def main():
    data, res = ROOT / "data", ROOT / "results"
    labels = np.load(data / "labels.npy")
    check_knn(res, labels)
    if "--no-models" not in sys.argv:
        images = np.load(data / "images.npy")
        with open(data / "subset.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        check_model(images, rows, res)
    print(f"\nSummary: {counts['PASS']} passed, {counts['WARN']} warnings, {counts['FAIL']} failed")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
