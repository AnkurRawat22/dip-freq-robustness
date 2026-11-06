"""
Checks everything built so far (Wed 4 Nov + Thu 5 Nov) and prints PASS / WARN / FAIL.

Run from the project root:
    python tests/check_setup.py                 # data + saved results (no GPU needed, seconds)
    python tests/check_setup.py --with-models   # also re-embeds a few images and compares with the cache
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))           # for prepare_data.py
sys.path.insert(0, str(ROOT / "src"))   # for models.py

from prepare_data import CLASS_NAMES, SIZE, resize_and_crop  # noqa: E402

results = {"PASS": 0, "WARN": 0, "FAIL": 0}


def report(status, msg):
    results[status] += 1
    print(f"[{status}] {msg}")


def check(cond, msg, fail_detail=""):
    report("PASS" if cond else "FAIL", msg if cond else f"{msg} -> {fail_detail}")
    return cond


# ---------------------------------------------------------------- data
def check_data(data: Path):
    print("\n== Data (prepare_data.py) ==")
    files = {n: data / n for n in ["images.npy", "labels.npy", "subset.csv"]}
    missing = [n for n, p in files.items() if not p.exists()]
    if not check(not missing, "data files exist", f"missing {missing}; run prepare_data.py"):
        return None

    images = np.load(files["images.npy"])
    labels = np.load(files["labels.npy"])
    with open(files["subset.csv"], newline="") as fh:
        rows = list(csv.DictReader(fh))

    check(images.shape == (1000, SIZE, SIZE, 3), "images.npy shape is (1000, 224, 224, 3)", str(images.shape))
    check(images.dtype == np.uint8, "images.npy dtype is uint8", str(images.dtype))
    check(labels.shape == (1000,), "labels.npy has 1000 labels", str(labels.shape))
    counts = np.bincount(labels, minlength=10)
    check(len(counts) == 10 and np.all(counts == 100), "exactly 100 images per class", counts.tolist())

    check(len(rows) == 1000, "subset.csv has 1000 rows", str(len(rows)))
    paths = [r["path"] for r in rows]
    check(len(set(paths)) == 1000, "no duplicate images in subset", f"{1000 - len(set(paths))} duplicates")
    check(all(int(r["index"]) == i for i, r in enumerate(rows)), "CSV index column runs 0..999 in order")
    check(all(int(r["label"]) == int(labels[i]) for i, r in enumerate(rows)), "CSV labels match labels.npy")

    wnid_order = sorted(CLASS_NAMES)
    ok_map = all(wnid_order[int(r["label"])] == r["wnid"] and CLASS_NAMES[r["wnid"]] == r["class_name"]
                 for r in rows)
    check(ok_map, "label <-> folder ID <-> class name consistent")
    check(all("/val/" in p.replace("\\", "/") for p in paths), "all images come from the val split")

    exist = [Path(p).exists() for p in paths]
    if all(exist):
        report("PASS", "all 1000 source image paths exist")
        rng = np.random.default_rng(123)
        idx = rng.choice(1000, size=10, replace=False)
        same = all(np.array_equal(resize_and_crop(Path(paths[i])), images[i]) for i in idx)
        check(same, "re-processing 10 random source images reproduces images.npy exactly")
    else:
        report("WARN", f"{exist.count(False)} source paths not found (dataset moved?); skipped re-processing check")

    check(0 <= images.min() and images.max() == 255 and 60 < images.mean() < 200,
          "pixel values look like natural images", f"min {images.min()}, max {images.max()}, mean {images.mean():.1f}")
    std_per_image = images.reshape(1000, -1).std(axis=1)
    check(std_per_image.min() > 5, "no blank or near-constant images", f"min std {std_per_image.min():.1f}")
    return images, labels


# ---------------------------------------------------------------- results
def check_embeddings(path: Path, dim: int, name: str):
    if not path.exists():
        report("WARN", f"{path.name} not found; run src/run_clean.py first")
        return None
    e = np.load(path)
    check(e.shape == (1000, dim), f"{name} embeddings shape (1000, {dim})", str(e.shape))
    check(e.dtype == np.float32, f"{name} embeddings are float32", str(e.dtype))
    check(np.isfinite(e).all(), f"{name} embeddings have no NaN/inf")
    norms = np.linalg.norm(e, axis=1)
    check(np.allclose(norms, 1, atol=1e-4), f"{name} embeddings are L2-normalized",
          f"norms {norms.min():.4f}..{norms.max():.4f}")
    sims = e @ e.T
    np.fill_diagonal(sims, 0)
    check(sims.max() < 0.9999, f"{name}: no two images have identical embeddings", f"max cos {sims.max():.6f}")
    return e


def check_results(results_dir: Path, labels):
    print("\n== Clean embeddings and zero-shot (run_clean.py) ==")
    clip = check_embeddings(results_dir / "emb_clean_clip.npy", 512, "CLIP")
    check_embeddings(results_dir / "emb_clean_dino.npy", 384, "DINOv2")

    text_path, zs_path = results_dir / "text_emb_clip.npy", results_dir / "zeroshot_clean.csv"
    if clip is None or not text_path.exists() or not zs_path.exists():
        if clip is not None:
            report("WARN", "text_emb_clip.npy or zeroshot_clean.csv missing; rerun src/run_clean.py")
        return
    text = np.load(text_path)
    check(text.shape == (10, 512), "CLIP text embeddings shape (10, 512)", str(text.shape))

    with open(zs_path, newline="") as fh:
        zs = list(csv.DictReader(fh))
    preds_saved = np.array([int(r["pred"]) for r in zs])
    preds_now = (clip @ text.T).argmax(axis=1)
    check(np.array_equal(preds_saved, preds_now), "saved predictions match embeddings x text embeddings")
    check(all(int(r["label"]) == int(labels[i]) for i, r in enumerate(zs)), "zero-shot CSV labels match labels.npy")

    acc = (preds_now == labels).mean() * 100
    if acc >= 95:
        report("PASS", f"CLIP clean zero-shot accuracy {acc:.1f}% (expected > 95%)")
    elif acc >= 85:
        report("WARN", f"CLIP clean zero-shot accuracy {acc:.1f}% is lower than expected (~95%+); check normalization")
    else:
        report("FAIL", f"CLIP clean zero-shot accuracy {acc:.1f}% -> likely a preprocessing or class-order bug")
    per_class = [(preds_now[labels == c] == c).mean() * 100 for c in range(10)]
    worst = int(np.argmin(per_class))
    print(f"       worst class: {CLASS_NAMES[sorted(CLASS_NAMES)[worst]]} at {per_class[worst]:.0f}%")


# ---------------------------------------------------------------- models (optional)
def check_models(images, results_dir: Path):
    print("\n== Re-embedding check (loads models) ==")
    import torch
    from models import cosine_drift, load_clip, load_dino

    idx = np.arange(0, 1000, 100)  # one image per class
    for loader, fname, name in [(lambda: load_clip()[0], "emb_clean_clip.npy", "CLIP"),
                                (load_dino, "emb_clean_dino.npy", "DINOv2")]:
        cache = results_dir / fname
        if not cache.exists():
            report("WARN", f"{fname} missing; skipped {name}")
            continue
        enc = loader()
        fresh = enc.embed(images[idx])
        d = cosine_drift(np.load(cache)[idx], fresh).max()
        check(d < 1e-5, f"{name}: fresh embeddings match the cache", f"max drift {d:.2e}")
        f32 = enc.embed(images[idx].astype(np.float32) / 255.0)
        d2 = cosine_drift(fresh, f32).max()
        check(d2 < 1e-5, f"{name}: uint8 input and float [0,1] input give the same embedding",
              f"max drift {d2:.2e}")
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--with-models", action="store_true")
    args = parser.parse_args()

    loaded = check_data(Path(args.data))
    if loaded is not None:
        images, labels = loaded
        check_results(Path(args.results), labels)
        if args.with_models:
            check_models(images, Path(args.results))

    print(f"\nSummary: {results['PASS']} passed, {results['WARN']} warnings, {results['FAIL']} failed")
    sys.exit(1 if results["FAIL"] else 0)


if __name__ == "__main__":
    main()
