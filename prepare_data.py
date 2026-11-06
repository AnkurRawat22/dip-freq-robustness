"""
Step 1 of the DIP project: build the fixed 1,000-image Imagenette subset.

- Picks 100 validation images per class from imagenette2-320 (v2), with a fixed seed.
- Resizes the shorter side to 224 (PIL bicubic, antialiased when shrinking),
  then center-crops to 224x224. All perturbations later happen at this size.
- Saves:
    data/subset.csv     path, wnid, label, class_name for every chosen image
    data/images.npy     uint8 array, shape (1000, 224, 224, 3)
    data/labels.npy     int64 array, shape (1000,)
    figures/subset_preview.png   one example per class, for a visual check

Usage (from the project root):
    python prepare_data.py --root data/imagenette2-320
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image

# Folder name (ImageNet WNID) -> readable class name used later in CLIP prompts.
CLASS_NAMES = {
    "n01440764": "tench",
    "n02102040": "English springer spaniel",
    "n02979186": "cassette player",
    "n03000684": "chainsaw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}

SIZE = 224


def resize_and_crop(path: Path, size: int = SIZE) -> np.ndarray:
    """Open an image, force RGB, resize shorter side to `size`, center-crop to size x size."""
    img = Image.open(path).convert("RGB")  # some Imagenette files are grayscale or CMYK
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.uint8)
    assert arr.shape == (size, size, 3), f"{path}: got {arr.shape}"
    return arr


def select_subset(val_dir: Path, per_class: int, seed: int):
    """Return a list of (path, wnid, label) with `per_class` images per class, reproducibly."""
    rng = random.Random(seed)
    class_dirs = sorted(d for d in val_dir.iterdir() if d.is_dir())
    missing = set(CLASS_NAMES) - {d.name for d in class_dirs}
    if missing:
        raise SystemExit(f"Missing class folders in {val_dir}: {sorted(missing)}")

    rows = []
    for label, wnid in enumerate(sorted(CLASS_NAMES)):
        files = sorted((val_dir / wnid).glob("*.JPEG"))
        if len(files) < per_class:
            raise SystemExit(f"{wnid} has only {len(files)} images, need {per_class}")
        for f in rng.sample(files, per_class):
            rows.append((f, wnid, label))
    return rows


def save_preview(images: np.ndarray, labels: np.ndarray, out_path: Path):
    """Save one image per class side by side so you can eyeball the crop and colours."""
    tiles = []
    for label in range(len(CLASS_NAMES)):
        idx = int(np.flatnonzero(labels == label)[0])
        tiles.append(images[idx])
    grid = np.concatenate(tiles, axis=1)  # 224 x (224*10) x 3
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/imagenette2-320", help="extracted imagenette2-320 folder")
    parser.add_argument("--out", default="data", help="where to write subset.csv / images.npy / labels.npy")
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    val_dir = Path(args.root) / "val"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = select_subset(val_dir, args.per_class, args.seed)
    print(f"Selected {len(rows)} images from {val_dir}")

    images = np.empty((len(rows), SIZE, SIZE, 3), dtype=np.uint8)
    labels = np.empty(len(rows), dtype=np.int64)
    for i, (path, wnid, label) in enumerate(rows):
        images[i] = resize_and_crop(path)
        labels[i] = label
        if (i + 1) % 200 == 0:
            print(f"  processed {i + 1}/{len(rows)}")

    with open(out_dir / "subset.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "path", "wnid", "label", "class_name"])
        for i, (path, wnid, label) in enumerate(rows):
            writer.writerow([i, path.as_posix(), wnid, label, CLASS_NAMES[wnid]])

    np.save(out_dir / "images.npy", images)
    np.save(out_dir / "labels.npy", labels)
    save_preview(images, labels, Path("figures") / "subset_preview.png")

    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    print(f"images.npy: shape {images.shape}, dtype {images.dtype}, {images.nbytes / 1e6:.0f} MB")
    print(f"per-class counts: {counts.tolist()}")
    print(f"pixel range: {images.min()}..{images.max()}, mean {images.mean():.1f}")
    print(f"Saved {out_dir}/subset.csv, images.npy, labels.npy and figures/subset_preview.png")


if __name__ == "__main__":
    main()
