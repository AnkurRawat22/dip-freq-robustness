"""
Week 4 (Tue 24 Nov): matched-distortion failure cases.

For every image, look at all the distortions it received in the project (baselines, band
noise, band attenuation) and find PAIRS that land within 0.5 dB PSNR of each other. Same
image, same pixel error, so any difference in how the model reacts comes from the kind of
damage alone. Four kinds of failure are searched for, all with both distortions mild
(PSNR >= 28 dB) and of a different kind (different distortion type or band):

  clip  - same PSNR, CLIP's embedding moves at least 3x more for one of the two
  dino  - same, for DINOv2
  flip  - same PSNR, CLIP's prediction changes for one but not the other. Only images that CLIP
          classifies correctly and CONFIDENTLY when clean (margin between its top two classes
          in the top half) count, so a flip says something about the damage, not about an
          image CLIP was already unsure of.
  ssim  - SSIM rates one clearly better (by >= 0.1), yet it moves DINOv2's embedding at
          least 2x more: the quality score points the wrong way

Run from the project root (needs the results of all runs; no GPU):
    python src/failure_cases.py

Writes
  results/failure_pairs.csv        the top 20 candidates for each kind, to browse
  figures/failure_cases.png        the best example of each kind: clean | A | B
Each perturbed image is regenerated exactly (same seeds) and its PSNR is checked against
the stored value, so the figure shows exactly what the models saw.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_band_noise import INK, MUTED, inter_image_drift
from analyze_week3 import load
from attenuation import attenuate, attenuation_alpha
from band_noise import TRANSFORMS, band_noise_batch
from metrics import psnr
from perturb import SEVERITIES, perturb_batch

MAX_GAP_DB = 0.5
MIN_PSNR = 28.0
TOP = 20
BASE_LABEL = {"jpeg": "JPEG quality {}", "gaussian_noise": "Gaussian noise σ={}", "defocus_blur": "Defocus blur r={}"}


# ---------------------------------------------------------------- collect every distortion per image
def collect(res):
    num = ["psnr", "ssim", "drift_clip", "drift_dino"]
    base = load(res / "baseline_results.csv", ints=["index", "level", "flipped", "pred_pert"], floats=num)
    noise = load(res / "band_noise_results.csv", ints=["index", "level", "flipped", "pred_pert"], floats=num)
    att = load(res / "attenuation_results.csv", ints=["index", "target", "reachable"],
               floats=num + ["alpha", "flipped", "pred_pert"])

    recs = []   # (index, spec, kind, psnr, ssim, drift_clip, drift_dino, pred_pert, flipped)
    for r in range(len(base["index"])):
        p, L = base["perturbation"][r], int(base["level"][r])
        recs.append((base["index"][r], ("base", p, L), p, base["psnr"][r], base["ssim"][r],
                     base["drift_clip"][r], base["drift_dino"][r], base["pred_pert"][r], base["flipped"][r]))
    for r in range(len(noise["index"])):
        t, b, m, L = noise["transform"][r], noise["band"][r], noise["mode"][r], int(noise["level"][r])
        recs.append((noise["index"][r], ("noise", t, b, m, L), f"noise {t} {b}", noise["psnr"][r], noise["ssim"][r],
                     noise["drift_clip"][r], noise["drift_dino"][r], noise["pred_pert"][r], noise["flipped"][r]))
    for r in np.flatnonzero(att["reachable"] == 1):
        t, b, T = att["transform"][r], att["band"][r], int(att["target"][r])
        recs.append((att["index"][r], ("att", t, b, T), f"att {t} {b}", att["psnr"][r], att["ssim"][r],
                     att["drift_clip"][r], att["drift_dino"][r], int(att["pred_pert"][r]), int(att["flipped"][r])))
    return recs, base, noise, att


def describe(spec, alpha=None):
    if spec[0] == "base":
        _, p, L = spec
        return BASE_LABEL[p].format(SEVERITIES[p][L - 1])
    if spec[0] == "noise":
        _, t, b, m, L = spec
        return f"{t.upper()} {b} noise ({L} dB {'PSNR' if m == 'psnr' else 'in-band SNR'})"
    _, t, b, T = spec
    return f"{t.upper()} {b} turned down {100 * alpha:.0f}%" if alpha is not None else f"{t.upper()} {b} turned down"


# ---------------------------------------------------------------- search
def search(recs, norm, confident):
    by_img = {}
    for rec in recs:
        by_img.setdefault(int(rec[0]), []).append(rec)

    found = {"clip": [], "dino": [], "flip": [], "ssim": []}
    for i, rs in by_img.items():
        P = np.array([r[3] for r in rs])
        S = np.array([r[4] for r in rs])
        DC = np.array([r[5] for r in rs]) / norm["clip"]
        DD = np.array([r[6] for r in rs]) / norm["dino"]
        F = np.array([r[8] for r in rs])
        kind = np.array([r[2] for r in rs])
        ok = (np.abs(P[:, None] - P[None, :]) <= MAX_GAP_DB) & (P[:, None] >= MIN_PSNR) & (P[None, :] >= MIN_PSNR) \
             & (kind[:, None] != kind[None, :])
        a_idx, b_idx = np.nonzero(np.triu(ok, k=1))
        if not len(a_idx):
            continue
        for model, D in [("clip", DC), ("dino", DD)]:
            hi = np.maximum(D[a_idx], D[b_idx])
            lo = np.minimum(D[a_idx], D[b_idx])
            good = hi >= 3 * np.maximum(lo, 1e-4)
            for a, b, h, l in zip(a_idx[good], b_idx[good], hi[good], lo[good]):
                x, y = (a, b) if D[a] >= D[b] else (b, a)        # x = the one that moved more
                found[model].append((h - l, i, rs[x], rs[y]))
        flip = (F[a_idx] != F[b_idx]) & confident[i]
        for a, b in zip(a_idx[flip], b_idx[flip]):
            x, y = (a, b) if F[a] else (b, a)                     # x = the one that flipped
            found["flip"].append((min(P[a], P[b]), i, rs[x], rs[y]))
        for a, b in zip(a_idx, b_idx):
            for x, y in [(a, b), (b, a)]:                         # x rated better by SSIM but drifts more
                if S[x] >= S[y] + 0.1 and DD[x] >= 2 * max(DD[y], 1e-4):
                    found["ssim"].append((DD[x] - DD[y], i, rs[x], rs[y]))
    for k in found:
        found[k].sort(key=lambda t: -t[0])
    return found


def pick(found):
    """Best example of each kind, using a different image each time."""
    used, chosen = set(), {}
    for k in ["clip", "dino", "flip", "ssim"]:
        for cand in found[k]:
            if cand[1] not in used:
                chosen[k] = cand
                used.add(cand[1])
                break
    return chosen


# ---------------------------------------------------------------- regenerate the exact perturbed image
def regenerate(images, i, spec):
    img = images[i].astype(np.float64) / 255.0
    if spec[0] == "base":
        _, p, L = spec
        return perturb_batch(images[i:i + 1], i, p, L)[0], None
    if spec[0] == "noise":
        _, t, b, m, L = spec
        return band_noise_batch(images[i:i + 1], i, t, TRANSFORMS[t]["names"].index(b), m, L)[0], None
    _, t, b, T = spec
    k = TRANSFORMS[t]["names"].index(b)
    a = attenuation_alpha(img, t, k, T)
    return attenuate(img, t, k, a), a


# ---------------------------------------------------------------- outputs
def write_pairs(found, norm, path):
    # utf-8-sig: Windows' default encoding has no "σ"; the BOM makes Excel read UTF-8 correctly
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "rank", "image", "A", "B", "psnr_A", "psnr_B", "ssim_A", "ssim_B",
                    "clip_norm_A", "clip_norm_B", "dino_norm_A", "dino_norm_B", "flip_A", "flip_B"])
        for k, cands in found.items():
            for rank, (_, i, ra, rb) in enumerate(cands[:TOP], 1):
                w.writerow([k, rank, i, describe(ra[1]), describe(rb[1]), f"{ra[3]:.2f}", f"{rb[3]:.2f}",
                            f"{ra[4]:.3f}", f"{rb[4]:.3f}", f"{ra[5] / norm['clip']:.4f}", f"{rb[5] / norm['clip']:.4f}",
                            f"{ra[6] / norm['dino']:.4f}", f"{rb[6] / norm['dino']:.4f}", ra[8], rb[8]])


TITLES = {"clip": "Same PSNR: CLIP moves {r} more for A",
          "dino": "Same PSNR: DINOv2 moves {r} more for A",
          "flip": "Same PSNR: CLIP's prediction\nchanges only for A",
          "ssim": "SSIM prefers A, yet DINOv2\nmoves {r} more for A"}


def ratio_text(r):
    return ">50×" if r > 50 else f"{r:.0f}×"


def figure(chosen, images, names, labels, norm, out):
    kinds = [k for k in ["clip", "dino", "flip", "ssim"] if k in chosen]
    fig, axes = plt.subplots(len(kinds), 3, figsize=(10.5, 3.75 * len(kinds)), layout="constrained")
    axes = np.atleast_2d(axes)
    for row, k in enumerate(kinds):
        _, i, ra, rb = chosen[k]
        clean = images[i].astype(np.float64) / 255.0
        ia, alpha_a = regenerate(images, i, ra[1])
        ib, alpha_b = regenerate(images, i, rb[1])
        for rec, im in [(ra, ia), (rb, ib)]:
            if abs(psnr(clean, im) - rec[3]) > 0.02:
                raise SystemExit(f"image {i}: regenerated {describe(rec[1])} has PSNR {psnr(clean, im):.2f}, "
                                 f"stored {rec[3]:.2f}; the regeneration doesn't match the run")
        if k == "flip":
            ratio = 0
        elif k == "clip":
            ratio = ra[5] / max(rb[5], 1e-9)
        else:
            ratio = ra[6] / max(rb[6], 1e-9)
        panels = [(clean, f"clean · true class: {names[labels[i]]}"),
                  (ia, ra, alpha_a, "A"), (ib, rb, alpha_b, "B")]
        axes[row, 0].imshow(clean)
        axes[row, 0].set_title(TITLES[k].format(r=ratio_text(ratio)) + "\n\n" + panels[0][1],
                               fontsize=9, color=INK)
        for col, (im, rec, alpha, tag) in enumerate(panels[1:], start=1):
            ax = axes[row, col]
            ax.imshow(np.clip(im, 0, 1))
            ax.set_title(f"{tag}: {describe(rec[1], alpha)}\nPSNR {rec[3]:.1f} dB · SSIM {rec[4]:.3f}\n"
                         f"drift CLIP {rec[5] / norm['clip']:.3f} · DINOv2 {rec[6] / norm['dino']:.3f}\n"
                         f"CLIP says: {names[int(rec[7])]}", fontsize=8.5, color=INK)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle("Same image, same pixel error, different damage (drift normalized: 1 = as different as an "
                 "unrelated image)", fontsize=10, color=MUTED)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main():
    data, res, figs = Path("data"), Path("results"), Path("figures")
    figs.mkdir(exist_ok=True)
    images = np.load(data / "images.npy")
    labels = np.load(data / "labels.npy")
    with open(data / "subset.csv", newline="") as fh:
        names = {}
        for r in csv.DictReader(fh):
            names[int(r["label"])] = r["class_name"]
    norm = {m: inter_image_drift(np.load(res / f"emb_clean_{m}.npy")) for m in ["clip", "dino"]}

    # CLIP's clean confidence: cosine gap between its top two classes
    sims = np.load(res / "emb_clean_clip.npy") @ np.load(res / "text_emb_clip.npy").T
    top2 = np.sort(sims, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    correct = sims.argmax(axis=1) == labels
    confident = correct & (margin >= np.median(margin[correct]))
    print(f"Images CLIP classifies correctly and confidently when clean: {confident.sum()} of {len(labels)}")

    recs, *_ = collect(res)
    found = search(recs, norm, confident)
    write_pairs(found, norm, res / "failure_pairs.csv")
    print("Candidate pairs (same image, PSNR within 0.5 dB, both >= 28 dB, different kind of damage):")
    for k, v in found.items():
        print(f"  {k:<5} {len(v):>6} pairs")
    chosen = pick(found)
    figure(chosen, images, names, labels, norm, figs / "failure_cases.png")

    print("\nShown in figures/failure_cases.png:")
    for k, (_, i, ra, rb) in chosen.items():
        print(f"  {k:<5} image {i:>3} ({names[labels[i]]}):  A = {describe(ra[1])} ({ra[3]:.1f} dB)  vs  "
              f"B = {describe(rb[1])} ({rb[3]:.1f} dB)")
    print("\nMore candidates in results/failure_pairs.csv")


if __name__ == "__main__":
    main()
