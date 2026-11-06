"""
Sun 15 Nov: statistics and figures for the band-noise experiment.

Run from the project root (after run_band_noise.py):
    python src/analyze_band_noise.py

What it does
  1. Normalizes drift so CLIP and DINOv2 can be compared: drift / (median drift between two
     DIFFERENT clean images). 1.0 would mean "as different as an unrelated image".
  2. 95% bootstrap confidence intervals for every (transform, band, mode, level, model).
  3. Paired Wilcoxon signed-rank tests between every pair of bands (same images, same noise
     field), Holm-corrected within each setting, and a significance-aware band ranking.
  4. Paired CLIP-vs-DINOv2 tests per band on normalized drift.

Writes
  results/band_noise_summary.csv      means, CIs, normalized drift, flip rate, PSNR, SSIM
  results/band_noise_band_tests.csv   every band-vs-band test
  results/band_noise_model_tests.csv  CLIP vs DINOv2 per band
  figures/band_drift_dct.png          normalized drift vs DCT band (rows: mode, columns: model)
  figures/band_drift_dwt.png          same for the DWT bands
  figures/band_drift_models.png       CLIP vs DINOv2 at 30 dB PSNR and 10 dB in-band SNR (headline)
  figures/band_flip_dct.png           CLIP prediction flip rate vs band
  figures/ssim_vs_drift.png           does SSIM explain drift at equal PSNR?
"""

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from band_noise import PSNR_LEVELS, SNR_LEVELS, TRANSFORMS

# Colours: categorical for models, one-hue ordinal ramp for severity (validated palettes).
MODEL_COLOR = {"clip": "#2a78d6", "dino": "#eb6834"}
MODEL_NAME = {"clip": "CLIP ViT-B/32", "dino": "DINOv2 ViT-S/14"}
MODEL_MARKER = {"clip": "o", "dino": "s"}
LEVEL_COLORS = ["#86b6ef", "#2a78d6", "#104281"]          # mild -> strong
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
LEVELS = {"psnr": PSNR_LEVELS, "snr": SNR_LEVELS}
MODE_TITLE = {"psnr": "Matched PSNR", "snr": "Matched in-band SNR"}
MODE_UNIT = {"psnr": "dB PSNR", "snr": "dB in-band SNR"}
N_BOOT = 2000
ALPHA = 0.05


# ---------------------------------------------------------------- data
def load(path):
    cols = defaultdict(list)
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols[k].append(v)
    d = {k: np.array(v) for k, v in cols.items()}
    for k in ["index", "level", "correct", "flipped"]:
        d[k] = d[k].astype(int)
    for k in ["psnr", "ssim", "inband_snr", "drift_clip", "drift_dino"]:
        d[k] = d[k].astype(float)
    return d


def build_cells(d):
    """{(transform, band, mode, level): {column: values sorted by image index}}"""
    key = np.char.add(np.char.add(np.char.add(np.char.add(d["transform"], "|"), d["band"]),
                                  np.char.add("|", d["mode"])), np.char.add("|", d["level"].astype(str)))
    cells = {}
    for k in np.unique(key):
        sel = np.flatnonzero(key == k)
        sel = sel[np.argsort(d["index"][sel])]
        t, b, m, lv = k.split("|")
        cells[(t, b, m, int(lv))] = {c: d[c][sel] for c in
                                     ["index", "psnr", "ssim", "drift_clip", "drift_dino", "flipped", "correct"]}
    n = {len(v["index"]) for v in cells.values()}
    if len(n) != 1:
        raise SystemExit(f"cells have different image counts {n}; is the run complete?")
    ref = next(iter(cells.values()))["index"]
    if not all(np.array_equal(v["index"], ref) for v in cells.values()):
        raise SystemExit("cells do not contain the same images; paired tests need identical images")
    return cells


def inter_image_drift(emb):
    """Median 1 - cos over all pairs of different clean images."""
    e = emb.astype(np.float64)
    sims = e @ e.T
    iu = np.triu_indices(len(e), k=1)
    return float(np.median(1.0 - sims[iu]))


def boot_ci(x, rng):
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- statistics
def summarise(cells, norm, rng):
    rows = []
    stats = {}
    for (t, b, mode, lv), c in cells.items():
        for m in ["clip", "dino"]:
            x = c[f"drift_{m}"]
            lo, hi = boot_ci(x, rng)
            stats[(t, b, mode, lv, m)] = (x.mean() / norm[m], lo / norm[m], hi / norm[m])
            rows.append([t, b, mode, lv, m, f"{x.mean():.6f}", f"{lo:.6f}", f"{hi:.6f}",
                         f"{x.mean() / norm[m]:.6f}", f"{lo / norm[m]:.6f}", f"{hi / norm[m]:.6f}",
                         f"{c['psnr'].mean():.3f}", f"{c['ssim'].mean():.4f}",
                         f"{c['flipped'].mean():.4f}" if m == "clip" else "",
                         f"{c['correct'].mean():.4f}" if m == "clip" else ""])
    return rows, stats


def band_tests(cells):
    rows, rankings = [], {}
    for t, spec in TRANSFORMS.items():
        names = spec["names"]
        for mode in ["psnr", "snr"]:
            for lv in LEVELS[mode]:
                for m in ["clip", "dino"]:
                    vals = {b: cells[(t, b, mode, lv)][f"drift_{m}"] for b in names}
                    pairs = list(combinations(names, 2))
                    ps, info = [], []
                    for a, b in pairs:
                        diff = vals[a] - vals[b]
                        p = wilcoxon(vals[a], vals[b]).pvalue if np.any(diff != 0) else 1.0
                        ps.append(p)
                        info.append((a, b, np.median(diff), np.mean(diff > 0)))
                    padj = holm(ps)
                    sig = {}
                    for (a, b, med, frac), p, pa in zip(info, ps, padj):
                        sig[(a, b)] = sig[(b, a)] = pa < ALPHA
                        rows.append([t, mode, lv, m, a, b, f"{med:.6f}", f"{frac:.3f}",
                                     f"{p:.3e}", f"{pa:.3e}", int(pa < ALPHA)])
                    order = sorted(names, key=lambda b: -vals[b].mean())
                    text = order[0]
                    for prev, cur in zip(order, order[1:]):
                        text += (" > " if sig[(prev, cur)] else " ≈ ") + cur
                    rankings[(t, mode, lv, m)] = text
    return rows, rankings


def model_tests(cells, norm):
    rows = []
    for (t, b, mode, lv), c in cells.items():
        a, d = c["drift_clip"] / norm["clip"], c["drift_dino"] / norm["dino"]
        p = wilcoxon(a, d).pvalue
        rows.append([t, b, mode, lv, f"{a.mean():.5f}", f"{d.mean():.5f}",
                     f"{a.mean() / d.mean():.3f}", f"{np.mean(a > d):.3f}", f"{p:.3e}"])
    return rows


# ---------------------------------------------------------------- figures
def style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)


def band_labels(t):
    if t == "dct":
        return ["B1\n>64 px", "B2\n32–64", "B3\n16–32", "B4\n8–16", "B5\n4–8", "B6\n<4 px"]
    return ["A3\n>16 px", "D3\n8–16", "D2\n4–8", "D1\n2–4 px"]


def fig_bands(stats, t, out):
    names = TRANSFORMS[t]["names"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharey="row", layout="constrained")
    for r, mode in enumerate(["psnr", "snr"]):
        for cidx, m in enumerate(["clip", "dino"]):
            ax = axes[r, cidx]
            for lv, col in zip(LEVELS[mode], LEVEL_COLORS):
                mean, lo, hi = np.array([stats[(t, b, mode, lv, m)] for b in names]).T
                ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], color=col, marker="o", markersize=6,
                            linewidth=2, capsize=3, label=f"{lv} {MODE_UNIT[mode]}")
            ax.set_xticks(x, band_labels(t))
            ax.set_ylim(bottom=0)
            style(ax, f"{MODEL_NAME[m]} · {MODE_TITLE[mode]}", "",
                  "Normalized drift" if cidx == 0 else "")
            if cidx == 0:
                ax.legend(frameon=False, fontsize=9, title="darker = stronger noise", title_fontsize=8)
    fig.suptitle(f"{t.upper()} bands: drift / median drift between different images "
                 f"(mean, 95% bootstrap CI, 1,000 images)", fontsize=10, color=MUTED)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_models(stats, out):
    names = TRANSFORMS["dct"]["names"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for ax, (mode, lv) in zip(axes, [("psnr", 30), ("snr", 10)]):
        for m in ["clip", "dino"]:
            mean, lo, hi = np.array([stats[("dct", b, mode, lv, m)] for b in names]).T
            ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], color=MODEL_COLOR[m], marker=MODEL_MARKER[m],
                        markersize=7, linewidth=2, capsize=3, label=MODEL_NAME[m])
            ax.annotate(MODEL_NAME[m].split()[0], (x[-1], mean[-1]), textcoords="offset points",
                        xytext=(8, 0), va="center", fontsize=9, color=INK)
        ax.set_xticks(x, band_labels("dct"))
        ax.set_xlim(-0.4, len(names) - 0.2)
        ax.set_ylim(bottom=0)
        style(ax, f"{MODE_TITLE[mode]}, {lv} {MODE_UNIT[mode]}", "", "Normalized drift")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Same noise energy, different bands: how far each model's embedding moves "
                 "(mean, 95% CI)", fontsize=10, color=MUTED)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_flip(cells, rng, out):
    names = TRANSFORMS["dct"]["names"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True, layout="constrained")
    top = 0.0
    for ax, mode in zip(axes, ["psnr", "snr"]):
        for lv, col in zip(LEVELS[mode], LEVEL_COLORS):
            vals = [cells[("dct", b, mode, lv)]["flipped"].astype(float) for b in names]
            mean = np.array([v.mean() for v in vals])
            ci = np.array([boot_ci(v, rng) for v in vals])
            ax.errorbar(x, mean, yerr=[mean - ci[:, 0], ci[:, 1] - mean], color=col, marker="o",
                        markersize=6, linewidth=2, capsize=3, label=f"{lv} {MODE_UNIT[mode]}")
            top = max(top, ci[:, 1].max())
        ax.set_xticks(x, band_labels("dct"))
        style(ax, f"CLIP flip rate · {MODE_TITLE[mode]}", "", "Fraction of predictions changed")
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylim(0, 1.12 * top)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_ssim(cells, stats, out):
    names = TRANSFORMS["dct"]["names"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    ssim = np.array([cells[("dct", b, "psnr", 30)]["ssim"].mean() for b in names])
    for m in ["clip", "dino"]:
        y = np.array([stats[("dct", b, "psnr", 30, m)][0] for b in names])
        ax.plot(ssim, y, color=MODEL_COLOR[m], marker=MODEL_MARKER[m], markersize=7, linewidth=1.5,
                label=MODEL_NAME[m])
        for b, sx, sy in zip(names, ssim, y):
            ax.annotate(b, (sx, sy), textcoords="offset points", xytext=(5, 5), fontsize=8, color=MUTED)
    ax.invert_xaxis()
    ax.set_ylim(bottom=0)
    style(ax, "All bands at 30 dB PSNR: lower SSIM does not mean more drift",
          "Mean SSIM (lower = more structural damage, to the right)", "Normalized drift")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main():
    res, figs = Path("results"), Path("figures")
    figs.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    d = load(res / "band_noise_results.csv")
    cells = build_cells(d)
    norm = {m: inter_image_drift(np.load(res / f"emb_clean_{m}.npy")) for m in ["clip", "dino"]}
    print(f"Median drift between two different clean images: CLIP {norm['clip']:.3f}, "
          f"DINOv2 {norm['dino']:.3f}")
    print("Normalized drift = drift / that value (0 = unchanged, 1 = as different as an unrelated image).\n")

    sum_rows, stats = summarise(cells, norm, rng)
    write_csv(res / "band_noise_summary.csv",
              ["transform", "band", "mode", "level", "model", "drift_mean", "drift_ci_lo", "drift_ci_hi",
               "norm_mean", "norm_ci_lo", "norm_ci_hi", "psnr_mean", "ssim_mean", "flip_rate", "accuracy"],
              sum_rows)
    bt_rows, rankings = band_tests(cells)
    write_csv(res / "band_noise_band_tests.csv",
              ["transform", "mode", "level", "model", "band_a", "band_b", "median_diff", "frac_a_gt_b",
               "p", "p_holm", "significant"], bt_rows)
    mt_rows = model_tests(cells, norm)
    write_csv(res / "band_noise_model_tests.csv",
              ["transform", "band", "mode", "level", "clip_norm", "dino_norm", "ratio", "frac_clip_gt_dino",
               "p"], mt_rows)

    fig_bands(stats, "dct", figs / "band_drift_dct.png")
    fig_bands(stats, "dwt", figs / "band_drift_dwt.png")
    fig_models(stats, figs / "band_drift_models.png")
    fig_flip(cells, rng, figs / "band_flip_dct.png")
    fig_ssim(cells, stats, figs / "ssim_vs_drift.png")

    print("Band rankings by mean drift ('>' = significantly larger, '≈' = not significant; "
          "paired Wilcoxon, Holm-corrected, alpha 0.05):")
    for t in TRANSFORMS:
        for mode in ["psnr", "snr"]:
            for lv in LEVELS[mode]:
                print(f"  {t.upper()} {lv:>2} {MODE_UNIT[mode]:<15} CLIP:   {rankings[(t, mode, lv, 'clip')]}")
                print(f"  {'':<22}    DINOv2: {rankings[(t, mode, lv, 'dino')]}")
        print()

    print("CLIP / DINOv2 normalized drift ratio, DCT bands (all paired tests p < 0.05 unless marked *):")
    names = TRANSFORMS["dct"]["names"]
    lookup = {(r[0], r[1], r[2], int(r[3])): r for r in mt_rows}
    for mode in ["psnr", "snr"]:
        for lv in LEVELS[mode]:
            cells_txt = []
            for b in names:
                r = lookup[("dct", b, mode, lv)]
                cells_txt.append(f"{b} {float(r[6]):.2f}{'' if float(r[8]) < ALPHA else '*'}")
            print(f"  {lv:>2} {MODE_UNIT[mode]:<15} " + "  ".join(cells_txt))
    print("\nSaved 3 CSV files to results/ and 5 figures to figures/")


if __name__ == "__main__":
    main()
