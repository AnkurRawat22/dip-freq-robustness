"""
Week 3 analysis (Thu 19 - Sat 21 Nov). Reads results you already have; no GPU needed.

Run from the project root:
    python src/analyze_week3.py

Thu 19 Nov: do PSNR and SSIM predict drift?
  - Spearman correlations of PSNR vs drift and SSIM vs drift on the baselines, per distortion
    type and pooled (image level).
  - At MATCHED PSNR (band-noise run), PSNR can't predict anything by design: report how
    much drift still varies across bands, and whether SSIM tracks it.
Fri 20 Nov: one scatter of every setting (baselines, band noise, band attenuation):
  mean drift vs mean PSNR and vs mean SSIM. Points at the same PSNR with different drift
  are the evidence that PSNR is not enough.
Sat 21 Nov: attenuation on the common subset (images that reach the target in every band):
  CIs, paired Wilcoxon band rankings, CLIP vs DINOv2, and noise vs attenuation on the
  SAME images at the same PSNR.

Writes
  results/week3_correlations.csv, results/attenuation_summary.csv,
  results/attenuation_band_tests.csv, results/noise_vs_attenuation.csv
  figures/drift_vs_quality_scatter.png, figures/attenuation_bands.png,
  figures/noise_vs_attenuation.png
"""

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, wilcoxon

from analyze_band_noise import (ALPHA, GRID, INK, LEVEL_COLORS, MODEL_COLOR, MODEL_MARKER, MODEL_NAME,
                                MUTED, band_labels, boot_ci, holm, inter_image_drift, style)
from band_noise import TRANSFORMS

MODELS = ["clip", "dino"]
TARGETS = (35, 30)
# Fixed categorical order (validated); markers carry identity too, since 3 colours are low-contrast.
FAMILY = {
    "JPEG":            ("#2a78d6", "o"),
    "Gaussian noise":  ("#eb6834", "s"),
    "Defocus blur":    ("#1baf7a", "^"),
    "Band noise":      ("#eda100", "D"),
    "Band attenuation": ("#e87ba4", "v"),
}
BASELINE_NAME = {"jpeg": "JPEG", "gaussian_noise": "Gaussian noise", "defocus_blur": "Defocus blur"}


# ---------------------------------------------------------------- loading
def load(path, ints=(), floats=()):
    cols = defaultdict(list)
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols[k].append(v)
    d = {k: np.array(v) for k, v in cols.items()}
    for k in ints:
        d[k] = d[k].astype(int)
    for k in floats:
        d[k] = np.array([float(x) if x != "" else np.nan for x in d[k]])
    return d


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- Thu: correlations
def correlations(base, noise, att):
    rows = []
    print("== Thu: do PSNR and SSIM predict drift? (Spearman rho, image level) ==")
    print("   rho near -1 for PSNR or SSIM = 'higher quality, less drift' (a good predictor)\n")
    print(f"   {'data':<34}{'PSNR CLIP':>10}{'PSNR DINO':>10}{'SSIM CLIP':>10}{'SSIM DINO':>10}")

    def line(label, sel, d):
        vals = []
        for metric in ["psnr", "ssim"]:
            for m in MODELS:
                ok = sel & ~np.isnan(d[metric]) & ~np.isnan(d[f"drift_{m}"])
                rho = spearmanr(d[metric][ok], d[f"drift_{m}"][ok]).statistic
                vals.append(rho)
                rows.append([label, metric, m, int(ok.sum()), f"{rho:.4f}"])
        print(f"   {label:<34}" + "".join(f"{v:>10.3f}" for v in vals))

    for p in ["jpeg", "gaussian_noise", "defocus_blur"]:
        line(f"baseline: {BASELINE_NAME[p]}", base["perturbation"] == p, base)
    line("baseline: all three pooled", np.ones(len(base["psnr"]), bool), base)

    print("\n   At matched PSNR, PSNR is constant, so look at how much drift still varies across bands:")
    print(f"   {'setting':<26}{'CLIP max/min':>14}{'DINO max/min':>14}{'SSIM vs drift CLIP':>20}{'DINO':>8}")
    for t in TRANSFORMS:
        for L in (35, 30, 25):
            sel = (noise["transform"] == t) & (noise["mode"] == "psnr") & (noise["level"] == L)
            ratios, rhos = [], []
            for m in MODELS:
                means = [noise[f"drift_{m}"][sel & (noise["band"] == b)].mean() for b in TRANSFORMS[t]["names"]]
                ratios.append(max(means) / min(means))
                rho = spearmanr(noise["ssim"][sel], noise[f"drift_{m}"][sel]).statistic
                rhos.append(rho)
                rows.append([f"band noise {t} {L} dB", "ssim_at_matched_psnr", m, int(sel.sum()), f"{rho:.4f}"])
                rows.append([f"band noise {t} {L} dB", "drift_max_over_min_across_bands", m, int(sel.sum()),
                             f"{ratios[-1]:.4f}"])
            print(f"   {t.upper()} noise at {L} dB{'':<11}{ratios[0]:>14.2f}{ratios[1]:>14.2f}"
                  f"{rhos[0]:>20.3f}{rhos[1]:>8.3f}")

    print("\n   Everything pooled (baselines + band noise + band attenuation), image level:")
    allp = np.concatenate([base["psnr"], noise["psnr"], att["psnr"]])
    alls = np.concatenate([base["ssim"], noise["ssim"], att["ssim"]])
    for m in MODELS:
        dr = np.concatenate([base[f"drift_{m}"], noise[f"drift_{m}"], att[f"drift_{m}"]])
        ok = ~np.isnan(allp) & ~np.isnan(dr)
        rp = spearmanr(allp[ok], dr[ok]).statistic
        rs = spearmanr(alls[ok], dr[ok]).statistic
        rows += [["all pooled", "psnr", m, int(ok.sum()), f"{rp:.4f}"],
                 ["all pooled", "ssim", m, int(ok.sum()), f"{rs:.4f}"]]
        print(f"   {MODEL_NAME[m]:<18} PSNR rho {rp:.3f}   SSIM rho {rs:.3f}   ({ok.sum()} images x settings)")
    return rows


# ---------------------------------------------------------------- Fri: scatter
def setting_points(base, noise, att, norm):
    """One point per setting: (family, transform, mean psnr, mean ssim, {model: mean normalized drift})."""
    pts = []
    for p in ["jpeg", "gaussian_noise", "defocus_blur"]:
        for L in range(1, 6):
            s = (base["perturbation"] == p) & (base["level"] == L)
            pts.append((BASELINE_NAME[p], "", base["psnr"][s].mean(), base["ssim"][s].mean(),
                        {m: base[f"drift_{m}"][s].mean() / norm[m] for m in MODELS}))
    for key in sorted(set(zip(noise["transform"], noise["band"], noise["mode"], noise["level"]))):
        t, b, mode, L = key
        s = (noise["transform"] == t) & (noise["band"] == b) & (noise["mode"] == mode) & (noise["level"] == L)
        pts.append(("Band noise", t, noise["psnr"][s].mean(), noise["ssim"][s].mean(),
                    {m: noise[f"drift_{m}"][s].mean() / norm[m] for m in MODELS}))
    for key in sorted(set(zip(att["transform"], att["band"], att["target"]))):
        t, b, T = key
        s = (att["transform"] == t) & (att["band"] == b) & (att["target"] == T) & (att["reachable"] == 1)
        if s.any():
            pts.append(("Band attenuation", t, att["psnr"][s].mean(), att["ssim"][s].mean(),
                        {m: att[f"drift_{m}"][s].mean() / norm[m] for m in MODELS}))
    return pts


def fig_scatter(pts, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), sharey="row", layout="constrained")
    for r, m in enumerate(MODELS):
        for c, (xi, xlabel) in enumerate([(2, "Mean PSNR (dB)"), (3, "Mean SSIM")]):
            ax = axes[r, c]
            for fam, (col, mk) in FAMILY.items():
                P = [p for p in pts if p[0] == fam]
                ax.scatter([p[xi] for p in P], [p[4][m] for p in P], s=46, color=col, marker=mk,
                           edgecolor="white", linewidth=0.8, label=fam, zorder=3)
            x = np.array([p[xi] for p in pts])
            y = np.array([p[4][m] for p in pts])
            rho = spearmanr(x, y).statistic
            ax.text(0.02, 0.96, f"Spearman rho = {rho:.2f} over {len(pts)} settings",
                    transform=ax.transAxes, va="top", fontsize=9, color=MUTED)
            ax.invert_xaxis()
            ax.set_ylim(bottom=0)
            ax.grid(True, axis="x", color=GRID, linewidth=0.8)
            style(ax, f"{MODEL_NAME[m]} · drift vs {'PSNR' if xi == 2 else 'SSIM'}",
                  xlabel + " (worse quality to the right)", "Normalized drift" if c == 0 else "")
    axes[0, 1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Every setting in the project: one point each (mean over images). "
                 "Points at the same x but different heights = the quality score misses it.",
                 fontsize=10, color=MUTED)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Sat: attenuation
def common_subset(att, t, T):
    names = TRANSFORMS[t]["names"]
    ok = None
    for b in names:
        s = (att["transform"] == t) & (att["band"] == b) & (att["target"] == T)
        reach = set(att["index"][s & (att["reachable"] == 1)].tolist())
        ok = reach if ok is None else ok & reach
    return np.array(sorted(ok), dtype=int)


def values(d, sel, idx, col):
    """Values of `col` for the given image indices, in that order."""
    rows = np.flatnonzero(sel)
    pos = {i: r for r, i in zip(rows, d["index"][rows])}
    return np.array([d[col][pos[i]] for i in idx])


def attenuation_stats(att, noise, norm, rng):
    summ, tests, nva, stats, rank = [], [], [], {}, {}
    for t in TRANSFORMS:
        names = TRANSFORMS[t]["names"]
        for T in TARGETS:
            idx = common_subset(att, t, T)
            for m in MODELS:
                vals = {}
                for b in names:
                    s = (att["transform"] == t) & (att["band"] == b) & (att["target"] == T)
                    x = values(att, s, idx, f"drift_{m}") / norm[m]
                    vals[b] = x
                    lo, hi = boot_ci(x, rng)
                    stats[(t, T, b, m)] = (x.mean(), lo, hi)
                    flips = values(att, s, idx, "flipped").astype(float) if m == "clip" else None
                    summ.append([t, T, b, m, len(idx), f"{x.mean():.6f}", f"{lo:.6f}", f"{hi:.6f}",
                                 f"{flips.mean():.4f}" if flips is not None else ""])

                    # same images, same PSNR, noise instead of attenuation
                    sn = (noise["transform"] == t) & (noise["band"] == b) & (noise["mode"] == "psnr") & \
                         (noise["level"] == T)
                    y = values(noise, sn, idx, f"drift_{m}") / norm[m]
                    p = wilcoxon(y, x).pvalue
                    stats[(t, T, b, m, "noise")] = (y.mean(),) + tuple(boot_ci(y, rng))
                    nva.append([t, T, b, m, len(idx), f"{y.mean():.6f}", f"{x.mean():.6f}",
                                f"{y.mean() / x.mean():.3f}", f"{np.mean(y > x):.3f}", f"{p:.3e}"])

                pairs = list(combinations(names, 2))
                ps = [wilcoxon(vals[a], vals[b]).pvalue for a, b in pairs]
                padj = holm(ps)
                sig = {}
                for (a, b), p, pa in zip(pairs, ps, padj):
                    sig[(a, b)] = sig[(b, a)] = pa < ALPHA
                    tests.append([t, T, m, a, b, f"{np.median(vals[a] - vals[b]):.6f}",
                                  f"{np.mean(vals[a] > vals[b]):.3f}", f"{p:.3e}", f"{pa:.3e}", int(pa < ALPHA)])
                order = sorted(names, key=lambda b: -vals[b].mean())
                text = order[0]
                for prev, cur in zip(order, order[1:]):
                    text += (" > " if sig[(prev, cur)] else " ≈ ") + cur
                rank[(t, T, m)] = (text, len(idx))
    return summ, tests, nva, stats, rank


def fig_attenuation(stats, out):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharey="row", layout="constrained")
    for r, t in enumerate(TRANSFORMS):
        names = TRANSFORMS[t]["names"]
        x = np.arange(len(names))
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            for T, col in zip(TARGETS, [LEVEL_COLORS[0], LEVEL_COLORS[2]]):
                mean, lo, hi = np.array([stats[(t, T, b, m)] for b in names]).T
                ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], color=col, marker="o", markersize=6,
                            linewidth=2, capsize=3, label=f"{T} dB PSNR")
            ax.set_xticks(x, band_labels(t))
            ax.set_ylim(bottom=0)
            style(ax, f"{MODEL_NAME[m]} · {t.upper()} band attenuation", "",
                  "Normalized drift" if c == 0 else "")
            if c == 0:
                ax.legend(frameon=False, fontsize=9, title="darker = stronger", title_fontsize=8)
    fig.suptitle("Turning one band down until PSNR hits the target (common subset of images; mean, 95% CI)",
                 fontsize=10, color=MUTED)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_noise_vs_att(stats, n_imgs, out):
    names = TRANSFORMS["dct"]["names"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for ax, m in zip(axes, MODELS):
        for key, lab, col, mk in [("noise", "Add noise to the band", "#eda100", "D"),
                                  (None, "Remove part of the band", "#e87ba4", "v")]:
            k = (lambda b: ("dct", 35, b, m, "noise")) if key else (lambda b: ("dct", 35, b, m))
            mean, lo, hi = np.array([stats[k(b)] for b in names]).T
            ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], color=col, marker=mk, markersize=7,
                        markeredgecolor="white", linewidth=2, capsize=3, label=lab)
            ax.annotate(lab.split()[0], (x[-1], mean[-1]), textcoords="offset points", xytext=(8, 0),
                        va="center", fontsize=9, color=INK)
        ax.set_xticks(x, band_labels("dct"))
        ax.set_xlim(-0.4, len(names) - 0.1)
        ax.set_ylim(bottom=0)
        style(ax, f"{MODEL_NAME[m]} · same images, 35 dB PSNR", "", "Normalized drift")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Adding vs removing at the same PSNR, DCT bands ({n_imgs} images that reach 35 dB in every band)",
                 fontsize=10, color=MUTED)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    res, figs = Path("results"), Path("figures")
    figs.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    num = ["psnr", "ssim", "drift_clip", "drift_dino"]

    base = load(res / "baseline_results.csv", ints=["index", "level"], floats=num)
    noise = load(res / "band_noise_results.csv", ints=["index", "level", "flipped"], floats=num)
    att = load(res / "attenuation_results.csv", ints=["index", "target", "reachable"],
               floats=num + ["alpha", "flipped"])
    att["flipped"] = np.nan_to_num(att["flipped"]).astype(int)
    norm = {m: inter_image_drift(np.load(res / f"emb_clean_{m}.npy")) for m in MODELS}

    corr_rows = correlations(base, noise, att)
    write_csv(res / "week3_correlations.csv", ["data", "metric", "model", "n", "value"], corr_rows)

    fig_scatter(setting_points(base, noise, att, norm), figs / "drift_vs_quality_scatter.png")

    summ, tests, nva, stats, rank = attenuation_stats(att, noise, norm, rng)
    write_csv(res / "attenuation_summary.csv",
              ["transform", "target", "band", "model", "n_common", "norm_mean", "norm_ci_lo", "norm_ci_hi",
               "clip_flip_rate"], summ)
    write_csv(res / "attenuation_band_tests.csv",
              ["transform", "target", "model", "band_a", "band_b", "median_diff", "frac_a_gt_b", "p",
               "p_holm", "significant"], tests)
    write_csv(res / "noise_vs_attenuation.csv",
              ["transform", "target", "band", "model", "n_common", "noise_norm", "att_norm",
               "noise_over_att", "frac_noise_gt_att", "p"], nva)
    fig_attenuation(stats, figs / "attenuation_bands.png")
    fig_noise_vs_att(stats, rank[("dct", 35, "clip")][1], figs / "noise_vs_attenuation.png")

    print("\n== Sat: attenuation band rankings on the common subset "
          "('>' significant, '≈' not; paired Wilcoxon, Holm) ==")
    for t in TRANSFORMS:
        for T in TARGETS:
            for m in MODELS:
                text, n = rank[(t, T, m)]
                print(f"   {t.upper()} {T} dB ({n} images)  {MODEL_NAME[m]:<16} {text}")

    print("\n== Sat: noise / attenuation drift on the same images at the same PSNR "
          "(>1 = noise moves the embedding more; * = not significant) ==")
    lookup = {(r[0], int(r[1]), r[2], r[3]): r for r in nva}
    for t in TRANSFORMS:
        for T in TARGETS:
            for m in MODELS:
                cells = []
                for b in TRANSFORMS[t]["names"]:
                    r = lookup[(t, T, b, m)]
                    cells.append(f"{b} {float(r[7]):5.2f}{'' if float(r[9]) < ALPHA else '*'}")
                print(f"   {t.upper()} {T} dB {MODEL_NAME[m]:<16} " + "  ".join(cells))

    print("\nSaved 4 CSV files to results/ and 3 figures to figures/")


if __name__ == "__main__":
    main()
