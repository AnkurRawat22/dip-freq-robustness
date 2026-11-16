"""
Week 4 (Wed 25 Nov): regenerate every figure with one command, and collect the slide figures.

Run from the project root (needs all results; no GPU, about 2-3 minutes):
    python src/make_figures.py            # regenerate everything, collect slide figures
    python src/make_figures.py --freeze   # also record the results as final (do this once)

What it does
  1. Runs every plotting / analysis script in order. Each script's printed output goes to
     results/figure_log.txt; the screen shows one line per step.
  2. Copies the figures used in the slides to figures/final/ under slide-numbered names
     (backups in figures/final/backup/) and writes figures/final/README.md: which figure
     goes on which slide and what it shows.
  3. "Freezing": --freeze writes results/FROZEN.txt with a fingerprint (SHA-256) of every
     results table. Later runs compare against it and warn if any table has changed, so you
     know the slides still match the results.
"""

import contextlib
import hashlib
import io
import shutil
import sys
import time
import traceback
from datetime import date
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

RESULTS, FIGS = Path("results"), Path("figures")
FINAL = FIGS / "final"

STEPS = [
    ("preview_perturbations", "baseline distortion grid"),
    ("plot_baselines_normalized", "baseline drift, accuracy, drift vs PSNR (normalized)"),
    ("plot_dct_bands", "DCT bands, spectrum, band energy"),
    ("plot_dwt_bands", "DWT bands and coefficients"),
    ("preview_band_noise", "band-noise example grids"),
    ("analyze_band_noise", "band-noise statistics and figures"),
    ("analyze_week3", "quality-metric correlations, scatter, attenuation"),
    ("failure_cases", "matched-PSNR failure cases"),
    ("sensitivity", "sensitivity check figures (haar, 3 bands)"),
]

# (slide file name, source figure, slide, what it shows)
SLIDES = [
    ("slide04a_dct_bands.png", "dct_band_images.png", 4, "One image split into DC + 6 octave DCT bands"),
    ("slide04b_dct_spectrum.png", "dct_spectrum.png", 4, "DCT spectrum with the band edges drawn"),
    ("slide04c_band_energy.png", "dct_band_energy.png", 4, "Energy per band: most energy sits in the coarse bands"),
    ("slide05a_baseline_grid.png", "baseline_grid.png", 5, "JPEG, noise and blur at 5 severities"),
    ("slide05b_baseline_drift.png", "baseline_drift_vs_level.png", 5, "Normalized drift vs severity, both models"),
    ("slide06_main_result.png", "band_drift_models.png", 6,
     "MAIN RESULT: drift per band at 30 dB PSNR and 10 dB in-band SNR, CLIP vs DINOv2"),
    ("slide07_noise_vs_attenuation.png", "noise_vs_attenuation.png", 7,
     "Adding noise vs removing detail on the same images at 35 dB"),
    ("slide08a_quality_scatter.png", "drift_vs_quality_scatter.png", 8,
     "Every setting: drift vs PSNR and vs SSIM; same PSNR, very different drift"),
    ("slide08b_ssim_vs_drift.png", "ssim_vs_drift.png", 8, "At 30 dB, lower SSIM does not mean more drift"),
    ("slide09_failure_cases.png", "failure_cases.png", 9, "Same image, same PSNR, very different model reaction"),
    ("slide10_sensitivity.png", "sensitivity_wavelet.png", 10, "Rankings hold with the haar wavelet"),
]
BACKUP = [
    ("band_drift_dct.png", "All DCT levels and modes, both models"),
    ("band_drift_dwt.png", "Same with DWT bands"),
    ("band_flip_dct.png", "CLIP flip rate per band"),
    ("attenuation_bands.png", "Attenuation drift per band, both transforms and targets"),
    ("baseline_clip_accuracy.png", "CLIP accuracy and flip rate vs baseline severity"),
    ("baseline_drift_vs_psnr.png", "Baseline drift vs PSNR"),
    ("sensitivity_dct3.png", "3 merged DCT bands"),
    ("dwt_band_images.png", "One image split into DWT bands"),
    ("dwt_coefficients.png", "DWT coefficient pyramid"),
    ("band_noise_psnr.png", "Band noise examples at matched PSNR"),
    ("band_noise_snr.png", "Band noise examples at matched in-band SNR"),
]
FROZEN_FILES = [Path("data/subset.csv"), RESULTS / "zeroshot_clean.csv", RESULTS / "baseline_results.csv",
                RESULTS / "band_noise_results.csv", RESULTS / "attenuation_results.csv",
                RESULTS / "sensitivity_results.csv"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_or_freeze(freeze):
    frozen = RESULTS / "FROZEN.txt"
    current = {str(p): sha256(p) for p in FROZEN_FILES if p.exists()}
    missing = [str(p) for p in FROZEN_FILES if not p.exists()]
    if freeze:
        with open(frozen, "w", encoding="utf-8") as fh:
            fh.write(f"# Results frozen on {date.today()}. Slides and figures must match these tables.\n")
            for k, v in current.items():
                fh.write(f"{v}  {k}\n")
        print(f"Froze {len(current)} results tables in {frozen}")
    elif frozen.exists():
        saved = {}
        for line in frozen.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                h, name = line.split("  ", 1)
                saved[name] = h
        changed = [k for k in saved if current.get(k) != saved[k]]
        if changed:
            print("WARNING: these results changed since they were frozen; the slides may be out of date:")
            for k in changed:
                print(f"   {k}")
        else:
            print("Results unchanged since they were frozen.")
    else:
        print("Results not frozen yet (run with --freeze once they are final).")
    if missing:
        print("Missing results tables (their figures will be skipped): " + ", ".join(missing))


def run_step(module, log):
    if module == "sensitivity":
        if not (RESULTS / "sensitivity_results.csv").exists():
            raise FileNotFoundError("results/sensitivity_results.csv (run run_sensitivity.py)")
        import run_sensitivity
        run_sensitivity.analyse(RESULTS / "sensitivity_results.csv", RESULTS / "band_noise_results.csv",
                                RESULTS, FIGS, 1000)
        return
    mod = __import__(module)
    old_argv = sys.argv
    sys.argv = [module]                     # each script's own argument parser sees no extra arguments
    try:
        mod.main()
    finally:
        sys.argv = old_argv


def collect():
    (FINAL / "backup").mkdir(parents=True, exist_ok=True)
    lines = ["# Slide figures", "",
             f"Regenerated by `python src/make_figures.py` on {date.today()}. Drift is normalized throughout "
             "(divided by the median drift between two different clean images; 1 = as different as an "
             "unrelated image).", "", "| Slide | File | Shows |", "| --- | --- | --- |"]
    missing = []
    for name, src, slide, what in SLIDES:
        if (FIGS / src).exists():
            shutil.copy2(FIGS / src, FINAL / name)
            lines.append(f"| {slide} | `{name}` | {what} |")
        else:
            missing.append(src)
    lines += ["", "## Backup figures (for questions)", "", "| File | Shows |", "| --- | --- |"]
    for src, what in BACKUP:
        if (FIGS / src).exists():
            shutil.copy2(FIGS / src, FINAL / "backup" / src)
            lines.append(f"| `backup/{src}` | {what} |")
        else:
            missing.append(src)
    (FINAL / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return missing


def main():
    freeze = "--freeze" in sys.argv
    FIGS.mkdir(exist_ok=True)
    check_or_freeze(freeze)
    print()

    log_path = RESULTS / "figure_log.txt"
    failed = []
    with open(log_path, "w", encoding="utf-8") as log:
        for module, what in STEPS:
            t0 = time.time()
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    run_step(module, log)
                status = f"done ({time.time() - t0:.0f} s)"
            except Exception as e:
                failed.append(module)
                status = f"FAILED: {type(e).__name__}: {e}"
                buf.write(traceback.format_exc())
            log.write(f"\n===== {module}: {what} =====\n{buf.getvalue()}")
            print(f"  {module:<22} {what:<52} {status}")

    missing = collect()
    print(f"\nSlide figures copied to {FINAL}/ (guide: {FINAL / 'README.md'})")
    print(f"Everything each script printed is in {log_path}")
    if missing:
        print("Not found (skipped): " + ", ".join(missing))
    if failed:
        print("Some steps failed: " + ", ".join(failed) + ". See the log for the error.")
        sys.exit(1)


if __name__ == "__main__":
    main()
