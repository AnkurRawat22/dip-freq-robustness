# Frequency-Aware Robustness Auditing of Vision Foundation Models

E9 241 Digital Image Processing course project, IISc Bengaluru. Ankur Singh.

**Question.** Two distortions can have the same PSNR but damage completely different spatial frequencies. Do vision foundation models (CLIP ViT-B/32 and DINOv2 ViT-S/14) care which frequencies were damaged?

**Answer, in short.** Yes. At the same PSNR, embedding drift varies up to 3.5× depending on the frequency band, SSIM does not track it, and the two models react differently: DINOv2 is sensitive to losing fine detail but nearly ignores fine-grain noise, while CLIP reacts strongly to near-invisible grain.

## Main findings

1. At matched PSNR, drift varies 1.4–2.1× across frequency bands for CLIP and 2.3–3.9× for DINOv2.
2. SSIM does not track drift at matched PSNR (Spearman ρ from −0.06 to +0.34, often the wrong sign).
3. Added noise hurts most at mid scales (16–64 px); removing detail hurts most at the finest scales.
4. In the finest band, removing detail moves DINOv2's embedding about 2× more than adding noise at the same PSNR; CLIP is the reverse.
5. After normalizing drift for each model's embedding geometry, CLIP drifts more than DINOv2 under every baseline distortion, which reverses a raw-metric conclusion of the parent paper (Liu et al., CVPR 2026 workshop).

All rankings hold with the haar wavelet instead of db2, and with 3 bands instead of 6.

## Setup

Tested on Windows 11, Python 3.10, NVIDIA GTX 1650 Ti (4 GB).

```bash
conda create -n dip_project python=3.10
conda activate dip_project
# PyTorch with CUDA: pick the command for your system at https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**Data.** Download Imagenette v2 at 320 px and extract it into `data/`:

```bash
cd data
curl -L -o imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar -xzf imagenette2-320.tgz
cd ..
```

The CLIP and DINOv2 weights download automatically on first use (about 350 MB and 90 MB).

## Reproducing everything

Run every command from the project root. GPU times are for a GTX 1650 Ti.

| Step | Command | Time | Output |
| --- | --- | --- | --- |
| 1. Fixed 1,000-image subset, 224×224 | `python prepare_data.py --root data/imagenette2-320` | 1 min | `data/images.npy`, `labels.npy`, `subset.csv` |
| 2. Clean embeddings, CLIP zero-shot | `python src/run_clean.py` | 1 min | `results/emb_clean_*.npy`, `zeroshot_clean.csv` |
| 3. Check data and models | `python tests/check_setup.py --with-models` then `python tests/check_dino.py` | 1 min | all checks PASS |
| 4. Baselines: JPEG, noise, blur × 5 levels | `python src/run_baselines.py` | 10 min | `results/baseline_results.csv` |
| 5. Band noise: 10 bands × 6 settings | `python src/run_band_noise.py` | 40 min | `results/band_noise_results.csv` |
| 6. Band attenuation at 35 and 30 dB | `python src/run_attenuation.py` | 20 min | `results/attenuation_results.csv` |
| 7. Sensitivity check: haar, 3 bands | `python src/run_sensitivity.py` | 12 min | `results/sensitivity_results.csv` |
| 8. All statistics and figures | `python src/make_figures.py` | 2 min | `figures/`, `figures/final/` (slide figures) |

Steps 5–7 are resumable: if a run stops, run the same command again and it continues. Add `--n 50` to any run step for a quick trial on 50 images.

**Quick reproduction (about 10 minutes).** The results tables (`results/*.csv`) are committed, so after steps 1–2 you can go straight to step 8. `make_figures.py` checks the tables against `results/FROZEN.txt` and warns if any has changed.

**Tests (no GPU, seconds each):**

```bash
python tests/test_metrics.py
python tests/test_bands.py
python tests/test_dwt.py
python tests/test_band_noise.py
python tests/test_attenuation.py
```

## How it works

- **Frequency bands.** A global orthonormal 2D DCT split into 6 octave bands (edges at 64, 32, 16, 8 and 4 px detail sizes), and a 3-level db2 DWT with periodization (4 bands). The mean colour (DC) is kept separate and never changed.
- **Matched PSNR, exactly.** Both transforms are orthonormal, so by Parseval the energy added to coefficients equals the energy added to pixels. One white-noise field per image is projected onto a band and rescaled to the exact target energy, so every band has the same PSNR before clipping, image by image. The same field is reused for every band, so all comparisons are paired.
- **Matched in-band SNR (control).** Noise energy proportional to each band's own energy, because at equal PSNR fine bands receive far more noise relative to their content.
- **Attenuation.** One band turned down by alpha = sqrt(10^(−PSNR/10) × N / E_band), so PSNR hits the target exactly; images that can't reach the target in every band are excluded (common subset).
- **Drift.** 1 − cos(clean, perturbed embedding) = 2 × R_cs of the parent paper, divided by the median drift between two different clean images (CLIP 0.535, DINOv2 0.985) so the two models are comparable.
- **Statistics.** 95% bootstrap confidence intervals; paired Wilcoxon signed-rank tests between bands with Holm correction.

## Files

| File | Purpose |
| --- | --- |
| `prepare_data.py` | Picks 100 validation images per class (seed 0), resizes and crops to 224×224 |
| `src/models.py` | Loads CLIP (QuickGELU config, OpenAI weights) and DINOv2; `embed()`, zero-shot |
| `src/perturb.py` | JPEG, Gaussian noise, defocus blur (paper's parameter ranges) |
| `src/metrics.py` | Drift, PSNR, SSIM, flip rate, accuracy |
| `src/bands.py` | DCT and DWT band decompositions, band energies |
| `src/band_noise.py` | Band-limited noise at matched PSNR or in-band SNR |
| `src/attenuation.py` | Band attenuation to a target PSNR |
| `src/run_*.py` | The experiment runs (steps 2 and 4–7) |
| `src/analyze_band_noise.py` | Band-noise statistics, rankings and figures |
| `src/analyze_week3.py` | PSNR/SSIM correlations, scatter plot, attenuation statistics |
| `src/failure_cases.py` | Same-image, same-PSNR pairs with very different model reactions |
| `src/plot_*.py`, `src/preview_*.py` | Baseline, band and example figures (`plot_baselines_normalized.py` is the one used; `plot_baselines.py` keeps the raw-drift version) |
| `src/make_figures.py` | Runs all analysis and plotting, collects slide figures, freezes results |
| `tests/` | Checks for data, models, metrics, transforms, noise and attenuation |

## Limitations

1,000 images and 10 classes, so classification accuracy barely moves; two models that differ in both training and patch size; the explanations for CLIP's fine-grain sensitivity are untested hypotheses.

## References

- Liu et al., *Robustness of Vision Foundation Models to Common Perturbations*, CVPR 2026 workshops (arXiv 2604.14973), the parent paper.
- Yin et al., *A Fourier Perspective on Model Robustness in Computer Vision*, NeurIPS 2019.
- Wang et al., *High-Frequency Component Helps Explain the Generalization of Convolutional Neural Networks*, CVPR 2020.
- Subramanian et al., *Spatial-frequency channels, shape bias, and adversarial robustness* (arXiv 2309.13190).
- Darvishi-Bayazi et al., *VFA: Vision Frequency Analysis of Foundation Models and Human*, ICML 2024 workshop (arXiv 2409.05817).
- Wang, Zhang and Lin, *Image Quality Assessment for Machines: Paradigm, Large-scale Database, and Models* (arXiv 2508.19850).
- Ding et al., *ML-CLIPSim: Multi-Layer CLIP Similarity for Machine-Oriented Image Quality* (arXiv 2605.09479).

## AI assistance

Much of the code was written with the help of an AI assistant (Claude). The experiments were run, checked and analysed by the author.
