"""
Fri 13 Nov: noise confined to one frequency band, with its strength matched two ways.

  mode "psnr": every band gets the SAME pixel error, so the same PSNR (25, 30, 35 dB).
               This is the main experiment in the proposal.
  mode "snr":  every band gets noise at the SAME fraction of that band's own energy
               (in-band SNR 15, 10, 5 dB). This controls for the fact that at equal PSNR
               the fine bands receive far more noise relative to their content.

How the noise is made (exact, not just on average):
  1. Draw one white Gaussian field w for the image (same w for every band and level,
     so comparisons between bands and levels are paired).
  2. Keep only band b's coefficients of w (DCT or DWT), transform back, remove the mean.
     Because both transforms are orthonormal, the result lives only in band b.
  3. Rescale it so its total energy is exactly the target:
       psnr mode: energy = 10^(-PSNR/10) x number of pixel values
       snr mode:  energy = 10^(-SNR/10) x (energy of the image in band b)
  4. Add to the image and clip to [0, 1]. Before clipping the PSNR (or SNR) is exact;
     clipping lowers the actual error slightly, so the actual PSNR is always recorded.
"""

import numpy as np

from bands import (BAND_NAMES, DWT_BAND_NAMES, band_energy, band_masks, dct2, dwt_band_energy,
                   dwt_band_masks, dwt_forward, dwt_inverse, idct2)

PSNR_LEVELS = (35, 30, 25)   # mild -> strong (dB)
SNR_LEVELS = (15, 10, 5)     # mild -> strong (in-band SNR, dB)

TRANSFORMS = {
    "dct": {"forward": dct2, "inverse": idct2, "masks": band_masks(), "names": BAND_NAMES,
            "energy": band_energy},
    "dwt": {"forward": dwt_forward, "inverse": dwt_inverse, "masks": dwt_band_masks(),
            "names": DWT_BAND_NAMES, "energy": dwt_band_energy},
}


def white_noise(index: int, seed: int = 0, shape=(224, 224, 3)) -> np.ndarray:
    """The image's white noise field. Same for every band, level, mode and transform."""
    return np.random.default_rng((seed, index, 13)).standard_normal(shape)


def unit_band_noise(w: np.ndarray, transform: str, band: int) -> np.ndarray:
    """Project white noise onto one band; zero mean; scaled to total energy 1."""
    t = TRANSFORMS[transform]
    coef = t["forward"](w) * t["masks"][band][..., None]
    n = t["inverse"](coef)
    n = n - n.mean(axis=(0, 1))          # never change mean colour (DC)
    return n / np.sqrt(np.sum(n ** 2))


def target_energy(img: np.ndarray, transform: str, band: int, mode: str, level: float) -> float:
    if mode == "psnr":
        return 10.0 ** (-level / 10.0) * img.size
    if mode == "snr":
        return 10.0 ** (-level / 10.0) * TRANSFORMS[transform]["energy"](img)[band]
    raise ValueError(mode)


def add_band_noise(img: np.ndarray, unit_noise: np.ndarray, energy: float):
    """Returns (perturbed float32 image clipped to [0,1], unclipped image as float64)."""
    raw = img + np.sqrt(energy) * unit_noise
    return np.clip(raw, 0.0, 1.0).astype(np.float32), raw


def band_noise_batch(images_uint8: np.ndarray, start_index: int, transform: str, band: int,
                     mode: str, level: float, seed: int = 0) -> np.ndarray:
    """Perturb a batch of uint8 images; float32 output in [0, 1]."""
    out = np.empty(images_uint8.shape, dtype=np.float32)
    for j, im in enumerate(images_uint8):
        img = im.astype(np.float64) / 255.0
        n = unit_band_noise(white_noise(start_index + j, seed), transform, band)
        out[j], _ = add_band_noise(img, n, target_energy(img, transform, band, mode, level))
    return out
