"""
Week 3 (Tue 17 Nov): band attenuation.

Band noise ADDS something to one band. Attenuation REMOVES part of what is already in
one band: the band is turned down by a factor (1 - alpha).

    attenuated = img - alpha x (band image)
    alpha = 0 -> unchanged,  alpha = 1 -> the band is deleted entirely

Why subtract alpha x (band image) instead of rebuilding the image from all its parts?
Both give the same result, because the DC part and the band images add up exactly to the
image. Subtracting touches only the one band, so it is shorter and can't accidentally drop
or double another part.

Why the mean colour (DC) never changes: every band image has zero mean (the DC part is
kept separate in both transforms), so subtracting a multiple of one leaves the mean as is.

Choosing alpha for a target PSNR (derivation)
--------------------------------------------
The error added is  e = alpha x (band image).  The band image's energy (sum of squares)
equals the band's coefficient energy E_b, because both transforms are orthonormal
(Parseval). So, with N = 3 x 224 x 224 pixel values,

    MSE = alpha^2 x E_b / N
    PSNR = 10 log10(1 / MSE) = target   =>   alpha = sqrt(10^(-target/10) x N / E_b)

Deleting the band entirely (alpha = 1) gives  removal_PSNR = 10 log10(N / E_b),  so
equivalently  alpha = 10^((removal_PSNR - target) / 20).
If the band holds too little energy, alpha comes out above 1: even deleting the whole band
can't bring PSNR down to the target. alpha is returned as is, and the caller skips that
image-band pair (that's why the analysis uses the common subset of images).
"""

import numpy as np

from band_noise import TRANSFORMS
from bands import band_components, dwt_components

COMPONENTS = {"dct": band_components, "dwt": dwt_components}
N_PIXEL_VALUES = 3 * 224 * 224


def attenuate(img: np.ndarray, transform: str, band: int, alpha: float) -> np.ndarray:
    """img float64 in [0, 1], (224, 224, 3) -> float32 image with `band` turned down by alpha, clipped."""
    _, parts = COMPONENTS[transform](img)
    return np.clip(img - alpha * parts[band], 0.0, 1.0).astype(np.float32)


def attenuation_alpha(img: np.ndarray, transform: str, band: int, target_psnr: float) -> float:
    """The alpha that gives exactly target_psnr before clipping. Not capped: > 1 means unreachable."""
    e_b = TRANSFORMS[transform]["energy"](img)[band]
    return float(np.sqrt(10.0 ** (-target_psnr / 10.0) * N_PIXEL_VALUES / e_b))
