"""
Frequency-band decomposition (Week 2). DCT part: Tue 10 / Wed 11 Nov. DWT part is added on Thu 12 Nov.

DCT bands
---------
Global orthonormal 2D DCT-II per RGB channel (scipy, norm="ortho", float64).
Coefficient (u, v) of a 224x224 image has normalized radial frequency

    r = sqrt((u / 224)^2 + (v / 224)^2),

where r = 1 is the Nyquist frequency along an axis (a 2-pixel period) and the
corner reaches r = 1.41. A frequency r has a spatial period of 2 / r pixels.

Six octave bands (each band doubles the frequency of the previous one):

    band  r range          period (pixels)   coefficients per channel
    B1    0     - 1/32     > 64  (coarsest)     42   (DC excluded)
    B2    1/32  - 1/16     32 - 64             123
    B3    1/16  - 1/8      16 - 32             474
    B4    1/8   - 1/4       8 - 16           1,876
    B5    1/4   - 1/2       4 - 8            7,440
    B6    1/2   - 1.41     < 4   (finest)    40,220

The DC coefficient (u = v = 0, the mean colour of each channel) is kept separate
and never perturbed: changing it only shifts brightness, which is not a
frequency effect.

Because the DCT is orthonormal, Parseval holds: the squared error added to any
set of coefficients equals the squared error in pixel space. This is what makes
the matched-PSNR experiments exact.
"""

import numpy as np
from scipy.fft import dctn, idctn

SIZE = 224
BAND_EDGES = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, np.inf)
BAND_NAMES = ("B1", "B2", "B3", "B4", "B5", "B6")


# ---------------------------------------------------------------- transforms
def dct2(img: np.ndarray) -> np.ndarray:
    """Orthonormal 2D DCT of each channel. img (H, W, C) -> coefficients (H, W, C), float64."""
    return dctn(np.asarray(img, dtype=np.float64), axes=(0, 1), norm="ortho")


def idct2(coef: np.ndarray) -> np.ndarray:
    """Inverse of dct2."""
    return idctn(coef, axes=(0, 1), norm="ortho")


# ---------------------------------------------------------------- band masks
def radial_frequency(h: int = SIZE, w: int = SIZE) -> np.ndarray:
    u = np.arange(h)[:, None] / h
    v = np.arange(w)[None, :] / w
    return np.sqrt(u ** 2 + v ** 2)


def band_masks(h: int = SIZE, w: int = SIZE, edges=BAND_EDGES) -> np.ndarray:
    """
    Boolean masks, shape (n_bands, h, w). Band k holds coefficients with
    edges[k] <= r < edges[k+1]. The DC coefficient belongs to no band.
    """
    r = radial_frequency(h, w)
    masks = np.stack([(r >= lo) & (r < hi) for lo, hi in zip(edges[:-1], edges[1:])])
    masks[:, 0, 0] = False
    return masks


def dc_mask(h: int = SIZE, w: int = SIZE) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[0, 0] = True
    return m


_MASKS = band_masks()
BAND_SIZES = _MASKS.sum(axis=(1, 2))  # coefficients per channel in each band


# ---------------------------------------------------------------- decomposition
def band_components(img: np.ndarray, masks: np.ndarray = None):
    """
    Split an image into its DC part plus one spatial image per band.
    Returns (dc_image, [band_image_1, ..., band_image_n]); all float64, same
    shape as img. They sum exactly to img. Band images are zero-mean and can be
    negative.
    """
    masks = _MASKS if masks is None else masks
    coef = dct2(img)
    dc = idct2(coef * dc_mask(*img.shape[:2])[..., None])
    parts = [idct2(coef * m[..., None]) for m in masks]
    return dc, parts


def band_energy(img: np.ndarray, masks: np.ndarray = None) -> np.ndarray:
    """Sum of squared DCT coefficients in each band (all channels). Shape (n_bands,)."""
    masks = _MASKS if masks is None else masks
    sq = dct2(img) ** 2
    return np.array([sq[m].sum() for m in masks])


def band_energy_batch(images_uint8: np.ndarray, masks: np.ndarray = None) -> np.ndarray:
    """Band energies for a batch of uint8 images, each scaled to [0, 1]. Shape (N, n_bands)."""
    return np.stack([band_energy(im.astype(np.float64) / 255.0, masks) for im in images_uint8])
