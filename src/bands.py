"""
Frequency-band decomposition (Week 2): DCT bands (Tue 10 / Wed 11 Nov) and DWT bands (Thu 12 Nov).
Both use the same interface, so the band experiments work with either:
    *_components(img) -> (dc_image, [band images])     DC + bands sum to img
    *_band_energy(img), *_band_energy_batch(images)
    *_forward(img) / *_inverse(coef), plus boolean band masks over the coefficient array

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


# ================================================================ DWT bands (Thu 12 Nov)
"""
3-level 2D DWT with the Daubechies-2 wavelet, mode="periodization", per RGB channel.
Periodization makes the transform orthonormal with exactly 224 x 224 coefficients
(the default mode pads the borders, adds coefficients and breaks Parseval).

Coefficients are packed in the standard pyramid layout:
    A3 = [0:28, 0:28]            approximation, everything coarser than ~16 px
    D3 = [0:56, 0:56] minus A3   level-3 details, ~8-16 px
    D2 = [0:112, 0:112] minus D3 level-2 details, ~4-8 px
    D1 = the rest                level-1 details, ~2-4 px (finest)
Each detail level holds horizontal, vertical and diagonal subbands.

Rough correspondence to the DCT octave bands: A3 ~ B1+B2+B3, D3 ~ B4, D2 ~ B5, D1 ~ B6.
Wavelet bands overlap more than DCT bands (short filters), but they are localized in
space, which is the reason to use both.

The image mean (DC) lives entirely in A3. As with the DCT, it is removed before the
transform and kept separate, so no band experiment ever changes overall brightness.
"""

WAVELET = "db2"
DWT_LEVEL = 3
DWT_MODE = "periodization"
DWT_BAND_NAMES = ("A3", "D3", "D2", "D1")
DWT_PERIODS = ("> 16 px", "8–16 px", "4–8 px", "2–4 px")


def _pack(coeffs) -> np.ndarray:
    """pywt.wavedec2 output -> one (H, W, C) array in pyramid layout."""
    a = coeffs[0]
    out = a
    for (ch, cv, cd) in coeffs[1:]:
        top = np.concatenate([out, ch], axis=1)
        bottom = np.concatenate([cv, cd], axis=1)
        out = np.concatenate([top, bottom], axis=0)
    return out


def _unpack(arr: np.ndarray, level: int = DWT_LEVEL):
    """Inverse of _pack."""
    h = arr.shape[0]
    s = h >> level
    coeffs = [arr[:s, :s]]
    for _ in range(level):
        coeffs.append((arr[:s, s:2 * s], arr[s:2 * s, :s], arr[s:2 * s, s:2 * s]))
        s *= 2
    return coeffs


def dwt_forward(img: np.ndarray) -> np.ndarray:
    import pywt
    coeffs = pywt.wavedec2(np.asarray(img, dtype=np.float64), WAVELET, mode=DWT_MODE,
                           level=DWT_LEVEL, axes=(0, 1))
    return _pack(coeffs)


def dwt_inverse(arr: np.ndarray) -> np.ndarray:
    import pywt
    return pywt.waverec2(_unpack(arr), WAVELET, mode=DWT_MODE, axes=(0, 1))


def dwt_band_masks(h: int = SIZE, w: int = SIZE, level: int = DWT_LEVEL) -> np.ndarray:
    """Boolean masks over the packed coefficient array, shape (level + 1, h, w)."""
    masks = np.zeros((level + 1, h, w), dtype=bool)
    s = h >> level
    masks[0, :s, :s] = True
    covered = masks[0].copy()
    for j in range(1, level + 1):
        s *= 2
        region = np.zeros((h, w), dtype=bool)
        region[:s, :s] = True
        masks[j] = region & ~covered
        covered |= region
    return masks


_DWT_MASKS = dwt_band_masks()
DWT_BAND_SIZES = _DWT_MASKS.sum(axis=(1, 2))  # 784, 2352, 9408, 37632 per channel


def dwt_components(img: np.ndarray):
    """(dc_image, [A3, D3, D2, D1 images]); all float64; they sum exactly to img."""
    img = np.asarray(img, dtype=np.float64)
    dc = np.broadcast_to(img.mean(axis=(0, 1)), img.shape).copy()
    arr = dwt_forward(img - dc)
    parts = [dwt_inverse(arr * m[..., None]) for m in _DWT_MASKS]
    return dc, parts


def dwt_band_energy(img: np.ndarray) -> np.ndarray:
    """Sum of squared DWT coefficients per band (DC removed, all channels). Shape (4,)."""
    img = np.asarray(img, dtype=np.float64)
    sq = dwt_forward(img - img.mean(axis=(0, 1))) ** 2
    return np.array([sq[m].sum() for m in _DWT_MASKS])


def dwt_band_energy_batch(images_uint8: np.ndarray) -> np.ndarray:
    return np.stack([dwt_band_energy(im.astype(np.float64) / 255.0) for im in images_uint8])
