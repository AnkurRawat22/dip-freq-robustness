"""
Baseline perturbations from Liu et al. (JPEG, Gaussian noise, defocus blur).

Every function takes ONE image as float32 in [0, 1], shape (224, 224, 3), and
returns float32 in [0, 1] (clipped). Parameter ranges follow Table 8 of the
paper, with 5 equally spaced severities (level 1 = mildest, 5 = strongest).

Frequency view (useful for the slides):
  - JPEG: quantizes 8x8 block-DCT coefficients, coarsest at high frequencies;
    PIL also halves chroma resolution (4:2:0 subsampling) by default.
  - Gaussian noise: white noise, spread evenly over all frequencies.
  - Defocus blur: a disk-shaped low-pass filter that removes high frequencies.
"""

import io

import cv2
import numpy as np
from PIL import Image

# name -> severity parameters for levels 1..5 (mild -> strong)
SEVERITIES = {
    "jpeg": [70, 60, 50, 40, 30],                   # PIL quality factor
    "gaussian_noise": [0.02, 0.04, 0.06, 0.08, 0.10],  # std dev on [0,1] pixels
    "defocus_blur": [1, 2, 3, 4, 5],                # disk radius in pixels
}


def to_float(img_uint8: np.ndarray) -> np.ndarray:
    return img_uint8.astype(np.float32) / 255.0


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    """Encode to JPEG in memory at the given quality, decode back."""
    as_uint8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(as_uint8).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return to_float(np.asarray(Image.open(buf).convert("RGB")))


def gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add i.i.d. Gaussian noise (same std on every pixel and channel), then clip."""
    noisy = img + rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def disk_kernel(radius: float, supersample: int = 8) -> np.ndarray:
    """
    Normalized disk (pillbox) kernel = the point-spread function of an out-of-focus lens.
    Each kernel cell holds the fraction of its area inside the circle (estimated with
    supersample x supersample sub-pixels), so edges are antialiased, not jagged.
    """
    r = int(np.ceil(radius))
    size = 2 * r + 1
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5   # sub-pixel centres
    coords = np.arange(-r, r + 1)
    yy = coords[:, None, None, None] + offsets[None, None, :, None]
    xx = coords[None, :, None, None] + offsets[None, None, None, :]
    inside = (xx ** 2 + yy ** 2) <= radius ** 2                    # (size, size, ss, ss)
    kernel = inside.mean(axis=(2, 3)).astype(np.float32)
    assert kernel.shape == (size, size)
    return kernel / kernel.sum()


def defocus_blur(img: np.ndarray, radius: float) -> np.ndarray:
    """Convolve each channel with a disk kernel; reflect at the borders."""
    k = disk_kernel(radius)
    out = cv2.filter2D(img, ddepth=-1, kernel=k, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(out, 0.0, 1.0)


def perturb(img: np.ndarray, name: str, level: int, rng: np.random.Generator = None) -> np.ndarray:
    """Apply perturbation `name` at severity `level` (1..5) to one float image."""
    if not 1 <= level <= 5:
        raise ValueError("level must be 1..5")
    p = SEVERITIES[name][level - 1]
    if name == "jpeg":
        return jpeg(img, p)
    if name == "gaussian_noise":
        if rng is None:
            raise ValueError("gaussian_noise needs an rng (for reproducible noise)")
        return gaussian_noise(img, p, rng)
    if name == "defocus_blur":
        return defocus_blur(img, p)
    raise KeyError(name)


def perturb_batch(images_uint8: np.ndarray, start_index: int, name: str, level: int,
                  seed: int = 0) -> np.ndarray:
    """
    Perturb a batch of uint8 images. Noise for image i is drawn from
    default_rng((seed, i, level)), so it is identical no matter how you batch,
    and identical across reruns.
    """
    out = np.empty(images_uint8.shape, dtype=np.float32)
    for j, img in enumerate(images_uint8):
        rng = np.random.default_rng((seed, start_index + j, level))
        out[j] = perturb(to_float(img), name, level, rng)
    return out
