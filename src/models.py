"""
Model loading, embedding and CLIP zero-shot classification.

Both encoders take images that are ALREADY 224x224 (prepare_data.py did the
resize + crop), so we skip each model's own resize and apply only its
mean/std normalization. Embeddings are L2-normalized float32.

Models run in fp32: drift from mild perturbations can be ~0.01, which is
close to fp16 rounding error. Both models fit in 4 GB in fp32.
"""

import numpy as np
import torch
import torch.nn.functional as F

# Normalization constants. CLIP and DINOv2 use different values.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)  # used by DINOv2
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGE_SIZE = 224


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Encoder:
    """Wraps a frozen image encoder with its normalization and an embed() method."""

    def __init__(self, name, forward_fn, mean, std, device):
        self.name = name
        self.forward_fn = forward_fn
        self.device = device
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def embed(self, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """
        images: (N, 224, 224, 3), either uint8 in [0, 255] or float in [0, 1].
        Returns (N, D) float32, each row L2-normalized.
        """
        if images.ndim != 4 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(f"expected (N, 224, 224, 3), got {images.shape}")
        is_uint8 = images.dtype == np.uint8
        if not is_uint8 and (images.min() < -1e-6 or images.max() > 1 + 1e-6):
            raise ValueError("float images must be in [0, 1]; clip after perturbing")

        out = []
        for start in range(0, len(images), batch_size):
            batch = np.ascontiguousarray(images[start:start + batch_size])
            x = torch.from_numpy(batch).to(self.device, dtype=torch.float32)
            if is_uint8:
                x = x / 255.0
            x = x.permute(0, 3, 1, 2)            # NHWC -> NCHW
            x = (x - self.mean) / self.std
            e = self.forward_fn(x).float()
            out.append(F.normalize(e, dim=-1).cpu())
        return torch.cat(out).numpy()


def load_clip(device=None, pretrained="openai"):
    """
    CLIP ViT-B/32 with OpenAI weights. Returns (Encoder, model, tokenizer).

    OpenAI trained CLIP with the QuickGELU activation, so the matching open_clip config is
    "ViT-B-32-quickgelu". Plain "ViT-B-32" uses standard GELU, which silently runs the
    OpenAI weights with the wrong activation (open_clip prints a "QuickGELU mismatch" warning).
    """
    import open_clip

    device = device or get_device()
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained=pretrained)
    model = model.to(device).eval().float()
    tokenizer = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    encoder = Encoder("clip_vitb32", model.encode_image, CLIP_MEAN, CLIP_STD, device)
    return encoder, model, tokenizer


def load_dino(device=None, pretrained=True):
    """DINOv2 ViT-S/14. Output is the 384-d CLS embedding."""
    device = device or get_device()
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=pretrained)
    model = model.to(device).eval().float()
    return Encoder("dinov2_vits14", model, IMAGENET_MEAN, IMAGENET_STD, device)


@torch.inference_mode()
def clip_text_embeddings(model, tokenizer, class_names, template="a photo of a {}.", device=None):
    """One L2-normalized text embedding per class, shape (C, 512)."""
    device = device or get_device()
    prompts = [template.format(name) for name in class_names]
    tokens = tokenizer(prompts).to(device)
    t = model.encode_text(tokens).float()
    return F.normalize(t, dim=-1).cpu().numpy()


def zero_shot_predict(image_emb: np.ndarray, text_emb: np.ndarray) -> np.ndarray:
    """Predicted class index per image: the most similar class text embedding."""
    return (image_emb @ text_emb.T).argmax(axis=1)


def cosine_drift(e_clean: np.ndarray, e_pert: np.ndarray) -> np.ndarray:
    """Per-image drift = 1 - cosine similarity (inputs already L2-normalized)."""
    return 1.0 - np.sum(e_clean.astype(np.float64) * e_pert.astype(np.float64), axis=1)
