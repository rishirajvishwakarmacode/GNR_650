"""
SimCLR data augmentations, implemented from scratch.

No torchvision anywhere -- geometric ops use PIL, photometric ops are plain
PyTorch tensor math. The pipeline reproduces the standard SimCLR augmentation
family (random resized crop, horizontal flip, colour jitter, random grayscale,
Gaussian blur) and emits two independently-augmented views per image for the
contrastive objective.

Flow for one view:

    PIL image
      -> random_resized_crop  (PIL)
      -> random_horizontal_flip (PIL)
      -> to float tensor [3,H,W] in [0,1]
      -> color_jitter          (tensor, prob 0.8)
      -> random_grayscale      (tensor, prob 0.2)
      -> gaussian_blur         (tensor, prob 0.5)
      -> normalize             (tensor)
"""

import math
import random

import torch
import torch.nn.functional as F
from PIL import Image

# Rec. 601 luminance weights, used by grayscale / saturation.
_LUMA = (0.299, 0.587, 0.114)


# ==================================================
# Geometric augmentations (operate on PIL images)
# ==================================================
def random_resized_crop(img, size, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3),
                        max_attempts=10):
    """
    Crop a random area/aspect patch then resize to ``size`` x ``size``.

    Mirrors the standard RandomResizedCrop: sample a target area fraction in
    ``scale`` and an aspect ratio in ``ratio``; retry up to ``max_attempts``
    times for a box that fits, else fall back to a centre crop.
    """
    width, height = img.size
    area = float(width * height)
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))

    for _ in range(max_attempts):
        target_area = area * random.uniform(scale[0], scale[1])
        aspect = math.exp(random.uniform(log_ratio[0], log_ratio[1]))

        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))

        if 0 < w <= width and 0 < h <= height:
            left = random.randint(0, width - w)
            top = random.randint(0, height - h)
            img = img.crop((left, top, left + w, top + h))
            return img.resize((size, size), Image.Resampling.BILINEAR)

    # Fallback: centre crop to the largest valid square, then resize.
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    img = img.crop((left, top, left + side, top + side))
    return img.resize((size, size), Image.Resampling.BILINEAR)


def random_horizontal_flip(img, p=0.5):
    """Flip left-right with probability ``p`` (PIL)."""
    if random.random() < p:
        return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return img


def to_tensor(img):
    """PIL RGB image -> float tensor [3, H, W] in [0, 1]."""
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    t = t.view(img.size[1], img.size[0], 3)  # H, W, C
    return t.permute(2, 0, 1).float().div(255.0).contiguous()


# ==================================================
# Colour-space helpers (tensor, [3,H,W] in [0,1])
# ==================================================
def _grayscale(x):
    """Luminance as a single-channel [1,H,W] tensor."""
    r, g, b = x[0], x[1], x[2]
    gray = _LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b
    return gray.unsqueeze(0)


def rgb_to_hsv(x, eps=1e-8):
    """RGB [3,H,W] in [0,1] -> HSV [3,H,W] with H,S,V all in [0,1]."""
    r, g, b = x[0], x[1], x[2]
    maxc, _ = x.max(dim=0)
    minc, _ = x.min(dim=0)
    v = maxc
    delta = maxc - minc

    s = torch.where(maxc > eps, delta / (maxc + eps), torch.zeros_like(maxc))

    # Hue, piecewise by which channel is the max.
    rc = (maxc - r) / (delta + eps)
    gc = (maxc - g) / (delta + eps)
    bc = (maxc - b) / (delta + eps)

    h = torch.zeros_like(maxc)
    h = torch.where(maxc == r, bc - gc, h)
    h = torch.where(maxc == g, 2.0 + rc - bc, h)
    h = torch.where(maxc == b, 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    h = torch.where(delta > eps, h, torch.zeros_like(h))

    return torch.stack([h, s, v], dim=0)


def hsv_to_rgb(x):
    """HSV [3,H,W] in [0,1] -> RGB [3,H,W] in [0,1]."""
    h, s, v = x[0], x[1], x[2]
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.long() % 6

    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    # Assemble per-sector; stack options and gather by sector index.
    conds = torch.stack([
        torch.stack([v, t, p]),
        torch.stack([q, v, p]),
        torch.stack([p, v, t]),
        torch.stack([p, q, v]),
        torch.stack([t, p, v]),
        torch.stack([v, p, q]),
    ], dim=0)  # [6, 3, H, W]

    idx = i.unsqueeze(0).unsqueeze(0).expand(1, 3, *i.shape)  # [1,3,H,W]
    rgb = torch.gather(conds, 0, idx).squeeze(0)
    return rgb.clamp(0.0, 1.0)


# ==================================================
# Photometric augmentations (tensor)
# ==================================================
def adjust_brightness(x, factor):
    return (x * factor).clamp(0.0, 1.0)


def adjust_contrast(x, factor):
    mean = _grayscale(x).mean()
    return (mean + (x - mean) * factor).clamp(0.0, 1.0)


def adjust_saturation(x, factor):
    gray = _grayscale(x)  # [1,H,W], broadcasts over channels
    return (gray + (x - gray) * factor).clamp(0.0, 1.0)


def adjust_hue(x, delta):
    """Shift hue by ``delta`` in [-0.5, 0.5] (fraction of the colour wheel)."""
    if abs(delta) < 1e-6:
        return x
    hsv = rgb_to_hsv(x)
    hsv[0] = (hsv[0] + delta) % 1.0
    return hsv_to_rgb(hsv)


def color_jitter(x, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1,
                 p=0.8):
    """
    Apply brightness/contrast/saturation/hue jitter in a random order, with
    overall probability ``p`` (the SimCLR colour-distortion block).
    """
    if random.random() >= p:
        return x

    ops = []
    if brightness > 0:
        f = random.uniform(max(0.0, 1 - brightness), 1 + brightness)
        ops.append(lambda t, f=f: adjust_brightness(t, f))
    if contrast > 0:
        f = random.uniform(max(0.0, 1 - contrast), 1 + contrast)
        ops.append(lambda t, f=f: adjust_contrast(t, f))
    if saturation > 0:
        f = random.uniform(max(0.0, 1 - saturation), 1 + saturation)
        ops.append(lambda t, f=f: adjust_saturation(t, f))
    if hue > 0:
        d = random.uniform(-hue, hue)
        ops.append(lambda t, d=d: adjust_hue(t, d))

    random.shuffle(ops)
    for op in ops:
        x = op(x)
    return x


def random_grayscale(x, p=0.2):
    """Convert to grayscale (replicated to 3 channels) with probability ``p``."""
    if random.random() < p:
        gray = _grayscale(x)
        return gray.expand_as(x).contiguous()
    return x


def _gaussian_kernel1d(kernel_size, sigma, device, dtype):
    half = (kernel_size - 1) / 2.0
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - half
    k = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    return k / k.sum()


def gaussian_blur(x, kernel_size, sigma=None, p=0.5):
    """
    Depthwise separable Gaussian blur with probability ``p``.

    ``kernel_size`` is forced odd; ``sigma`` defaults to U(0.1, 2.0) per call.
    Uses reflect padding so borders are not darkened.
    """
    if random.random() >= p:
        return x
    if kernel_size % 2 == 0:
        kernel_size += 1
    if sigma is None:
        sigma = random.uniform(0.1, 2.0)

    channels = x.shape[0]
    k1d = _gaussian_kernel1d(kernel_size, sigma, x.device, x.dtype)
    pad = kernel_size // 2

    xb = x.unsqueeze(0)  # [1,C,H,W]
    xb = F.pad(xb, (pad, pad, pad, pad), mode="reflect")
    # Horizontal then vertical pass (separable).
    kh = k1d.view(1, 1, 1, kernel_size).expand(channels, 1, 1, kernel_size)
    kv = k1d.view(1, 1, kernel_size, 1).expand(channels, 1, kernel_size, 1)
    xb = F.conv2d(xb, kh, groups=channels)
    xb = F.conv2d(xb, kv, groups=channels)
    return xb.squeeze(0)


def solarize(x, p=0.2, threshold=0.5):
    """Invert pixels at or above ``threshold`` with probability ``p`` (BYOL)."""
    if random.random() < p:
        return torch.where(x >= threshold, 1.0 - x, x)
    return x


def normalize(x, mean, std):
    """Per-channel normalisation; ``mean``/``std`` are length-3 sequences."""
    mean_t = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.as_tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x - mean_t) / std_t


# ==================================================
# Composed transforms
# ==================================================
class SimCLRTransform:
    """
    Full single-view SimCLR augmentation: PIL image -> normalised tensor
    ``[3, image_size, image_size]``. Each call samples fresh randomness.
    """

    def __init__(self, image_size, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                 crop_scale=(0.2, 1.0), jitter_strength=1.0,
                 color_jitter_p=0.8, grayscale_p=0.2, blur_p=0.5, solarize_p=0.0):
        self.image_size = image_size
        self.solarize_p = solarize_p
        self.mean = mean
        self.std = std
        self.crop_scale = crop_scale
        s = jitter_strength
        self.jitter = (0.4 * s, 0.4 * s, 0.4 * s, 0.1 * s)  # b, c, sat, hue
        self.color_jitter_p = color_jitter_p
        self.grayscale_p = grayscale_p
        self.blur_p = blur_p
        # SimCLR blur kernel ~ 10% of the image, forced odd.
        k = int(0.1 * image_size)
        self.blur_kernel = k + 1 if k % 2 == 0 else k

    def __call__(self, img):
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = random_resized_crop(img, self.image_size, scale=self.crop_scale)
        img = random_horizontal_flip(img, p=0.5)

        x = to_tensor(img)
        b, c, sat, hue = self.jitter
        x = color_jitter(x, b, c, sat, hue, p=self.color_jitter_p)
        x = random_grayscale(x, p=self.grayscale_p)
        x = gaussian_blur(x, self.blur_kernel, p=self.blur_p)
        if self.solarize_p > 0:
            x = solarize(x, p=self.solarize_p)
        x = normalize(x, self.mean, self.std)
        return x


class TwoViewTransform:
    """Wrap a single-view transform to emit two independent views."""

    def __init__(self, base_transform):
        self.base = base_transform

    def __call__(self, img):
        return self.base(img), self.base(img)


class AsymmetricTwoViewTransform:
    """Emit two views from two different single-view transforms (BYOL)."""

    def __init__(self, transform1, transform2):
        self.transform1 = transform1
        self.transform2 = transform2

    def __call__(self, img):
        return self.transform1(img), self.transform2(img)
