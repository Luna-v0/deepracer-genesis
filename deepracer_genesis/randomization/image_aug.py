"""Pure image-space DR applied env-side on the camera obs.

Two groups of stateless, per-frame effects (mirrors the former
``actuation.ImageAug``):

- *appearance* — brightness, contrast, saturation, hue, blur, cutout, noise.
- *photometric / geometric sensor block* (Part P.2) — barrel distortion, gamma,
  per-channel white balance, vignetting, and brightness-dependent shot noise.
  These model where the sim2real camera gap actually lives (no auto-exposure,
  colour cast, wide-angle distortion, sensor shot noise).

Every effect is opt-in via its key in the ``aug`` dict; an absent key is a
no-op, so old configs behave identically. Temporal effects (observation latency
/ frame drop) are stateful and live env-side, not here.
"""

from __future__ import annotations

import glob
import math
import os
from typing import TYPE_CHECKING

import numpy as np
import torch

from .visual import RGB2YIQ, YIQ2RGB

if TYPE_CHECKING:  # PIL stays a lazy import: only the background knob needs it
    from PIL import Image


def _u(lo: float, hi: float, n: int, device: torch.device,
       generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample n image-broadcastable uniforms in [lo, hi)."""
    if generator is None:
        return lo + (hi - lo) * torch.rand(n, 1, 1, 1, device=device)
    return lo + (hi - lo) * torch.rand(n, 1, 1, 1, device=device, generator=generator)


def _gaussian_kernel(sigma: float, device) -> torch.Tensor:
    """Build a normalized 2D gaussian conv kernel for the given sigma."""
    radius = max(1, int(2 * sigma))
    xs = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k1 = torch.exp(-(xs ** 2) / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    return (k1[:, None] * k1[None, :])[None, None]


def _cutout(x: torch.Tensor, active: torch.Tensor,
            generator: torch.Generator | None = None) -> torch.Tensor:
    """Zero a random rectangle in each active sub-env's image."""
    n, _, h, w = x.shape
    dev = x.device
    kw = {"device": dev} if generator is None else {"device": dev, "generator": generator}
    ph = torch.randint(h // 6, h // 3 + 1, (n,), **kw)
    pw = torch.randint(w // 6, w // 3 + 1, (n,), **kw)
    cy = torch.randint(0, h, (n,), **kw)
    cx = torch.randint(0, w, (n,), **kw)
    ys = torch.arange(h, device=dev)[None, :, None]
    xs = torch.arange(w, device=dev)[None, None, :]
    lo_y, hi_y = (cy - ph // 2)[:, None, None], (cy + ph // 2)[:, None, None]
    lo_x, hi_x = (cx - pw // 2)[:, None, None], (cx + pw // 2)[:, None, None]
    inside = (ys >= lo_y) & (ys < hi_y) & (xs >= lo_x) & (xs < hi_x)
    keep = ~(inside & active[:, None, None])
    return x * keep.unsqueeze(1)


def _radial_grid(h: int, w: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a base sampling grid ``(h, w, 2)`` in [-1, 1] and its radius^2.

    The grid is in ``grid_sample`` (x, y) order; ``r2`` is 0 at the centre and
    1 at the corners.
    """
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack((gx, gy), dim=-1)            # (h, w, 2), (x, y)
    r2 = (gx ** 2 + gy ** 2) / 2.0                  # 0 centre .. 1 corner
    return base, r2


def _barrel_distort(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Apply per-image radial (barrel/pincushion) distortion.

    Each output pixel samples the input at ``p * (1 + k * r2)``, so for
    ``k > 0`` the edges sample further out and straight lines bow outward.

    Args:
        x: Image batch ``(n, c, h, w)``.
        k: Per-image radial coefficient ``(n,)``; positive = barrel,
            negative = pincushion. The real car's lens (fisheye fit k1 =
            -0.157, k2 = -0.058, 2026-10-16) is about +0.29 in this model
            (docs/reference/calibration.md#lens-distortion).

    Returns:
        The resampled batch, same shape as ``x`` (edges held, not wrapped).
    """
    n, _, h, w = x.shape
    base, r2 = _radial_grid(h, w, x.device)         # (h, w, 2), (h, w)
    factor = 1.0 + k.view(n, 1, 1) * r2[None]       # (n, h, w)
    grid = base[None] * factor[..., None]           # (n, h, w, 2)
    return torch.nn.functional.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _crop_resize(x: torch.Tensor, frac: float,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Random per-image crop (up to ``frac`` off) resized back to full size.

    Models field-of-view / principal-point jitter without touching camera
    intrinsics: each image zooms into a random sub-window and is resampled to
    the original resolution.

    Args:
        x: Image batch ``(n, c, h, w)``.
        frac: Max fraction of the frame croppable per image (0 disables).
        generator: Optional torch generator (None uses the global RNG).

    Returns:
        The cropped-and-resized batch, same shape as ``x``.
    """
    n = x.shape[0]
    dev = x.device
    kw = {"device": dev} if generator is None else {"device": dev, "generator": generator}
    scale = 1.0 - torch.rand(n, **kw) * frac            # remaining window (<=1)
    max_t = 1.0 - scale                                  # keep the window on-frame
    tx = (torch.rand(n, **kw) * 2 - 1) * max_t
    ty = (torch.rand(n, **kw) * 2 - 1) * max_t
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = scale; theta[:, 0, 2] = tx
    theta[:, 1, 1] = scale; theta[:, 1, 2] = ty
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    return torch.nn.functional.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=False)


_BG_BANK: dict[tuple[str, int, int, str, int], torch.Tensor] = {}


def _resize_cover(im: Image.Image, w: int, h: int) -> Image.Image:
    """Resize-and-center-crop an image to fill (w, h) exactly, without stretching.

    Args:
        im: A PIL image.
        w: Target width in pixels.
        h: Target height in pixels.

    Returns:
        A PIL image of size (w, h) with aspect ratio preserved (cover, not contain).
    """
    iw, ih = im.size
    scale = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * scale)), max(h, round(ih * scale))
    im = im.resize((nw, nh))
    left, top = (nw - w) // 2, (nh - h) // 2
    return im.crop((left, top, left + w, top + h))


def _load_bg_bank(bg_dir: str, h: int, w: int, device: torch.device,
                  limit: int = 256) -> torch.Tensor:
    """Load and cache a bank of background photos resized to the frame size.

    Args:
        bg_dir: Directory of background images (BG-20k); jpg/jpeg/png are read.
        h: Target frame height in pixels.
        w: Target frame width in pixels.
        device: Torch device the bank tensor lives on.
        limit: Max images to load, keeping the bank small for per-episode DR.

    Returns:
        A ``(m, 3, h, w)`` float tensor in [0, 1]; empty when no images exist.
    """
    key = (bg_dir, h, w, str(device), limit)
    if key in _BG_BANK:
        return _BG_BANK[key]
    from PIL import Image  # lazy: only the background knob pays for it
    paths = sorted(glob.glob(os.path.join(bg_dir, "*.jpg"))
                   + glob.glob(os.path.join(bg_dir, "*.jpeg"))
                   + glob.glob(os.path.join(bg_dir, "*.png")))[:limit]
    imgs = [torch.from_numpy(np.asarray(_resize_cover(Image.open(p).convert("RGB"), w, h)).copy())
            .permute(2, 0, 1) for p in paths]
    bank = ((torch.stack(imgs).float() / 255.0).to(device) if imgs
            else torch.empty(0, 3, h, w, device=device))
    _BG_BANK[key] = bank
    return bank


def _sky_mask(x: torch.Tensor, tol: float = 0.16) -> torch.Tensor:
    """Detect the uniform sky region from each frame's top-edge colour.

    Args:
        x: Image batch ``(n, 3, h, w)`` in [0, 1].
        tol: Max RGB distance to the sky reference colour counted as sky.

    Returns:
        A ``(n, 1, h, w)`` bool mask, dilated 1 px to cover the horizon fringe.
    """
    h = x.shape[-2]
    top = x[:, :, :max(1, h // 20), :]
    ref = top.median(dim=2).values.median(dim=2).values[:, :, None, None]  # (n,3,1,1)
    dist = (x - ref).pow(2).sum(dim=1, keepdim=True).sqrt()                 # (n,1,h,w)
    mask = (dist < tol).float()
    mask = torch.nn.functional.max_pool2d(mask, 3, stride=1, padding=1)     # dilate 1 px
    return mask > 0.5


def _background_composite(x: torch.Tensor, active: torch.Tensor, bg_dir: str,
                          generator: torch.Generator | None = None) -> torch.Tensor:
    """Replace the sky of each active sub-env with a random background photo.

    Args:
        x: Image batch ``(n, 3, h, w)`` in [0, 1].
        active: ``(n,)`` bool selecting which envs receive a new background.
        bg_dir: Directory of background photos (BG-20k).
        generator: Optional torch generator (None uses the global RNG).

    Returns:
        The batch with active envs' sky replaced; track and car left untouched.
    """
    n, _, h, w = x.shape
    bank = _load_bg_bank(bg_dir, h, w, x.device)
    if bank.shape[0] == 0:
        return x
    idx = (torch.randint(0, bank.shape[0], (n,), device=x.device) if generator is None
           else torch.randint(0, bank.shape[0], (n,), device=x.device, generator=generator))
    bg = bank[idx]                                                      # (n,3,h,w)
    sky = _sky_mask(x) & active[:, None, None, None]                    # (n,1,h,w)
    return torch.where(sky, bg, x)


def apply_image_aug(img: torch.Tensor, aug: dict, *,
                    generator: torch.Generator | None = None) -> torch.Tensor:
    """Return img with the sampled augmentations applied, clamped to [0, 1].

    Each effect is skipped when absent from ``aug``; passing ``generator`` keeps
    every draw off the global torch RNG.

    Args:
        img: Float image tensor ``(*B, C, H, W)`` in [0, 1].
        aug: Augmentation config keyed by effect name to its range or scale.
        generator: Optional torch generator (None keeps the global RNG path).

    Returns:
        The augmented image, same shape as ``img``.
    """
    if not aug:
        return img
    lead = img.shape[:-3]
    c, h, w = img.shape[-3:]
    x = img.reshape(-1, c, h, w).clone()
    n, dev = x.shape[0], x.device
    kw = {"device": dev} if generator is None else {"device": dev, "generator": generator}

    # Background DR (route B) first, so the new scenery is part of the scene that
    # the later geometric/photometric effects act on consistently.
    if aug.get("background") and aug.get("background_dir"):
        active = torch.rand(n, **kw) < aug["background"]
        if active.any():
            x = _background_composite(x, active, aug["background_dir"], generator=generator)
    if aug.get("distortion"):
        k = (torch.rand(n, **kw) * 2 - 1) * aug["distortion"]
        x = _barrel_distort(x, k)
    if aug.get("crop"):
        x = _crop_resize(x, aug["crop"], generator=generator)
    if "brightness" in aug:
        x = x * _u(*aug["brightness"], n, dev, generator=generator)
    if "contrast" in aug:
        mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = (x - mean) * _u(*aug["contrast"], n, dev, generator=generator) + mean
    if "gamma" in aug:
        x = x.clamp(min=0.0) ** _u(*aug["gamma"], n, dev, generator=generator)
    if "saturation" in aug:
        gray = x.mean(dim=-3, keepdim=True)
        x = gray + (x - gray) * _u(*aug["saturation"], n, dev, generator=generator)
    if aug.get("hue"):
        theta = (torch.rand(n, **kw) * 2 - 1) * aug["hue"] * 2 * math.pi
        cos, sin = torch.cos(theta), torch.sin(theta)
        rot = torch.zeros(n, 3, 3, device=dev)
        rot[:, 0, 0] = 1.0
        rot[:, 1, 1] = cos; rot[:, 1, 2] = -sin
        rot[:, 2, 1] = sin; rot[:, 2, 2] = cos
        m = YIQ2RGB.to(dev) @ rot @ RGB2YIQ.to(dev)
        x = torch.einsum("nij,njhw->nihw", m, x)
    if aug.get("white_balance"):
        gains = 1.0 + (torch.rand(n, c, 1, 1, **kw) * 2 - 1) * aug["white_balance"]
        x = x * gains
    if aug.get("vignette"):
        strength = torch.rand(n, 1, 1, 1, **kw) * aug["vignette"]
        _, r2 = _radial_grid(h, w, dev)
        x = x * (1.0 - strength * r2[None, None])
    if aug.get("blur"):
        blur_u = (torch.rand(()) if generator is None
                  else torch.rand((), device=generator.device, generator=generator))
        sigma = float(blur_u.item()) * aug["blur"]
        if sigma > 0.05:
            k = _gaussian_kernel(sigma, dev)
            pad = k.shape[-1] // 2
            blurred = torch.nn.functional.conv2d(
                x, k.expand(c, 1, -1, -1), padding=pad, groups=c)
            mask = (torch.rand(n, 1, 1, 1, **kw) < 0.5).float()
            x = mask * blurred + (1 - mask) * x
    if aug.get("cutout"):
        active = torch.rand(n, **kw) < aug["cutout"]
        if active.any():
            x = _cutout(x, active, generator=generator)
    if aug.get("shot_noise"):
        eps = (torch.randn_like(x) if generator is None
               else torch.randn(x.shape, dtype=x.dtype, device=dev, generator=generator))
        x = x + torch.sqrt(x.clamp(min=0.0)) * eps * aug["shot_noise"]
    if aug.get("noise"):
        eps = (torch.randn_like(x) if generator is None
               else torch.randn(x.shape, dtype=x.dtype, device=dev, generator=generator))
        x = x + eps * aug["noise"]

    return x.clamp(0.0, 1.0).reshape(*lead, c, h, w)
