"""Opt-in "looks" for the Madrona renderer: fixed exposure, sky and camera-response settings.

Madrona shades a surface as ``(sum_i I_i * max(0, n.l_i) + 0.05) * albedo``: sRGB
textures are decoded to linear, lit, and encoded back to sRGB, the ambient term is a
constant in the shader, the scene's background colour is not drawn (empty pixels stay
``(0, 0, 0)``), and a ``Surface`` colour (the ground plane's) is taken as linear. At the
default ``light_intensity=6.0`` a flat surface is lit 5.42x, so the ground and the
white lines clip to white.

A look replaces those settings with fixed ones, chosen per look:

* ``light_intensity`` sets the flat-ground gain;
* ``field_srgb`` decodes the plane's ``field_color`` from sRGB, like the textures;
* the frame then goes through a per-channel affine ``y = gain * x + offset``
  (8-bit units, rounded, clamped), and the pixels Madrona left empty take
  ``sky_rgb`` (or ``vision.background_color`` when that is None).

It is deterministic and runs on the raw uint8 frame, before the world-colour DR and
the rest of the camera chain. Nothing here is drawn at random.

Genesis-free (torch only): spec validation imports :data:`LOOKS`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

#: Madrona's ambient term, a constant in its rasterizer shader
#: (gs_madrona src/render/shaders/batch_draw_rgb.hlsl, ``ambient = 0.05``)
MADRONA_AMBIENT = 0.05
#: the renderer's directional light (envs/renderers.py MadronaRenderer._build)
LIGHT_DIR = (0.4, 0.3, -1.0)


def flat_gain_intensity(gain: float = 1.0) -> float:
    """Light intensity that lights a flat, upward-facing surface by ``gain``.

    Args:
        gain: The wanted linear gain on a horizontal surface (1 renders an sRGB
            texture or palette colour at its authored value).

    Returns:
        ``(gain - ambient) / cos(theta)``, theta the light's angle from vertical.
    """
    cos_theta = -LIGHT_DIR[2] / math.sqrt(sum(c * c for c in LIGHT_DIR))
    return (gain - MADRONA_AMBIENT) / cos_theta


#: The looks (docs/concepts/renderers.md, "Madrona looks").
#:
#: "neutral": surfaces rendered at their authored colour (flat gain 1, field_color
#: read as sRGB) and the empty pixels filled with ``vision.background_color``
#: (``sky_rgb`` None), as the rasterizer draws them; no camera response.
#:
#: "calibrated": the same scene settings, then the car camera's response, fitted by
#: least squares on per-surface medians (road, dash, line, ground) of the palette
#: track (lab_twin_stadium, whose palette is the printed lab mat's) against real
#: onboard frames (fit on four, checked on two held out). The sky is the fit frames'
#: median above the walls (the lab's room).
LOOKS: dict[str, dict] = {
    "neutral": {
        "light_intensity": flat_gain_intensity(1.0),
        "field_srgb": True,
        "gain": (1.0, 1.0, 1.0),
        "offset": (0.0, 0.0, 0.0),
        "sky_rgb": None,
    },
    "calibrated": {
        "light_intensity": flat_gain_intensity(1.0),
        "field_srgb": True,
        "gain": (0.8895, 0.8895, 0.8895),
        "offset": (32.5436, 33.0202, 45.3537),
        "sky_rgb": (146, 74, 60),
    },
}


def get_look(name: str | None,
             background_color: Sequence[float] | None = None) -> dict | None:
    """Return the settings of the look named ``name`` (None -> None).

    Args:
        name: A key of :data:`LOOKS`, or None for no look.
        background_color: The scene's ``vision.background_color`` (RGB in
            [0, 1]); fills the sky of a look whose ``sky_rgb`` is None.

    Returns:
        A copy of the look's settings with a concrete ``sky_rgb``, or None.

    Raises:
        ValueError: If ``name`` is not a known look, or the look takes its sky
            from ``background_color`` and none is given.
    """
    if name is None:
        return None
    if name not in LOOKS:
        raise ValueError(f"unknown look {name!r}; available: {sorted(LOOKS)}")
    look = dict(LOOKS[name])
    if look["sky_rgb"] is None:
        if background_color is None:
            raise ValueError(f"look {name!r} fills the sky with vision.background_color")
        look["sky_rgb"] = tuple(round(255.0 * float(c)) for c in background_color)
    return look


def srgb_to_linear(rgb: Sequence[float]) -> tuple[float, ...]:
    """Decode sRGB components in [0, 1] to linear light (IEC 61966-2-1)."""
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                 for c in (float(v) for v in rgb))


def apply_look(rgb: torch.Tensor, look: dict) -> torch.Tensor:
    """Apply a look's camera response and sky fill to raw Madrona frames.

    Args:
        rgb: ``(..., H, W, 3)`` uint8 frames straight off the renderer.
        look: Settings from :func:`get_look` (``sky_rgb`` resolved).

    Returns:
        A uint8 tensor of the same shape and device: ``round(gain * x + offset)``
        clamped to [0, 255] per channel, with ``sky_rgb`` wherever the input pixel
        is exactly ``(0, 0, 0)`` (nothing drawn). The output stays uint8, so with
        the DR off the observation is still exactly ``uint8 / 255``.
    """
    dev = rgb.device
    gain = torch.tensor(look["gain"], dtype=torch.float32, device=dev)
    offset = torch.tensor(look["offset"], dtype=torch.float32, device=dev)
    sky = torch.tensor(look["sky_rgb"], dtype=torch.uint8, device=dev)
    empty = rgb.amax(dim=-1, keepdim=True) == 0
    out = torch.addcmul(offset, rgb.float(), gain).round_().clamp_(0.0, 255.0)
    return torch.where(empty, sky, out.to(torch.uint8))
