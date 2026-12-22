"""Deterministic colour preprocessing for the matched S4Q heads."""

from torch import Tensor

COLOUR_ARMS = ("poster4", "gray")


def preprocess_colour(rgb: Tensor, arm: str) -> Tensor:
    """Transform already-resized RGB in [0, 1], with shape (..., 3, H, W)."""
    if arm == "poster4":
        return (rgb * 3).round() / 3
    if arm == "gray":
        red, green, blue = rgb.unbind(-3)
        luma = red * 0.299 + green * 0.587 + blue * 0.114
        return luma.unsqueeze(-3).expand_as(rgb)
    return rgb
