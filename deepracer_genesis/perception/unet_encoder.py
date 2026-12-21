"""Rebuild the ``unet_enc_mlp`` encoder-only U-Net arm from its sweep checkpoint.

The arm is the cnn_arch_search candidate ``UNetEncoderMLP``: a four-stage
BatchNorm U-Net encoder, an adaptive 3x4 average pool plus a global max over
the bottleneck, and a 1664 -> 256 -> 7 MLP head. It reads the same 12-channel
120x160 frame stack as the v1 CNN and emits the seven normalized perception
targets in the v1 channel order, so the frozen-feature contract is unchanged.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["ARM", "IN_CHANNELS", "N_TARGETS", "UNetEncoderMLP",
           "is_unet_encoder_payload", "rebuild_unet_encoder"]

#: Arm key carried by the sweep checkpoints this loader rebuilds.
ARM: str = "unet_enc_mlp"
#: Channels of the 4-frame RGB stack the arm reads.
IN_CHANNELS: int = 12
#: Perception targets the arm emits (the v1 seven-channel contract).
N_TARGETS: int = 7
#: Seconds between the stacked frames the sweep corpus was collected at.
FRAME_INTERVAL_S: float = 0.07


def _conv_bn_relu(c_in: int, c_out: int, k: int = 3, stride: int = 2,
                  padding: int = 1, groups: int = 1) -> nn.Sequential:
    """Return a Conv2d + BatchNorm2d + ReLU block.

    Args:
        c_in: Input channels.
        c_out: Output channels.
        k: Kernel size.
        stride: Convolution stride.
        padding: Zero padding.
        groups: Convolution groups.

    Returns:
        The sequential block.
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, stride=stride, padding=padding, groups=groups,
                  bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class UNetEncoderMLP(nn.Module):
    """Encoder-only U-Net with BatchNorm and a pooled bottleneck MLP head.

    Attributes:
        arch: Contract the feature set reads (input channels, target count,
            input geometry and arm key), mirroring ``PerceptionCNN.arch``.
        frame_interval_s: Seconds between the stacked frames the arm was
            trained on, set by the loader from the sweep corpus contract.
    """

    def __init__(self, n_targets: int = N_TARGETS) -> None:
        """Build the encoder-only U-Net front.

        Args:
            n_targets: Output target width.
        """
        super().__init__()
        widths = [16 * (2 ** i) for i in range(4)]
        enc = []
        prev = IN_CHANNELS
        for width in widths:
            enc.append(nn.Sequential(
                _conv_bn_relu(prev, width, 3, stride=1, padding=1),
                _conv_bn_relu(width, width, 3, stride=1, padding=1),
            ))
            prev = width
        self.enc = nn.ModuleList(enc)
        self.down = nn.MaxPool2d(2)
        self.dense_dim = widths[-1] * 3 * 4 + widths[-1]
        self.head = nn.Sequential(
            nn.Linear(self.dense_dim, 256), nn.ReLU(inplace=True),
            nn.Linear(256, n_targets))
        self.arch = {"in_channels": IN_CHANNELS, "n_targets": int(n_targets),
                     "input_hw": (120, 160), "arm": ARM}
        self.frame_interval_s: float | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return target predictions from a frame stack.

        Args:
            x: ``(B, 12, 120, 160)`` float stack.

        Returns:
            ``(B, 7)`` predictions.
        """
        h = x
        for i, block in enumerate(self.enc):
            h = block(h)
            if i < 3:
                h = self.down(h)
        pooled = F.adaptive_avg_pool2d(h, (3, 4)).reshape(h.shape[0], -1)
        peak = h.amax(dim=(2, 3))
        return self.head(torch.cat([pooled, peak], dim=1))


def is_unet_encoder_payload(state: dict) -> bool:
    """Return whether a loaded checkpoint payload is an ``unet_enc_mlp`` cell.

    Args:
        state: Checkpoint payload as returned by ``torch.load``.

    Returns:
        True when the payload names the arm, or carries its ``enc.*``/``head.*``
        state dict with no v1 ``arch`` block.
    """
    if not isinstance(state, dict) or "state_dict" not in state:
        return False
    if state.get("arm") == ARM:
        return True
    if "arch" in state:
        return False
    keys = state["state_dict"].keys()
    return any(k.startswith("enc.") for k in keys) and any(
        k.startswith("head.") for k in keys)


def rebuild_unet_encoder(state: dict, map_location: str = "cpu"
                         ) -> UNetEncoderMLP:
    """Rebuild the arm from its cell payload with the evaluated weights loaded.

    The sweep evaluates the EMA arm when it exists (``eval_state == "ema"``),
    so the raw parameters are overlaid with ``ema_shadow`` exactly as the
    sweep's own eval harness does, while BatchNorm buffers stay from
    ``state_dict``.

    Args:
        state: Loaded checkpoint payload.
        map_location: Device the rebuilt net's state is loaded onto.

    Returns:
        The rebuilt network in eval mode with ``arch`` and the corpus frame
        interval attached.
    """
    raw = dict(state["state_dict"])
    if state.get("eval_state") == "ema" and state.get("ema_shadow"):
        raw.update(state["ema_shadow"])
    n_targets = int(raw["head.2.weight"].shape[0])
    net = UNetEncoderMLP(n_targets=n_targets)
    net.load_state_dict(raw, strict=True)
    net.frame_interval_s = FRAME_INTERVAL_S
    return net.to(map_location).eval()
