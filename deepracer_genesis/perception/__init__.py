"""Camera-based perception: a frozen CNN standing in for privileged state.

The CNN predicts the channels of ``PerceptionFeatures`` a real DeepRacer has no
sensor for; the rest stay computed onboard.
"""

from deepracer_genesis.perception.features import (
    CHANNEL_NAMES,
    SIGMA,
    CNNPerceptionFeatures,
    NoisyPerceptionFeatures,
)
from deepracer_genesis.perception.model import (
    DEFAULT_ARCH,
    PerceptionCNN,
    load_checkpoint,
    save_checkpoint,
)
from deepracer_genesis.perception.unet_encoder import (
    UNetEncoderMLP,
    rebuild_unet_encoder,
)

__all__ = [
    "CHANNEL_NAMES",
    "DEFAULT_ARCH",
    "SIGMA",
    "CNNPerceptionFeatures",
    "NoisyPerceptionFeatures",
    "PerceptionCNN",
    "UNetEncoderMLP",
    "load_checkpoint",
    "rebuild_unet_encoder",
    "save_checkpoint",
]
