"""Policy inputs with the commands that the policy sent, as the node on the car knows them.

The other arms show the command that the car follows at this moment. With a command delay
that is an older one, and the real car cannot know which.
"""

from __future__ import annotations

from experiments.camera_blind_spot import BlindSpotFeatures
from experiments.camera_lasting_errors import LastingErrorFeatures
from experiments.waypoint_policy_features import NoisyCameraFeatures


class SentNoisyCameraFeatures(NoisyCameraFeatures):
    """Errors that are new at every step."""

    sees_sent_commands = True


class SentLastingErrorFeatures(LastingErrorFeatures):
    """Errors that last several steps."""

    sees_sent_commands = True


class SentBlindSpotFeatures(BlindSpotFeatures):
    """Lasting errors plus the blind spot."""

    sees_sent_commands = True


class LongSentBlindSpotFeatures(SentBlindSpotFeatures):
    """The blind spot and four sent commands."""

    remembered = 4


class LongSentLastingErrorFeatures(SentLastingErrorFeatures):
    """Lasting errors and four sent commands: more than fit in the longest delay (180 ms)."""

    remembered = 4


SENT_ARMS = {
    "F-cam-noisy-sent": SentNoisyCameraFeatures,
    "F-cam-lasting-sent": SentLastingErrorFeatures,
    "F-cam-blind-sent": SentBlindSpotFeatures,
    "F-cam-lasting-sent4": LongSentLastingErrorFeatures,
    "F-cam-blind-sent4": LongSentBlindSpotFeatures,
}
