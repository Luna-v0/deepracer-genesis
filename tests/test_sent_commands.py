"""The policy must see the commands it sent, because the car cannot know the delayed ones."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from experiments.camera_motion_features import OracleFeatures
from experiments.camera_motion_features import ShortRoadHistoryFeatures
from experiments.sent_commands import LongSentLastingErrorFeatures
from experiments.sent_commands import SentNoisyCameraFeatures
from experiments.waypoint_policy_features import WaypointActionFeatures


def after_three_steps(features: type[WaypointActionFeatures]) -> list[float]:
    """Sends 0.1, 0.2, 0.3 with a delay of one step and returns the remembered commands."""

    class Bare(features):
        def __init__(self) -> None:
            self.env = SimpleNamespace()
            self.count = 0
            self.mask = torch.zeros(1, 10)
            self.history = torch.zeros(1, 2 * self.remembered)
            self.previous_step = torch.zeros(1, dtype=torch.long)

        def _geometry(self) -> tuple[torch.Tensor, ...]:
            return (torch.zeros(1),) * 3 + (torch.zeros(1, 0),) * 2

        def _road_state(self, *geometry: torch.Tensor) -> tuple[tuple, torch.Tensor]:
            return (), torch.zeros(1, 0)

    built = Bare()
    for step in (1, 2, 3):
        built.env.episode_length_buf = torch.tensor([step])
        built.env.actions = torch.full((1, 2), step / 10)
        built.env.applied_actions = torch.full((1, 2), (step - 1) / 10)
        built.compute()
        built.previous_step = torch.tensor([step])
    return built.history[0].tolist()


@pytest.mark.parametrize(
    ("features", "expected"),
    [
        (SentNoisyCameraFeatures, [0.3, 0.3, 0.2, 0.2]),
        (LongSentLastingErrorFeatures, [0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.0, 0.0]),
        (WaypointActionFeatures, [0.2, 0.2, 0.1, 0.1]),  # the old arms: delayed commands
    ],
)
def test_remembered_commands(features: type[WaypointActionFeatures], expected: list) -> None:
    assert after_three_steps(features) == pytest.approx(expected)


def test_road_history_sees_past_readings_newest_last() -> None:
    features = ShortRoadHistoryFeatures.__new__(ShortRoadHistoryFeatures)
    readings = len(features.columns)
    features.recent = torch.zeros(1, features.past_steps + 1, readings)
    yes, no = torch.tensor([True]), torch.tensor([False])
    features._remember(torch.full((1, readings), 1.0), first=yes, later=no)
    for value in (2.0, 3.0):
        features._remember(torch.full((1, readings), value), first=no, later=yes)
    assert features.recent[0, :, 0].tolist() == [1.0, 1.0, 1.0, 2.0, 3.0]


class OracleRoad(OracleFeatures):
    """The oracle's inputs without the true car values, which need a simulator."""

    compute = WaypointActionFeatures.compute


def test_oracle_sees_four_sent_commands_and_the_road_far_ahead() -> None:
    commands = after_three_steps(OracleRoad)
    assert commands == pytest.approx([0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.0, 0.0])
    assert max(OracleFeatures.ahead_m) >= 9.0
