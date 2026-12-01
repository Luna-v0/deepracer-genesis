"""Quantisation evaluator: snapping a continuous command onto a table."""

import pytest
import torch
from tensordict import TensorDict

from deepracer_genesis.action_table import build_action_table, command_from_speed
from deepracer_genesis.experiment.quantise import QuantisedActor
from deepracer_genesis.physics.limits import MAX_SPEED, MAX_STEERING_DEG, MIN_SPEED

CAPS = {"max_steering_deg": MAX_STEERING_DEG, "min_speed": MIN_SPEED,
        "max_speed": MAX_SPEED}
THROTTLE = {"throttle_scale": 0.45, "throttle_deadband": 0.35}


class _FixedActor:
    """Returns one fixed continuous command for every env."""

    def __init__(self, command):
        self.command = torch.tensor(command, dtype=torch.float32)

    def __call__(self, td):
        td["action"] = self.command.repeat(td.batch_size[0], 1)
        return td


def _td(n: int = 2) -> TensorDict:
    return TensorDict({"state": torch.zeros(n, 4)}, batch_size=[n])


def test_quantised_actor_emits_table_indices():
    table = build_action_table((-15, 0, 15), (1.5, 1.85), CAPS, THROTTLE)
    slow = command_from_speed(1.5, CAPS, THROTTLE)["action"]
    actor = QuantisedActor(_FixedActor([14.0 / 30.0, slow]), table, CAPS,
                           THROTTLE)
    out = actor(_td(2))
    assert out["action"].tolist() == [4, 4]      # (15 deg, 1.5 m/s)


def test_quantised_actor_clips_unbounded_means():
    """rsl-rl means are unbounded; the env clips, so the snap must too."""
    table = build_action_table((-30, 0, 30), (1.5,), CAPS, THROTTLE)
    actor = QuantisedActor(_FixedActor([5.0, -5.0]), table, CAPS, THROTTLE)
    out = actor(_td(1))
    assert int(out["action"][0]) in (0, 2)      # a table edge, not an index > K
    assert actor.summary()["steer_deg"] <= 30.0 + 1e-6


def test_quantisation_error_is_measured_in_physical_units():
    table = build_action_table((-15, 0, 15), (1.5,), CAPS, THROTTLE)
    # 5 deg off the straight-ahead entry and 0.1 m/s fast
    cmd = command_from_speed(1.6, CAPS, THROTTLE)["action"]
    actor = QuantisedActor(_FixedActor([5.0 / 30.0, cmd]), table, CAPS,
                           THROTTLE)
    actor(_td(1))
    summary = actor.summary()
    assert summary["steer_deg"] == pytest.approx(5.0, abs=0.2)
    assert 0.0 < summary["speed_mps"] < 0.2


def test_quantised_actor_preserves_everything_but_the_action():
    table = build_action_table((0, 15), (1.5,), CAPS, THROTTLE)
    td = _td(3)
    td["extra"] = torch.ones(3)
    out = QuantisedActor(_FixedActor([0.0, 0.0]), table, CAPS, THROTTLE)(td)
    assert torch.equal(out["extra"], torch.ones(3))
    assert out["action"].shape == (3,)
