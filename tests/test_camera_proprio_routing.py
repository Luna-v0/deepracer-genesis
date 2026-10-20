"""Camera policy + routed proprioception (Part K.3 on a camera env).

The actor reads its frames plus a routed vector (last action + speed); the
critic reads the frames plus the full classic state. Training only: the ONNX
exporter still takes camera-only actors.
"""

import pytest
import torch

from deepracer_genesis.envs.features import ClassicFeatures
from deepracer_genesis.envs.signals import SIGNALS
from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    SpecError,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg

CLASSIC = ("v_forward", "v_lateral", "yaw_rate", "lateral", "heading",
           "last_action", "lookahead_xy")
PROPRIO = {"base": CLASSIC, "actor": ("v_forward", "last_action"), "critic": ("*",)}
RES = (64, 48)


def _pipe(routing=PROPRIO, **env_kw):
    return (CameraEnvironment(frame_stack=1, obs_routing=routing, **env_kw)
            >> AsymmetricCameraPolicy(actor_keys=("camera", "obs_actor"),
                                      critic_keys=("camera", "obs_critic"))
            >> PPO())


def test_camera_proprio_spec_builds_with_frames_beside_the_routed_vectors():
    spec = _pipe().build()
    assert spec.available_keys() == ("obs_actor", "obs_critic", "camera")
    cfg = spec_to_train_cfg(spec)
    assert cfg["obs_groups"] == {"actor": ["camera", "obs_actor"],
                                 "critic": ["camera", "obs_critic"]}
    assert cfg["actor"]["class_name"] == "CNNModel"


def test_camera_proprio_learnability_sees_pixels_and_routed_signals():
    spec = _pipe().build()
    actor = spec._signals_for_keys({"camera", "obs_actor"})
    pixels = {n for n, s in SIGNALS.items() if s.pixel_observable}
    assert {"v_forward", "actions"} <= actor and pixels <= actor
    assert spec._signals_for_keys({"camera", "obs_critic"}) == {"*"}


def test_camera_proprio_actor_must_still_read_its_frames():
    pipe = (CameraEnvironment(frame_stack=1, obs_routing=PROPRIO)
            >> AsymmetricCameraPolicy(actor_keys=("obs_actor",),
                                      critic_keys=("camera", "obs_critic"))
            >> PPO())
    with pytest.raises(SpecError):
        pipe.build()


def test_unset_routing_keeps_the_camera_golden_id():
    plain = (CameraEnvironment() >> AsymmetricCameraPolicy() >> PPO()).build()
    assert plain.id() == "115343e98fa5"
    assert _pipe().build().id() != plain.id()


def test_camera_proprio_sim_emits_the_right_shapes_and_the_full_critic_state():
    torch.manual_seed(0)
    spec = _pipe(backend="cpu", resolution=RES, num_envs=2,
                 tracks=("reinvent_base",)).build()
    sim = Builder(spec).sim()
    for _ in range(3):
        obs, *_ = sim.step(torch.tensor([[0.4, 0.6], [-0.3, 0.2]]))
    assert set(obs.keys()) == {"obs_actor", "obs_critic", "camera"}
    assert obs["camera"].shape == (2, 3, RES[1], RES[0])
    assert obs["obs_actor"].shape == (2, 3)
    # actor: speed / max_speed, then the last issued command
    expected = torch.cat([(sim.v_forward / sim.cfg["action"]["max_speed"])[:, None],
                          sim.actions], dim=1)
    assert torch.allclose(obs["obs_actor"], expected)
    assert torch.allclose(obs["obs_actor"][:, 1:], torch.tensor([[0.4, 0.6],
                                                                 [-0.3, 0.2]]))
    # critic: the full classic state, numerically what final_d1's critic read
    classic = ClassicFeatures(sim, {}).compute()
    assert obs["obs_critic"].shape == (2, classic.shape[1])
    assert torch.allclose(obs["obs_critic"], classic)


def test_camera_proprio_actor_is_not_exportable_yet():
    """Training only: the exporter names the routed camera actor and refuses it."""
    from deepracer_genesis.deploy.onnx import _rebuild_actor

    with pytest.raises(NotImplementedError, match="routed"):
        _rebuild_actor(_pipe().build(), {})
