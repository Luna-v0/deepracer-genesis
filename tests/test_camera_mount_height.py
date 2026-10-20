"""Camera mount height: the z offset knob (sim-to-car calibration).

Sim-to-car calibration (2026-10-17): the sim's camera sits ~16 cm up, the
measured car value is 13.5 cm (car-session-2026-10-16, hand-measured lens
height). Spec-level checks are GPU-free; the sim check builds a small CPU
(rasterizer) sim and reads the mount offset back off the attached camera,
the same pattern test_camera_geometry_dr.py uses for FOV/pitch DR.
"""

import pytest
import torch

from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationCamera,
    FeatureEnvironment,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.randomization.visual import sample_mount_height

RES = (64, 48)


def _camera(*stages, **env_kw):
    pipe = CameraEnvironment(**env_kw)
    for stage in stages:
        pipe = pipe >> stage
    return pipe >> AsymmetricCameraPolicy() >> PPO()


# ------------------------------------------------------------------ pure sampling

def test_sample_mount_height_fixed_when_lo_equals_hi():
    out = sample_mount_height(-0.025, -0.025, 6, "cpu")
    assert torch.allclose(out, torch.full((6,), -0.025))


def test_sample_mount_height_within_range():
    torch.manual_seed(0)
    out = sample_mount_height(-0.03, -0.02, 10_000, "cpu")
    assert float(out.min()) >= -0.03 - 1e-6
    assert float(out.max()) <= -0.02 + 1e-6
    assert len(set(round(v, 4) for v in out[:20].tolist())) > 1   # per-env draws


# ------------------------------------------------------------------ spec layer

def test_off_by_default_keeps_the_golden_id():
    assert _camera().build().id() == "115343e98fa5"
    spec = _camera().build()
    assert spec.obs_dr.camera_jitter.get("height_m") is None


def test_builder_leaves_rand_default_when_unset():
    cfg = Builder(_camera(DomainRandomizationCamera(camera_jitter=True)).build()).sim_cfg()
    assert cfg["rand"]["camera_mount_height_m"] == (0.0, 0.0)


def test_builder_emits_the_height_range_when_set():
    cfg = Builder(_camera(DomainRandomizationCamera(
        camera_mount_height_m=(-0.025, -0.025))).build()).sim_cfg()
    assert cfg["rand"]["camera_mount_height_m"] == (-0.025, -0.025)
    assert cfg["rand"]["randomize"] is True


def test_scalar_height_fixes_lo_equal_hi():
    spec = _camera(DomainRandomizationCamera(camera_mount_height_m=-0.025)).build()
    assert spec.obs_dr.camera_jitter["height_m"] == (-0.025, -0.025)


def test_set_height_changes_the_id():
    base = _camera().build(seed=0)
    on = _camera(DomainRandomizationCamera(camera_mount_height_m=-0.025)).build(seed=0)
    assert on.id() != base.id()


def test_malformed_height_range_refuses_to_build():
    with pytest.raises(SpecError, match="height_m"):
        _camera(DomainRandomizationCamera(camera_jitter={"height_m": 0.05})).build()
    with pytest.raises(SpecError, match="height_m"):
        _camera(DomainRandomizationCamera(camera_jitter={"height_m": (0.05, -0.05)})).build()


def test_height_knob_needs_a_camera_env():
    with pytest.raises(SpecError, match="camera"):
        (FeatureEnvironment() >> VectorPolicy()
         >> DomainRandomizationCamera(camera_mount_height_m=-0.025)).build()


def test_height_knob_refuses_under_nyx():
    with pytest.raises(SpecError, match="camera_mount_height"):
        (CameraEnvironment(render="nyx")
         >> DomainRandomizationCamera(camera_mount_height_m=-0.025)
         >> AsymmetricCameraPolicy()).build()


# ------------------------------------------------------------------- CPU sim

NO_SPAWN_NOISE = {"spawn": {"spawn_lateral_noise": 0.0, "spawn_yaw_noise": 0.0}}


def _sim(*stages, **env_kw):
    torch.manual_seed(0)
    env_kw = {"backend": "cpu", "resolution": RES, "num_envs": 3,
              "tracks": ("reinvent_base",), "random_start": False, "frame_stack": 1,
              **env_kw}
    return Builder(_camera(*stages, **env_kw).build()).sim(extra_cfg=NO_SPAWN_NOISE)


def test_height_offset_lands_on_the_attached_camera_z():
    off_sim = _sim()
    base_z = off_sim.renderer.cam_offset_T[2, 3]
    sim = _sim(DomainRandomizationCamera(camera_mount_height_m=-0.025))
    z = sim.renderer.cam._attached_offset_T[:, 2, 3]
    assert torch.allclose(z, torch.full((3,), float(base_z) - 0.025), atol=1e-6)


def test_height_range_draws_per_env_once_per_run():
    sim = _sim(DomainRandomizationCamera(camera_jitter={"height_m": (-0.03, -0.02)}),
               num_envs=6)
    z = sim.renderer.cam._attached_offset_T[:, 2, 3]
    base_z = float(sim.renderer.cam_offset_T[2, 3])
    offsets = z - base_z
    assert offsets.min() >= -0.03 - 1e-6 and offsets.max() <= -0.02 + 1e-6
    assert len({round(v, 5) for v in offsets.tolist()}) == 6
    sim.episode_length_buf[:] = sim.max_episode_length - 1
    sim.step(torch.zeros(sim.num_envs, 2))          # every env times out + respawns
    z2 = sim.renderer.cam._attached_offset_T[:, 2, 3]
    assert torch.equal(z, z2)                        # drawn once per run, not per reset
