"""Camera geometry DR: the camera tilt field and the per-env FOV knob.

Spec-level checks are GPU-free; the renderer checks build small CPU (rasterizer)
sims and compare the FOV DR's crop-zoom against a native narrower-FOV render.
"""

import math

import pytest
import torch

from deepracer_genesis.configs.cfgs import CAMERA_LINK_TILT_DEG, get_env_cfg
from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationActions,
    DomainRandomizationCamera,
    RewardShaping,
    SpecError,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.spec import (
    AlgorithmSpec,
    EnvSpec,
    ExperimentSpec,
    ObsDRSpec,
    PolicySpec,
    _active_knobs,
)
from deepracer_genesis.randomization.catalog import BY_NAME
from deepracer_genesis.randomization.visual import (
    apply_fov_zoom,
    fov_zoom,
    sample_fov_deg,
)

RES = (64, 48)
FOV_DR = {"pitch_deg": 5.0, "pos_m": 0.005, "fov_deg": (50.0, 90.0)}


def _camera(*stages, **env_kw):
    pipe = CameraEnvironment(**env_kw)
    for stage in stages:
        pipe = pipe >> stage
    return pipe >> AsymmetricCameraPolicy() >> PPO()


# ------------------------------------------------------------------ spec layer
def test_unset_camera_geometry_keeps_the_golden_ids():
    """Ids captured before camera_tilt_deg / fov_deg existed stay valid."""
    assert _camera().build().id() == "115343e98fa5"
    jitter = DomainRandomizationCamera(brightness=(0.7, 1.3), camera_jitter=True)
    assert _camera(jitter, fov=90.0).build().id() == "0f0c43508874"
    car = (CameraEnvironment(control_dt_s=0.07, frame_stack=2, frame_interval_s=0.07)
           >> DomainRandomizationCamera(camera_jitter={"pitch_deg": 5.0, "pos_m": 0.005})
           >> AsymmetricCameraPolicy()
           >> DomainRandomizationActions(latency_ms=(30, 90))
           >> RewardShaping(scales={"steering": 0.3})
           >> PPO(horizon_s=3.99))
    assert car.build().id() == "1fe4c9196899"


def test_unset_camera_geometry_leaves_the_cfg_defaults():
    cfg = Builder(_camera(DomainRandomizationCamera(camera_jitter=True)).build()).sim_cfg()
    assert cfg["vision"]["camera_pitch_deg"] == get_env_cfg()["vision"]["camera_pitch_deg"]
    assert cfg["vision"]["camera_fov_range"] is None


def test_camera_tilt_deg_becomes_the_link_relative_cfg_pitch():
    """20 deg down = 5 deg below the 15 deg-down link: cfg pitch (view UP) -5."""
    off = _camera().build()
    on = _camera(camera_tilt_deg=20.0).build()
    assert on.env.camera_tilt_deg == 20.0 and on.id() != off.id()
    assert Builder(on).sim_cfg()["vision"]["camera_pitch_deg"] == -5.0
    assert _camera(camera_tilt_deg=20.0).build().id() == on.id()


def test_camera_link_tilt_matches_the_urdf():
    import pathlib
    import re

    import deepracer_genesis

    urdf = (pathlib.Path(deepracer_genesis.__file__).parent / "assets" / "urdf"
            / "deepracer" / "deepracer_processed.urdf").read_text()
    joint = re.search(r'<joint name="zed_camera_joint".*?rpy="0 ([0-9.]+) 0"',
                      urdf, re.DOTALL)
    assert math.degrees(float(joint.group(1))) == pytest.approx(CAMERA_LINK_TILT_DEG,
                                                                abs=0.01)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "5", True, 95.0])
def test_camera_tilt_deg_must_be_a_finite_angle(bad):
    with pytest.raises(SpecError, match="camera_tilt_deg"):
        _camera(camera_tilt_deg=bad).build()


def test_camera_tilt_deg_needs_a_camera_env():
    spec = ExperimentSpec(env=EnvSpec(modality="feature", camera_tilt_deg=5.0),
                          policy=PolicySpec(actor_keys=("state",),
                                            critic_keys=("state",)),
                          algorithm=AlgorithmSpec())
    with pytest.raises(SpecError, match="camera env"):
        spec.validate()


def test_fov_range_lands_in_the_cfg_and_resolves_to_its_catalog_knob():
    spec = _camera(DomainRandomizationCamera(camera_jitter=FOV_DR),
                   camera_tilt_deg=20.0).build()
    cfg = Builder(spec).sim_cfg()
    assert cfg["vision"]["camera_fov_range"] == (50.0, 90.0)
    assert cfg["rand"]["camera_pitch_jitter_deg"] == 5.0
    knobs = {knob.name for knob, _ in _active_knobs(spec)}
    assert {"camera_fov_range", "camera_pitch_jitter", "camera_pos_jitter"} <= knobs
    off = _camera(DomainRandomizationCamera(
        camera_jitter={"pitch_deg": 5.0, "pos_m": 0.005}), camera_tilt_deg=20.0).build()
    assert spec.id() != off.id()


def test_fov_range_catalog_entry():
    knob = BY_NAME["camera_fov_range"]
    assert knob.cfg_key == "vision.camera_fov_range"
    assert (knob.space.lo, knob.space.hi) == (50.0, 90.0)
    assert knob.modalities == frozenset({"camera"})
    assert knob.renderers == frozenset({"madrona", "nyx", "rasterizer"})
    assert knob.group == "observation"


@pytest.mark.parametrize("bad, match", [
    ((50.0, 100.0), "<= fov"),          # cannot widen past the rendered FOV
    ((0.0, 60.0), "0 < lo"),
    ((70.0, 60.0), "lo <= hi"),
    ((60.0,), "range"),
    ("wide", "range"),
])
def test_fov_range_is_validated_against_the_render_fov(bad, match):
    with pytest.raises(SpecError, match=match):
        _camera(DomainRandomizationCamera(camera_jitter={"fov_deg": bad})).build()


def test_fov_range_survives_a_record_round_trip():
    from deepracer_genesis.deploy.onnx import _spec_from_record

    spec = _camera(DomainRandomizationCamera(camera_jitter=FOV_DR),
                   camera_tilt_deg=20.0).build(seed=2)
    back = _spec_from_record({"spec": spec.to_dict(), "seed": 2, "group": None,
                              "variant": None})
    assert back.id() == spec.id()
    assert back.env.camera_tilt_deg == 20.0


def test_obs_dr_spec_default_has_no_fov_range():
    assert "fov_deg" not in ObsDRSpec().camera_jitter


# ------------------------------------------------------------------ pure math
def test_fov_zoom_is_the_pinhole_half_extent_ratio():
    z = fov_zoom(torch.tensor([90.0, 60.0, 50.0]), 90.0)
    expected = [1.0, math.tan(math.radians(30)), math.tan(math.radians(25))]
    assert torch.allclose(z, torch.tensor(expected), atol=1e-6)


def test_apply_fov_zoom_is_identity_at_one_and_scales_a_centred_ramp():
    h, w = 24, 32
    xs = (torch.arange(w) + 0.5) / w * 2 - 1          # pixel centres in [-1, 1]
    ramp = xs.expand(h, w)[None, None].repeat(2, 1, 1, 1)
    out = apply_fov_zoom(ramp, torch.tensor([1.0, 0.5]))
    assert torch.allclose(out[0], ramp[0], atol=1e-5)
    # the centre half of a linear ramp, stretched back to full width
    assert torch.allclose(out[1], 0.5 * ramp[1], atol=1e-5)


def test_sample_fov_deg_is_seeded_and_inside_the_range():
    a = sample_fov_deg(1000, 50.0, 90.0, generator=torch.Generator().manual_seed(3))
    b = sample_fov_deg(1000, 50.0, 90.0, generator=torch.Generator().manual_seed(3))
    assert torch.equal(a, b)
    assert a.min() >= 50.0 and a.max() <= 90.0 and a.max() - a.min() > 35.0


def test_sample_fov_deg_draws_on_the_generator_device_under_a_non_cpu_default():
    """Regression for the GPU-startup crash: ``renderers.randomize_fov`` keeps
    a CPU generator (so the draw never touches the global RNG), but Genesis
    makes CUDA the default torch device on a GPU run, and ``torch.rand`` with
    no explicit ``device=`` resolves against *that* default, not the
    generator. Before the fix this either raises ``RuntimeError: Expected a
    'cuda' device type for generator but found 'cpu'`` (real CUDA default) or
    silently returns a tensor on the wrong device (``meta`` default, which
    skips the generator/device check torch raises for CUDA); after the fix
    the draw always lands on the generator's own (cpu) device.

    ``torch.device("meta")`` keeps this CPU-only and deterministic; a second
    assertion below additionally reproduces the exact crash on real CUDA when
    one is available, since this does not raise under ``meta`` on this torch
    version (2.12).
    """
    gen = torch.Generator().manual_seed(3)
    with torch.device("meta"):
        out = sample_fov_deg(8, 50.0, 90.0, generator=gen)
    assert out.device.type == "cpu"            # fails (meta) before the fix
    assert out.min() >= 50.0 and out.max() <= 90.0

    if torch.cuda.is_available():
        gen = torch.Generator().manual_seed(3)
        with torch.device("cuda"):
            out = sample_fov_deg(8, 50.0, 90.0, generator=gen)
        assert out.device.type == "cpu"        # raises RuntimeError before the fix


# ------------------------------------------------------------------ CPU sims
NO_SPAWN_NOISE = {"spawn": {"spawn_lateral_noise": 0.0, "spawn_yaw_noise": 0.0}}


def _sim(*stages, **env_kw):
    torch.manual_seed(0)
    env_kw = {"backend": "cpu", "resolution": RES, "num_envs": 2,
              "tracks": ("reinvent_base",), "random_start": False, "frame_stack": 1,
              **env_kw}
    return Builder(_camera(*stages, **env_kw).build()).sim(extra_cfg=NO_SPAWN_NOISE)


def _unzoomed(sim):
    """Re-render the current instant with the FOV crop-zoom switched off."""
    zoom, sim.renderer._zoom = sim.renderer._zoom, None
    try:
        return sim.renderer.render(sim)[1]
    finally:
        sim.renderer._zoom = zoom


def test_fov_dr_crop_zoom_matches_a_native_narrower_render():
    """A 90 deg render zoomed to 60 deg is the 60 deg render, up to resampling."""
    zoomed = _sim(DomainRandomizationCamera(camera_jitter={"fov_deg": (60.0, 60.0)}),
                  fov=90.0)
    assert torch.allclose(zoomed.renderer.fov_deg, torch.tensor([60.0, 60.0]))
    wide = _unzoomed(zoomed)
    obs = zoomed.obs_image_buf
    # the renderer applies exactly the pinhole crop to every env's frame
    z = fov_zoom(torch.tensor([60.0, 60.0]), 90.0)
    assert torch.allclose(obs, apply_fov_zoom(wide, z), atol=1e-6)
    native = _sim(fov=60.0).obs_image_buf
    err_zoomed = (obs - native).abs().mean().item()
    err_wide = (wide - native).abs().mean().item()
    assert err_zoomed < 0.4 * err_wide, (err_zoomed, err_wide)


def test_fov_and_pitch_dr_draw_per_env_once_per_run():
    sim = _sim(DomainRandomizationCamera(camera_jitter=FOV_DR), fov=90.0,
               camera_tilt_deg=20.0, num_envs=6)
    fov = sim.renderer.fov_deg.clone()
    assert fov.min() >= 50.0 and fov.max() <= 90.0 and len(set(fov.tolist())) == 6
    assert torch.allclose(sim.renderer._zoom, fov_zoom(fov, 90.0))
    # per-env tilt: 20 +/- 5 deg down. camera_offset_T(p) has R[0, 1] = -sin(p)
    # and R[2, 1] = cos(p), with p the link-relative view-UP pitch.
    offsets = sim.renderer.cam._attached_offset_T
    pitch = torch.rad2deg(torch.atan2(-offsets[:, 0, 1], offsets[:, 2, 1]))
    tilt = CAMERA_LINK_TILT_DEG - pitch
    assert tilt.min() >= 15.0 - 1e-4 and tilt.max() <= 25.0 + 1e-4
    assert len({round(t, 4) for t in tilt.tolist()}) == 6
    # every env's frame is its own crop of the wide render
    assert torch.allclose(sim.obs_image_buf,
                          apply_fov_zoom(_unzoomed(sim), sim.renderer._zoom), atol=1e-6)
    sim.episode_length_buf[:] = sim.max_episode_length - 1
    sim.step(torch.zeros(sim.num_envs, 2))          # every env times out + respawns
    assert torch.equal(sim.renderer.fov_deg, fov)   # drawn once per run


def test_fov_dr_draws_follow_the_seed_not_the_global_rng():
    def fovs(seed):
        torch.manual_seed(seed + 100)              # global stream deliberately varied
        spec = _camera(DomainRandomizationCamera(camera_jitter={"fov_deg": (50.0, 90.0)}),
                       backend="cpu", resolution=RES, num_envs=3,
                       tracks=("reinvent_base",)).build(seed=seed)
        return Builder(spec).sim().renderer.fov_deg.clone()

    assert torch.equal(fovs(0), fovs(0))
    assert not torch.equal(fovs(0), fovs(1))


def test_more_camera_tilt_shows_less_sky():
    """The tilt reaches the rendered view, downward: tilting down shrinks the sky."""
    sky = get_env_cfg()["vision"]["background_color"]

    def sky_fraction(tilt):
        img = _sim(camera_tilt_deg=tilt).obs_image_buf
        dist = (img - torch.tensor(sky).view(1, 3, 1, 1)).abs().sum(dim=1)
        return (dist < 0.08).float().mean().item()

    level, car, steep = sky_fraction(0.0), sky_fraction(15.0), sky_fraction(25.0)
    assert level > car + 0.02 and car > steep + 0.02, (level, car, steep)
