"""The opt-in Madrona look (``vision.look`` / ``CameraEnvironment(look=...)``).

GPU-free: the look's frame transform, its settings, the spec/cfg plumbing, the
renderer-selection refusal, and the order of the post-render chain (look first,
then the world-colour DR) on a stub camera.
"""

import math

import numpy as np
import pytest
import torch

from deepracer_genesis.configs.cfgs import get_env_cfg
from deepracer_genesis.envs.look import (
    LIGHT_DIR,
    LOOKS,
    MADRONA_AMBIENT,
    apply_look,
    flat_gain_intensity,
    get_look,
    srgb_to_linear,
)
from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    FeatureEnvironment,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder

SKY_BLUE = (0.55, 0.72, 0.9)          # get_env_cfg()["vision"]["background_color"]


def _camera(**env_kw):
    return (CameraEnvironment(**env_kw) >> AsymmetricCameraPolicy() >> PPO()).build()


def _reference(rgb: np.ndarray, look: dict) -> np.ndarray:
    """The look written out in numpy: round(gain * x + offset), clamp, sky fill."""
    y = np.clip(np.round(rgb.astype(np.float64) * np.array(look["gain"])
                         + np.array(look["offset"])), 0, 255).astype(np.uint8)
    y[(rgb == 0).all(-1)] = look["sky_rgb"]
    return y


# ------------------------------------------------------------------ defaults
def test_look_is_off_by_default():
    assert get_env_cfg()["vision"]["look"] is None
    assert _camera().env.look is None
    assert Builder(_camera()).sim_cfg()["vision"]["look"] is None


def test_unset_look_keeps_the_golden_id_and_a_set_look_changes_it():
    """Same golden id as tests/test_camera_geometry_dr.py: look=None is hash-exempt."""
    assert _camera().id() == "115343e98fa5"
    on = _camera(look="calibrated")
    assert on.id() != "115343e98fa5"
    assert _camera(look="calibrated").id() == on.id()
    assert _camera(look="neutral").id() not in (on.id(), "115343e98fa5")


def test_look_reaches_the_cfg():
    assert Builder(_camera(look="calibrated")).sim_cfg()["vision"]["look"] == "calibrated"


# ------------------------------------------------------------------ refusals
@pytest.mark.parametrize("kw, match", [
    ({"look": "pretty"}, "unknown look"),
    ({"look": "calibrated", "render": "nyx"}, "Madrona"),
    ({"look": "calibrated", "backend": "cpu"}, "Madrona"),
])
def test_look_refuses_outside_madrona(kw, match):
    with pytest.raises(SpecError, match=match):
        _camera(**kw).validate()


def test_feature_env_has_no_look():
    spec = (FeatureEnvironment(num_envs=8) >> VectorPolicy()).build()
    assert spec.env.look is None


def test_make_renderer_refuses_a_look_off_madrona():
    from deepracer_genesis.envs.renderers import MadronaRenderer, make_renderer
    base = {"vision": True, "look": "calibrated", "background_color": SKY_BLUE}
    assert isinstance(make_renderer({**base, "vision_renderer": "batch"}), MadronaRenderer)
    for other in ("nyx", "rasterizer"):
        with pytest.raises(ValueError, match="Madrona"):
            make_renderer({**base, "vision_renderer": other})
    with pytest.raises(ValueError, match="unknown look"):
        make_renderer({**base, "look": "pretty"})


# ------------------------------------------------------------------ settings
def test_flat_gain_intensity_matches_the_madrona_shader():
    """Flat ground gain = I * cos(theta) + ambient; 1 at the looks' intensity."""
    cos_theta = -LIGHT_DIR[2] / math.sqrt(sum(c * c for c in LIGHT_DIR))
    for name in LOOKS:
        i = LOOKS[name]["light_intensity"]
        assert i * cos_theta + MADRONA_AMBIENT == pytest.approx(1.0)
    # the default light_intensity=6 lights flat ground ~5.4x: why it clips
    assert 6.0 * cos_theta + MADRONA_AMBIENT == pytest.approx(5.4166, abs=1e-4)
    assert flat_gain_intensity(1.0) == pytest.approx(1.0621, abs=1e-4)


def test_srgb_to_linear():
    assert srgb_to_linear((0.0, 1.0)) == pytest.approx((0.0, 1.0))
    assert srgb_to_linear((0.5,))[0] == pytest.approx(0.21404, abs=1e-5)
    assert srgb_to_linear((0.04,))[0] == pytest.approx(0.04 / 12.92)


def test_get_look_resolves_the_neutral_sky_from_background_color():
    assert get_look(None) is None
    assert get_look("neutral", SKY_BLUE)["sky_rgb"] == (140, 184, 230)
    assert get_look("calibrated", SKY_BLUE)["sky_rgb"] == LOOKS["calibrated"]["sky_rgb"]
    with pytest.raises(ValueError, match="background_color"):
        get_look("neutral")
    with pytest.raises(ValueError, match="unknown look"):
        get_look("pretty")
    # a copy: resolving never edits the table
    assert LOOKS["neutral"]["sky_rgb"] is None


# ------------------------------------------------------------------ the transform
def test_calibrated_look_golden_pixels():
    """Pinned values: the palette road / dash / border / grass and an empty pixel."""
    look = get_look("calibrated")
    px = torch.tensor([[[0, 0, 0], [41, 43, 51], [242, 166, 26],
                        [235, 235, 235], [92, 138, 92], [255, 255, 255]]], dtype=torch.uint8)
    out = apply_look(px, look)
    assert out.dtype == torch.uint8 and out.shape == px.shape
    assert out[0].tolist() == [[146, 74, 60], [69, 71, 91], [248, 181, 68],
                               [242, 242, 254], [114, 156, 127], [255, 255, 255]]


@pytest.mark.parametrize("name", sorted(LOOKS))
def test_apply_look_matches_the_numpy_reference(name):
    g = torch.Generator().manual_seed(0)
    rgb = torch.randint(0, 256, (3, 12, 16, 3), generator=g, dtype=torch.uint8)
    rgb[:, :3] = 0                                     # an empty band (the "sky")
    rgb[0, 5, 5] = torch.tensor([0, 7, 0], dtype=torch.uint8)   # dark, but drawn
    look = get_look(name, SKY_BLUE)
    out = apply_look(rgb, look)
    assert np.array_equal(out.numpy(), _reference(rgb.numpy(), look))
    assert out[0, 5, 5].tolist() != list(look["sky_rgb"])
    assert torch.equal(apply_look(rgb, look), out)     # deterministic


def test_neutral_look_only_fills_the_sky():
    look = get_look("neutral", SKY_BLUE)
    rgb = torch.randint(1, 256, (2, 6, 8, 3), dtype=torch.uint8)
    assert torch.equal(apply_look(rgb, look), rgb)


# ------------------------------------------------------------------ chain order
class _StubCam:
    def __init__(self, frame):
        self.frame = frame

    def move_to_attach(self):
        pass

    def render(self, rgb=True, force_render=False):
        return (self.frame,)


def _stub_renderer(frame, look):
    from deepracer_genesis.envs.renderers import MadronaRenderer
    r = MadronaRenderer()
    r.cam = _StubCam(frame)
    r.rg_swap = False
    r._look = look
    n = frame.shape[0]
    r.world_color_s = 0.6
    g = torch.Generator().manual_seed(1)
    r.color_mat = torch.eye(3).repeat(n, 1, 1) + 0.2 * torch.rand(n, 3, 3, generator=g)
    r.color_bias = 0.05 * torch.rand(n, 1, 3, generator=g)
    r._zoom = None
    r._pixel_noise = 0.0
    r._camera_res = r.policy_res = (frame.shape[2], frame.shape[1])
    return r


@pytest.mark.parametrize("name", [None, "calibrated"])
def test_look_runs_before_the_world_colour_dr(name):
    frame = torch.randint(0, 256, (2, 6, 8, 3), dtype=torch.uint8)
    frame[:, 0] = 0
    look = get_look(name)
    r = _stub_renderer(frame, look)
    img, obs = r.render(env=None)
    seen = apply_look(frame, look) if look is not None else frame
    x = seen.float() / 255.0
    want = (x.view(2, -1, 3) @ r.color_mat.transpose(1, 2) + r.color_bias).clamp(0, 1)
    want = want.view(2, 6, 8, 3).permute(0, 3, 1, 2)
    assert torch.allclose(img, want, atol=1e-6) and obs is img
