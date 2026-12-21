"""Real-car fisheye lens remap, knob wiring, CRN replay, and live CPU sim (ADR 0013).

Covers pure-torch geometry (ray placement vs lens.py formula, centre invariance,
left/right symmetry, barrel bowing of straight floor lines, antialiasing when
shrinking, grid reuse, narrow-render refusal), spec/builder/catalog/strip_dr/CRN
contracts, and live CPU rasterizer runs proving off = bit-identical and on =
real-car lens with optional 1.5x render supersampling.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_crn import _distinct_fake_env, _FakeEnv

from deepracer_genesis import measurements
from deepracer_genesis.crn import ScenarioBank, build_scenario_bank
from deepracer_genesis.deploy.onnx import spec_from_record
from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationCamera,
    SpecError,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.spec import active_knobs, strip_dr
from deepracer_genesis.randomization import car_lens as car_lens_mod
from deepracer_genesis.randomization.car_lens import (
    DEFAULT_F_RANGE,
    DEFAULT_K1_RANGE,
    NOMINAL_F_PX,
    NOMINAL_K1,
    apply_car_lens,
    build_lens_grid,
    clear_lens_grid_cache,
    lens_grid_cache_stats,
    min_render_fov_deg,
)
from deepracer_genesis.randomization.catalog import BY_NAME


def _lens_py_distort(dirs: np.ndarray, f: float, k1: float) -> np.ndarray:
    """Exact forward model from reports/2026-12-21_camera_refit/lens.py at 640x480."""
    r = np.hypot(dirs[:, 0], dirs[:, 1])
    t = np.arctan2(r, dirs[:, 2])
    g = f * t * (1.0 + k1 * t**2) / np.maximum(r, 1e-12)
    return np.stack([320.0 + g * dirs[:, 0], 240.0 + g * dirs[:, 1]], axis=1)


def _pinhole_project(
    dirs: np.ndarray,
    hw: tuple[int, int],
    vfov_deg: float,
) -> np.ndarray:
    """Project camera-frame directions (x right, y down, z ahead) to pinhole pixels."""
    h, w = hw
    f_in = 0.5 * h / math.tan(math.radians(vfov_deg) / 2.0)
    u = 0.5 * w + f_in * (dirs[:, 0] / dirs[:, 2])
    v = 0.5 * h + f_in * (dirs[:, 1] / dirs[:, 2])
    return np.stack([u, v], axis=1)


def _paint_spot(hw: tuple[int, int], u: float, v: float, sigma: float = 0.9) -> torch.Tensor:
    """Render a smooth Gaussian dot centred at continuous pixel (u, v)."""
    h, w = hw
    ys = torch.arange(h, dtype=torch.float32) + 0.5
    xs = torch.arange(w, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    spot = torch.exp(-((gx - u) ** 2 + (gy - v) ** 2) / (2.0 * sigma**2))
    return spot[None, None]


def _centroid(img2d: torch.Tensor, radius: int = 4) -> tuple[float, float]:
    """Compute sub-pixel continuous centroid (u, v) around the brightest pixel."""
    h, w = img2d.shape
    flat_idx = int(img2d.argmax().item())
    cy, cx = divmod(flat_idx, w)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    patch = img2d[y0:y1, x0:x1]
    ys = torch.arange(y0, y1, dtype=torch.float32)[:, None] + 0.5
    xs = torch.arange(x0, x1, dtype=torch.float32)[None, :] + 0.5
    mass = float(patch.sum().item())
    return float((patch * xs).sum().item() / mass), float((patch * ys).sum().item() / mass)


# --------------------------------------------------------------- pure torch math


@pytest.mark.parametrize(
    "f_px,k1,render_fov,in_hw",
    [
        (510.0, -0.12, 72.0, (120, 160)),
        (510.0, -0.12, 72.0, (180, 240)),
        (485.0, -0.15, 82.0, (180, 240)),
        (535.0, -0.09, 70.0, (120, 160)),
    ],
)
def test_known_rays_land_where_lens_py_puts_them(f_px, k1, render_fov, in_hw):
    """Rays of known 3D direction land within 0.5 px of lens.py at 160x120."""
    out_hw = (120, 160)
    scale = out_hw[0] / 480.0
    # Directions spanning centre, cardinal axes, diagonals and outer field
    ray_angles = [
        (0.0, 0.0),
        (15.0, 0.0),
        (-25.0, 0.0),
        (0.0, 12.0),
        (0.0, -20.0),
        (20.0, 15.0),
        (-28.0, 18.0),
        (30.0, -18.0),
    ]
    dirs = np.array(
        [[math.tan(math.radians(ax)), math.tan(math.radians(ay)), 1.0]
         for ax, ay in ray_angles],
        dtype=np.float64,
    )
    expected = _lens_py_distort(dirs, f_px, k1) * scale
    pin_uv = _pinhole_project(dirs, in_hw, render_fov)

    max_err = 0.0
    for (pu, pv), (eu, ev) in zip(pin_uv, expected):
        img = _paint_spot(in_hw, float(pu), float(pv), sigma=1.1 * in_hw[0] / 120.0)
        out = apply_car_lens(img, render_fov, f_px, k1, out_hw=out_hw)
        got_u, got_v = _centroid(out[0, 0])
        err = math.hypot(got_u - float(eu), got_v - float(ev))
        max_err = max(max_err, err)
        assert err < 0.5, (f_px, k1, (eu, ev), (got_u, got_v), err)
    assert max_err < 0.5


def test_centre_pixel_is_unchanged():
    """The optical-axis centre pixel maps identically to itself."""
    torch.manual_seed(0)
    odd = torch.rand(2, 3, 121, 161)
    out_odd = apply_car_lens(odd, 72.0, NOMINAL_F_PX, NOMINAL_K1)
    assert torch.allclose(out_odd[:, :, 60, 80], odd[:, :, 60, 80], atol=1e-6)

    # Even image with a uniform 2x2 centre block around the principal point
    even = torch.zeros(1, 3, 120, 160)
    even[:, :, 58:62, 78:82] = torch.tensor([0.2, 0.5, 0.9]).view(1, 3, 1, 1)
    out_even = apply_car_lens(even, 72.0, NOMINAL_F_PX, NOMINAL_K1)
    assert torch.allclose(out_even[:, :, 59:61, 79:81], even[:, :, 59:61, 79:81], atol=1e-6)


@pytest.mark.parametrize("in_hw", [(120, 160), (180, 240)])
def test_left_right_symmetry(in_hw):
    """Flipping the pinhole input left-to-right flips the lens output identically."""
    torch.manual_seed(1)
    img = torch.rand(2, 3, *in_hw)
    f = torch.tensor([495.0, 525.0])
    k1 = torch.tensor([-0.14, -0.10])
    y = apply_car_lens(img, 82.0, f, k1, out_hw=(120, 160))
    y_flip = apply_car_lens(img.flip(-1), 82.0, f, k1, out_hw=(120, 160))
    assert torch.allclose(y_flip, y.flip(-1), atol=1e-5)

    sym = 0.5 * (img + img.flip(-1))
    y_sym = apply_car_lens(sym, 82.0, f, k1, out_hw=(120, 160))
    assert torch.allclose(y_sym, y_sym.flip(-1), atol=1e-5)


def test_straight_floor_lines_bend_outward_barrel():
    """Straight pinhole lines bow outward from the centre under barrel distortion."""
    h, w = 180, 240
    # 1) Horizontal line below the centre: ends pull UP toward the centre row
    img_h = torch.zeros(1, 1, h, w)
    img_h[0, 0, 145:148, :] = 1.0
    out_h = apply_car_lens(img_h, 72.0, NOMINAL_F_PX, NOMINAL_K1, out_hw=(120, 160))[0, 0]
    row_mid = int(out_h[:, 80].argmax().item())
    row_left = int(out_h[:, 10].argmax().item())
    row_right = int(out_h[:, 149].argmax().item())
    assert row_left < row_mid and row_right < row_mid, (row_left, row_mid, row_right)
    assert row_left == row_right

    # 2) Vertical line right of centre: top/bottom pull LEFT toward the centre col
    img_v = torch.zeros(1, 1, h, w)
    img_v[0, 0, :, 180:183] = 1.0
    out_v = apply_car_lens(img_v, 72.0, NOMINAL_F_PX, NOMINAL_K1, out_hw=(120, 160))[0, 0]
    col_mid = int(out_v[60, :].argmax().item())
    col_top = int(out_v[10, :].argmax().item())
    col_bot = int(out_v[109, :].argmax().item())
    assert col_top < col_mid and col_bot < col_mid, (col_top, col_mid, col_bot)
    assert col_top == col_bot


def test_refuses_when_render_fov_is_too_narrow():
    """Any pixel sampling outside the pinhole frame raises instead of smearing."""
    img = torch.rand(2, 3, 120, 160)
    # 52 deg is far narrower than nominal 510/-0.12 (~69.8 deg needed)
    with pytest.raises(ValueError, match="too narrow"):
        apply_car_lens(img, 52.0, NOMINAL_F_PX, NOMINAL_K1)
    # 70 deg fits 510/-0.12 but is too narrow for f=485
    apply_car_lens(img, 70.0, NOMINAL_F_PX, NOMINAL_K1)
    with pytest.raises(ValueError, match="too narrow"):
        apply_car_lens(img, 70.0, 485.0, NOMINAL_K1)
    # One too-narrow item in a batch must still fail
    with pytest.raises(ValueError, match="too narrow"):
        apply_car_lens(img, 75.0, torch.tensor([530.0, 485.0]), torch.tensor([-0.10, -0.15]))
    # Fold-back polynomial also refused
    with pytest.raises(ValueError, match="folds back"):
        apply_car_lens(img, 120.0, 350.0, -0.45)


def test_min_render_fov_deg_matches_expected_bounds():
    """Computed FOV bounds match the exact optical equation, never hard-coded."""
    nom = min_render_fov_deg(510.0, -0.12)
    assert 69.5 < nom < 70.0
    assert min_render_fov_deg(485.0, -0.105) < 75.0
    assert 75.5 < min_render_fov_deg(485.0, -0.12) < 76.5
    assert 80.0 < min_render_fov_deg(485.0, -0.15) < 81.0


def test_per_image_parameters_and_grid_cache_reuse():
    """Per-image f/k1 match individual calls and reuse the precomputed grid."""
    clear_lens_grid_cache()
    torch.manual_seed(2)
    img = torch.rand(3, 3, 120, 160)
    f = torch.tensor([490.0, 510.0, 530.0])
    k1 = torch.tensor([-0.14, -0.12, -0.10])

    out1 = apply_car_lens(img, 82.0, f, k1)
    s1 = lens_grid_cache_stats()
    assert s1["misses"] == 1 and s1["hits"] == 0

    # Same f/k1 tensors -> cache hit
    out2 = apply_car_lens(img, 82.0, f, k1)
    s2 = lens_grid_cache_stats()
    assert s2["misses"] == 1 and s2["hits"] == 1
    assert torch.equal(out1, out2)

    # New tensors with equal values -> still cache hit
    out3 = apply_car_lens(img, 82.0, f.clone(), k1.clone())
    s3 = lens_grid_cache_stats()
    assert s3["misses"] == 1 and s3["hits"] == 2
    assert torch.equal(out1, out3)

    # Mutating f in place -> rebuilds grid (cache miss)
    f[0] = 500.0
    out4 = apply_car_lens(img, 82.0, f, k1)
    s4 = lens_grid_cache_stats()
    assert s4["misses"] == 2
    assert not torch.equal(out4[0], out1[0])
    assert torch.equal(out4[1], out1[1])

    # Matches per-image single calls
    single = apply_car_lens(img[2:3], 82.0, float(f[2]), float(k1[2]))
    assert torch.allclose(out4[2:3], single, atol=1e-6)


def test_antialiasing_reduces_aliasing_when_shrinking():
    """Shrinking a high-frequency checkerboard is antialiased vs naive point sampling."""
    # 1-pixel checkerboard at 480x640 shrunk to 120x160
    ys = torch.arange(480)[:, None]
    xs = torch.arange(640)[None, :]
    checker = (((ys // 2) + (xs // 2)) % 2).float()[None, None]

    out_aa = apply_car_lens(checker, 72.0, NOMINAL_F_PX, NOMINAL_K1, out_hw=(120, 160))
    # Naive un-antialiased direct grid_sample at 120x160
    g_naive = build_lens_grid((120, 160), (120, 160), 72.0, NOMINAL_F_PX, NOMINAL_K1)
    out_naive = torch.nn.functional.grid_sample(
        checker, g_naive, mode="bilinear", padding_mode="border", align_corners=False
    )
    # Near the centre, true spatial average of the checkerboard is 0.5
    aa_dev = (out_aa[0, 0, 30:90, 40:120] - 0.5).abs().mean().item()
    naive_dev = (out_naive[0, 0, 30:90, 40:120] - 0.5).abs().mean().item()
    assert aa_dev < 0.25 * naive_dev, (aa_dev, naive_dev)


# ----------------------------------------------------------- spec / builder / CRN


def _camera(*stages, **env_kw):
    pipe = CameraEnvironment(**env_kw)
    for st in stages:
        pipe = pipe >> st
    return pipe >> AsymmetricCameraPolicy() >> PPO()


def test_off_by_default_keeps_golden_ids_and_cfg():
    """Unset car_lens preserves pre-existing hashes and cfg defaults."""
    assert _camera().build().id() == "115343e98fa5"
    jitter = DomainRandomizationCamera(brightness=(0.7, 1.3), camera_jitter=True)
    assert _camera(jitter, fov=90.0).build().id() == "0f0c43508874"
    cfg = Builder(_camera().build()).sim_cfg()
    assert cfg["vision"]["car_lens"] is None
    assert cfg["vision"]["car_lens_f_range"] is None
    assert cfg["vision"]["car_lens_k1_range"] is None
    assert cfg["vision"]["policy_res"] is None


def test_car_lens_spec_builder_render_scale_and_round_trip():
    """car_lens changes id, wires 1.5x render_scale into camera_res/policy_res, round-trips."""
    off = _camera(fov=85.0).build(seed=2)
    on_fixed = _camera(
        DomainRandomizationCamera(car_lens={"f": 510.0, "k1": -0.12, "render_scale": 1.5}),
        fov=70.0, resolution=(160, 120),
    ).build(seed=2)
    on_dr = _camera(
        DomainRandomizationCamera(
            car_lens={"f": 510.0, "k1": -0.12, "render_scale": 1.5},
            car_lens_f_range=DEFAULT_F_RANGE,
            car_lens_k1_range=DEFAULT_K1_RANGE,
        ),
        fov=85.0, resolution=(160, 120),
    ).build(seed=2)
    assert on_dr.id() != off.id() and on_dr.id() != on_fixed.id()

    cfg = Builder(on_dr).sim_cfg()["vision"]
    assert cfg["camera_res"] == (240, 180)
    assert cfg["policy_res"] == (160, 120)
    assert cfg["car_lens"] == {"f": 510.0, "k1": -0.12}
    assert cfg["car_lens_f_range"] == DEFAULT_F_RANGE
    assert cfg["car_lens_k1_range"] == DEFAULT_K1_RANGE

    knobs = {k.name for k, _ in active_knobs(on_dr)}
    assert {"car_lens_f_range", "car_lens_k1_range"} <= knobs
    assert active_knobs(on_fixed) == []

    rec = {"spec": on_dr.to_dict(), "seed": 2, "group": None, "variant": None}
    back = spec_from_record(rec)
    assert back.id() == on_dr.id()
    assert back.obs_dr.car_lens == on_dr.obs_dr.car_lens
    assert back.obs_dr.car_lens_f_range == DEFAULT_F_RANGE
    assert back.obs_dr.car_lens_k1_range == DEFAULT_K1_RANGE


def test_strip_dr_keeps_nominal_lens_and_removes_randomisation():
    """strip_dr keeps the nominal car_lens and drops only the DR ranges around it."""
    spec = _camera(
        DomainRandomizationCamera(
            brightness=(0.7, 1.3),
            car_lens={"f": 510.0, "k1": -0.12, "render_scale": 1.5},
            car_lens_f_range=DEFAULT_F_RANGE,
            car_lens_k1_range=DEFAULT_K1_RANGE,
        ),
        fov=85.0,
    ).build()

    nominal = strip_dr(spec, keep=())
    assert nominal.obs_dr.car_lens == {"f": 510.0, "k1": -0.12, "render_scale": 1.5}
    assert nominal.obs_dr.car_lens_f_range is None
    assert nominal.obs_dr.car_lens_k1_range is None
    assert nominal.obs_dr.image_aug == {}
    assert active_knobs(nominal) == []

    kept_all = strip_dr(spec, keep=("*",))
    assert kept_all.obs_dr.car_lens == spec.obs_dr.car_lens
    assert kept_all.obs_dr.car_lens_f_range == DEFAULT_F_RANGE
    assert kept_all.obs_dr.car_lens_k1_range == DEFAULT_K1_RANGE

    kept_f = strip_dr(spec, keep=("car_lens_f_range",))
    assert kept_f.obs_dr.car_lens == spec.obs_dr.car_lens
    assert kept_f.obs_dr.car_lens_f_range == DEFAULT_F_RANGE
    assert kept_f.obs_dr.car_lens_k1_range is None


@pytest.mark.parametrize(
    "fov,dr_kw,match",
    [
        # Replaces crop zoom (camera_fov_range and image_aug.crop) and old distortion
        (85.0, {"car_lens": True, "camera_jitter": {"fov_deg": (40.0, 60.0)}}, "fov_deg"),
        (85.0, {"car_lens": True, "crop": 0.1}, "crop"),
        (85.0, {"car_lens": True, "distortion": 0.15}, "distortion"),
        # Ranges need car_lens
        (85.0, {"car_lens_f_range": (485.0, 535.0)}, "need car_lens"),
        (85.0, {"car_lens_k1_range": (-0.15, -0.09)}, "need car_lens"),
        # Always barrel (k1 <= 0)
        (85.0, {"car_lens": {"f": 510.0, "k1": 0.05}}, "barrel"),
        (85.0, {"car_lens": True, "car_lens_k1_range": (-0.12, 0.02)}, "barrel"),
        # Render FOV too narrow (computed, not hard-coded)
        (52.0, {"car_lens": True}, "render fov >="),
        (69.0, {"car_lens": True}, "render fov >="),
        (70.0, {"car_lens": True, "car_lens_f_range": (485.0, 535.0)}, "render fov >="),
        (
            75.0,
            {
                "car_lens": True,
                "car_lens_f_range": (485.0, 535.0),
                "car_lens_k1_range": (-0.15, -0.09),
            },
            "render fov >=",
        ),
        # Invalid render_scale / inverted ranges
        (85.0, {"car_lens": {"f": 510.0, "k1": -0.12, "render_scale": 0.5}}, "render_scale"),
        (85.0, {"car_lens": True, "car_lens_f_range": (535.0, 485.0)}, "0 < lo <= hi"),
    ],
)
def test_invalid_car_lens_configs_refuse_to_build(fov, dr_kw, match):
    with pytest.raises(SpecError, match=match):
        _camera(DomainRandomizationCamera(**dr_kw), fov=fov).build()


def test_catalog_registers_car_lens_knobs():
    f_knob = BY_NAME["car_lens_f_range"]
    k1_knob = BY_NAME["car_lens_k1_range"]
    assert f_knob.wide == DEFAULT_F_RANGE and f_knob.requires == ("car_lens",)
    assert k1_knob.wide == DEFAULT_K1_RANGE and k1_knob.requires == ("car_lens",)
    assert f_knob.modalities == frozenset({"camera"})
    assert k1_knob.renderers == frozenset({"madrona", "nyx", "rasterizer"})


def test_crn_off_keeps_bank_and_on_adds_lens_draw_block(tmp_path):
    base = build_scenario_bank(7, 8, _FakeEnv())
    assert base.digest() == "43e226f90fd57b1d7437ddcd54041682cf51c1191198a8d4b5acac32cbe2a7b0"
    assert "car_lens_dr" not in base.env_sig

    vis_on = {
        "car_lens": {"f": 510.0, "k1": -0.12},
        "car_lens_f_range": DEFAULT_F_RANGE,
        "car_lens_k1_range": DEFAULT_K1_RANGE,
    }
    env_single = _distinct_fake_env(["Singapore"], [0, 0])
    env_single.cfg["vision"] = dict(vis_on)
    env_pair = _distinct_fake_env(["Monaco", "Singapore"], [0, 1, 0, 1])
    env_pair.cfg["vision"] = dict(vis_on)
    plain = _distinct_fake_env(["Singapore"], [0, 0])
    plain.cfg["vision"] = {"car_lens": {"f": 510.0, "k1": -0.12}}

    b1 = build_scenario_bank(19, 4, env_single)
    b2 = ScenarioBank.load(
        build_scenario_bank(19, 4, env_pair).save(str(tmp_path / "b.json"))
    )
    b0 = build_scenario_bank(19, 4, plain)
    assert "car_lens_dr" not in b0.env_sig
    for slot in range(2):
        for k in range(4):
            s1 = b1.scenario("Singapore", slot, k, track_geom=env_single.track)
            s2 = b2.scenario("Singapore", slot, k, track_geom=env_pair.track)
            s0 = b0.scenario("Singapore", slot, k, track_geom=plain.track)
            assert s1.dr == s2.dr
            assert DEFAULT_F_RANGE[0] <= s1.dr["car_lens_f"] <= DEFAULT_F_RANGE[1]
            assert DEFAULT_K1_RANGE[0] <= s1.dr["car_lens_k1"] <= DEFAULT_K1_RANGE[1]
            assert "car_lens_f" not in s0.dr and "car_lens_k1" not in s0.dr
            # Every older draw is untouched
            assert {
                n: v for n, v in s1.dr.items() if n not in ("car_lens_f", "car_lens_k1")
            } == s0.dr
            assert (s1.pos_x, s1.pos_y, s1.yaw) == (s0.pos_x, s0.pos_y, s0.yaw)


# --------------------------------------------------------------- measurements


def test_measurements_records_refit_without_changing_october_defaults():
    ms = measurements.CALIBRATED
    # October defaults untouched
    assert ms.fisheye_f_px == 600.0 and ms.fisheye_k1 == -0.157
    assert ms.render_fov_deg == 52.0 and ms.vfov_centre_deg == 43.6
    # New refit values recorded with provenance
    assert ms.refit_fisheye_f_px == 510.0 and ms.refit_fisheye_k1 == -0.12
    assert ms.refit_fisheye_k2 == 0.0
    assert (ms.refit_hfov_deg, ms.refit_vfov_edge_deg, ms.refit_vfov_centre_deg) == (
        76.0, 55.5, 50.4
    )
    assert ms.refit_fisheye_f_range_px == (485.0, 535.0)
    assert ms.refit_fisheye_k1_range == (-0.15, -0.09)
    assert ms.provenance("refit_fisheye_f_px").uncertainty == 15.0
    assert ms.provenance("refit_fisheye_k1").uncertainty == 0.02


# --------------------------------------------------------------- live CPU sims

NO_SPAWN_NOISE = {"spawn": {"spawn_lateral_noise": 0.0, "spawn_yaw_noise": 0.0}}


def _cpu_sim(*stages, num_envs=2, resolution=(64, 48), frame_stack=1, **env_kw):
    torch.manual_seed(0)
    env_kw = {
        "backend": "cpu",
        "resolution": resolution,
        "num_envs": num_envs,
        "tracks": ("reinvent_base",),
        "random_start": False,
        "frame_stack": frame_stack,
        **env_kw,
    }
    return Builder(_camera(*stages, **env_kw).build(seed=0)).sim(extra_cfg=NO_SPAWN_NOISE)


def test_live_cpu_off_is_bit_identical():
    """car_lens=None yields bit-identical rendered frames to omitting it."""
    s0 = _cpu_sim(fov=70.0)
    s1 = _cpu_sim(DomainRandomizationCamera(car_lens=None), fov=70.0)
    assert torch.equal(s0.obs_image_buf, s1.obs_image_buf)
    a = torch.zeros(2, 2)
    obs0, rew0, *_ = s0.step(a)
    obs1, rew1, *_ = s1.step(a)
    assert torch.equal(obs0["camera"], obs1["camera"])
    assert torch.equal(rew0, rew1)


def test_live_cpu_fixed_lens_1_5x_and_grid_reuse(monkeypatch):
    """Fixed car_lens with 1.5x render_scale produces policy-res frames and reuses its grid."""
    sim = _cpu_sim(
        DomainRandomizationCamera(
            car_lens={"f": 510.0, "k1": -0.12, "render_scale": 1.5},
        ),
        fov=70.0, resolution=(64, 48), frame_stack=2,
    )
    assert sim.cfg["vision"]["camera_res"] == (96, 72)
    assert sim.cfg["vision"]["policy_res"] == (64, 48)
    obs = sim.get_observations()["camera"]
    assert obs.shape == (2, 6, 48, 64)
    assert sim.renderer._lens_grid.shape == (1, 72, 96, 2)

    # Stepping must NOT rebuild the sampling grid
    called = []
    monkeypatch.setattr(
        car_lens_mod,
        "build_lens_grid",
        lambda *a, **kw: called.append(1),
    )
    obs_next, *_ = sim.step(torch.zeros(2, 2))
    assert obs_next["camera"].shape == (2, 6, 48, 64)
    assert called == []


def test_live_cpu_per_episode_lens_redraw_and_crn_replay():
    """Per-episode f/k1 redraw only for reset envs and replay exact CRN draws."""
    dr = DomainRandomizationCamera(
        car_lens=True,
        car_lens_f_range=DEFAULT_F_RANGE,
        car_lens_k1_range=DEFAULT_K1_RANGE,
    )
    spec = _camera(
        dr, backend="cpu", resolution=(64, 48), num_envs=4,
        tracks=("reinvent_base",), frame_stack=1, fov=85.0,
    ).build(seed=3)
    sim = Builder(replace(spec, crn=True)).sim(extra_cfg=NO_SPAWN_NOISE)

    f0 = sim.renderer._lens_f.clone()
    k0 = sim.renderer._lens_k1.clone()
    assert (f0 >= 485.0).all() and (f0 <= 535.0).all() and f0.std() > 0
    assert (k0 >= -0.15).all() and (k0 <= -0.09).all() and k0.std() > 0

    # Resetting envs 0 and 1 redraws only those two envs
    sim.reset_idx(torch.tensor([0, 1]))
    assert not torch.equal(sim.renderer._lens_f[:2], f0[:2])
    assert torch.equal(sim.renderer._lens_f[2:], f0[2:])
    assert torch.equal(sim.renderer._lens_k1[2:], k0[2:])

    # CRN bank replays exact per-episode lens draws
    bank = build_scenario_bank(13, 4, sim)
    sim.attach_scenarios(bank)
    sim.reset_scenarios()
    sim.reset_idx(torch.arange(4))
    want = [bank.scenario("reinvent_base", i, 0, track_geom=sim.track).dr for i in range(4)]
    assert torch.allclose(
        sim.renderer._lens_f,
        torch.tensor([d["car_lens_f"] for d in want], dtype=torch.float32),
    )
    assert torch.allclose(
        sim.renderer._lens_k1,
        torch.tensor([d["car_lens_k1"] for d in want], dtype=torch.float32),
    )
