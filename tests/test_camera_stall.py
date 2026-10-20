"""Camera stall events (randomization.latency.CameraStall).

Sim-to-car calibration (2026-10-17): the car's camera stream stalls for
>= 1 s under CPU load. CameraStall models the inference-NODE behaviour
(the observation freezes but decisions keep being made on the stale frame)
-- NOT the car's e2e_drive fallback, which holds then zeroes the command
after 0.5 s.
"""

import math

import pytest
import torch

from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationCamera,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.randomization.latency import CameraStall


def _camera(*stages, **env_kw):
    pipe = CameraEnvironment(**env_kw)
    for stage in stages:
        pipe = pipe >> stage
    return pipe >> AsymmetricCameraPolicy() >> PPO()


def _frame(val, n=2, c=3, h=4, w=4):
    return torch.full((n, c, h, w), float(val))


def test_zero_probability_is_passthrough():
    cs = CameraStall(2, p_per_s=0.0, dur_lo=1.0, dur_hi=1.5, dt=0.05, device="cpu")
    for v in (0.1, 0.2, 0.3):
        assert torch.equal(cs.advance(_frame(v)), _frame(v))


def test_invalid_duration_range_raises():
    with pytest.raises(ValueError, match="camera_stall_dur"):
        CameraStall(2, p_per_s=0.1, dur_lo=1.5, dur_hi=1.0, dt=0.05, device="cpu")


def test_invalid_probability_raises():
    with pytest.raises(ValueError, match="camera_stall_p"):
        CameraStall(2, p_per_s=-0.1, dur_lo=1.0, dur_hi=1.5, dt=0.05, device="cpu")


def test_guaranteed_stall_freezes_for_the_exact_duration():
    """A huge p_per_s makes p_step ~ 1: a stall starts on the first idle step;
    a fixed 1.0 s duration (dur_lo == dur_hi) holds for exactly one more step."""
    torch.manual_seed(0)
    cs = CameraStall(1, p_per_s=1e9, dur_lo=1.0, dur_hi=1.0, dt=1.0, device="cpu")
    assert cs._p_step == pytest.approx(1.0)
    out1 = cs.advance(_frame(1))
    assert torch.equal(out1, _frame(1))     # the onset frame itself, unchanged
    assert cs._active[0]
    out2 = cs.advance(_frame(2))
    assert torch.equal(out2, _frame(1))     # frozen: still the onset frame
    out3 = cs.advance(_frame(3))
    assert torch.equal(out3, _frame(3))     # resumed: fresh frame again


def test_per_env_independence():
    """Env 0 forced to stall, env 1 never does; each is independent."""
    torch.manual_seed(0)
    cs = CameraStall(2, p_per_s=0.0, dur_lo=1.0, dur_hi=1.0, dt=1.0, device="cpu")
    cs._active[0] = True
    cs._remaining[0] = 1.0
    cs._frozen = _frame(9)
    out = cs.advance(_frame(2))
    assert out[0, 0, 0, 0].item() == 9.0    # env 0 frozen
    assert out[1, 0, 0, 0].item() == 2.0    # env 1 fresh


def test_reset_ends_an_in_progress_stall():
    cs = CameraStall(2, p_per_s=1.0, dur_lo=5.0, dur_hi=5.0, dt=1.0, device="cpu")
    cs.advance(_frame(1))
    assert cs._active.any()
    cs.reset(torch.tensor([0, 1]))
    assert not cs._active.any()
    assert torch.equal(cs._remaining, torch.zeros(2))


def test_reseed_initializes_the_frozen_buffer_before_any_advance():
    cs = CameraStall(2, p_per_s=0.0, dur_lo=1.0, dur_hi=1.0, dt=1.0, device="cpu")
    cs.reseed(torch.tensor([0, 1]), _frame(3))
    assert cs._frozen is not None
    assert torch.equal(cs.advance(_frame(5)), _frame(5))   # p=0: still passthrough


def test_rate_to_step_probability_matches_the_poisson_formula():
    cs = CameraStall(1, p_per_s=0.2, dur_lo=1.0, dur_hi=1.5, dt=0.1, device="cpu")
    assert cs._p_step == pytest.approx(1.0 - math.exp(-0.2 * 0.1))


def test_shape_preserved():
    cs = CameraStall(5, p_per_s=0.1, dur_lo=1.0, dur_hi=1.5, dt=0.07, device="cpu")
    f = torch.rand(5, 3, 8, 12)
    assert cs.advance(f).shape == f.shape


def test_duration_drawn_within_range_over_many_trials():
    """Statistical check: observed stall lengths land in [dur_lo, dur_hi] / dt,
    within +/-1 step, across many forced-restart trials."""
    torch.manual_seed(0)
    dt = 0.1
    lengths = []
    for _ in range(200):
        cs = CameraStall(1, p_per_s=1.0, dur_lo=1.0, dur_hi=1.5, dt=dt, device="cpu")
        n_steps = 0
        cs.advance(_frame(0))               # forces a stall (p_step ~ 1 at dt=1 scale?)
        # p_per_s=1.0 at dt=0.1 gives p_step ~ 0.095, not guaranteed on step 1 —
        # drive until one starts, bounded so the test can't hang.
        for _ in range(200):
            if cs._active[0]:
                break
            cs.advance(_frame(0))
        assert cs._active[0], "a stall never started within the trial budget"
        while cs._active[0]:
            cs.advance(_frame(0))
            n_steps += 1
        lengths.append(n_steps * dt)
    lo, hi = min(lengths), max(lengths)
    assert lo >= 1.0 - dt - 1e-6
    assert hi <= 1.5 + dt + 1e-6


# ------------------------------------------------------------------ spec layer

def test_off_by_default_keeps_the_golden_id():
    assert _camera().build().id() == "115343e98fa5"


def test_builder_emits_camera_stall_only_when_set():
    off = Builder(_camera().build()).sim_cfg()
    assert "image_aug" not in off
    on = Builder(_camera(DomainRandomizationCamera(
        camera_stall_p=0.1, camera_stall_dur=(1.0, 1.5))).build()).sim_cfg()
    assert on["image_aug"] == {"camera_stall_p": 0.1, "camera_stall_dur": (1.0, 1.5)}


def test_camera_stall_dur_defaults_when_unset():
    on = Builder(_camera(DomainRandomizationCamera(camera_stall_p=0.1)).build()).sim_cfg()
    assert on["image_aug"]["camera_stall_dur"] == (1.0, 1.5)


def test_set_camera_stall_changes_the_id():
    base = _camera().build(seed=0)
    on = _camera(DomainRandomizationCamera(camera_stall_p=0.1)).build(seed=0)
    assert on.id() != base.id()


# ------------------------------------------------------------------- CPU sim

RES = (64, 48)


def _sim(*stages, **env_kw):
    torch.manual_seed(0)
    env_kw = {"backend": "cpu", "resolution": RES, "num_envs": 2,
              "tracks": ("reinvent_base",), "random_start": False, "frame_stack": 1,
              **env_kw}
    return Builder(_camera(*stages, **env_kw).build()).sim()


def test_off_leaves_the_frame_latency_and_stall_hooks_unset():
    sim = _sim()
    assert sim._camera_stall is None


def test_a_guaranteed_stall_freezes_the_observed_frame_in_the_live_sim():
    torch.manual_seed(0)
    sim = _sim(DomainRandomizationCamera(camera_stall_p=1e9, camera_stall_dur=(1.0, 1.0)))
    assert sim._camera_stall is not None
    frame_at_onset = sim.obs_image_buf.clone()
    sim.step(torch.zeros(sim.num_envs, 2))      # onset step: no visible change yet
    assert sim._camera_stall._active.all()
    sim.step(torch.zeros(sim.num_envs, 2))      # mid-stall: observation frozen
    assert torch.equal(sim.obs_image_buf, frame_at_onset)
