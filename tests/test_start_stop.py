"""Slow start and rolling stop of the wheel-speed target (ADR 0012).

The real car waits 0.5-0.7 s, rises at about 0.4 m/s^2 and rolls to a stop at
about 1.1 m/s^2 (reports/2026-12-21_lab_data). Three per-episode ranges shape the
target in ``mdp.shape_wheel_speed``. All are off by default: ids, CRN banks and
trajectories stay bit-identical.
"""

import pytest
import torch
from test_crn import _distinct_fake_env, _FakeEnv

from deepracer_genesis.crn import START_STOP_KNOBS, ScenarioBank, build_scenario_bank
from deepracer_genesis.envs import mdp
from deepracer_genesis.experiment import (
    PPO,
    DomainRandomizationActions,
    FeatureEnvironment,
    SpecError,
    VectorPolicy,
)
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.spec import strip_dr
from deepracer_genesis.randomization.catalog import BY_NAME

DT = 0.02
ON = dict(
    throttle_scale=0.45,
    throttle_accel_limit=(0.3, 0.5),
    throttle_decel_limit=(0.8, 1.4),
    throttle_start_delay_s=(0.5, 0.7),
)


def _run(target_of_t, steps, **limits):
    """Run the shaper alone and return the command per step."""
    v = torch.zeros(1, 1)
    wait = torch.zeros(1, 1)
    out = []
    lim = {k: torch.tensor([[x]]) for k, x in limits.items()}
    for i in range(steps):
        v, wait = mdp.shape_wheel_speed(
            torch.tensor([[target_of_t(i * DT)]]), v, wait, DT,
            accel=lim.get("accel"), decel=lim.get("decel"), delay=lim.get("delay"))
        out.append(float(v))
    return out


def test_no_limits_pass_the_target_through():
    got = _run(lambda t: 0.9 if t < 1.0 else 0.0, 100)
    assert got == pytest.approx([0.9 if i * DT < 1.0 else 0.0 for i in range(100)])


def test_start_delay_holds_a_car_at_rest_then_releases():
    got = _run(lambda t: 0.9, 60, delay=0.5)
    assert max(got[:24]) == 0.0 and got[25] == pytest.approx(0.9)


def test_accel_limit_is_a_ramp_that_stops_at_the_target():
    got = _run(lambda t: 0.9, 200, accel=0.45)
    assert got[49] == pytest.approx(0.45 * 50 * DT)       # 0.45 m/s after 1 s
    assert got[-1] == pytest.approx(0.9)
    assert all(b - a <= 0.45 * DT + 1e-6 for a, b in zip(got, got[1:]))


def test_decel_limit_rolls_down_and_a_moving_car_does_not_wait_again():
    cut = 2.0
    got = _run(lambda t: 0.9 if t < cut else (0.9 if 2.3 < t < 2.4 else 0.0), 200,
               accel=10.0, decel=1.1, delay=0.5)
    i = int(cut / DT)
    assert got[i + 9] == pytest.approx(got[i - 1] - 1.1 * 10 * DT, abs=1e-5)
    assert got[i - 1] / 1.1 / DT > 20                      # still rolling >0.4 s later
    assert got[int(2.35 / DT)] > got[int(2.29 / DT)]        # re-throttle mid-roll: no new delay


def test_a_stopped_car_waits_again_after_a_full_stop():
    got = _run(lambda t: 0.9 if (t < 1.0 or t > 3.0) else 0.0, 200,
               accel=10.0, decel=10.0, delay=0.5)
    assert got[int(2.9 / DT)] == 0.0
    assert got[int(3.2 / DT)] == 0.0 and got[int(3.6 / DT)] > 0.0


# ------------------------------------------------------------------- spec layer

def _feature():
    return FeatureEnvironment(num_envs=4, backend="cpu") >> VectorPolicy() >> PPO()


def test_off_by_default_keeps_the_ids():
    assert _feature().build(seed=0).id() == "52e4aacd672e"
    dr = DomainRandomizationActions(steer_asym_ratio_range=(0.6, 1.7),
                                    throttle_scale=0.45, throttle_deadband=0.35)
    assert (_feature() >> dr).build(seed=0).id() == "684656c9119f"


def test_on_changes_the_id_reaches_the_cfg_and_strip_dr_removes_it():
    off = (_feature() >> DomainRandomizationActions(throttle_scale=0.45)).build(seed=0)
    spec = (_feature() >> DomainRandomizationActions(**ON)).build(seed=0)
    assert spec.id() != off.id()
    cfg = Builder(spec).sim_cfg()["action_dr"]
    assert all(cfg[k] == ON[k] for k in START_STOP_KNOBS)
    assert "throttle_accel_limit" not in Builder(off).sim_cfg()["action_dr"]
    nominal = strip_dr(spec, keep=())
    assert all(getattr(nominal.action_dr, k) is None for k in START_STOP_KNOBS)
    assert strip_dr(spec, keep=("*",)).action_dr == spec.action_dr


@pytest.mark.parametrize("bad", [
    {"throttle_accel_limit": (0.3, 0.5)},                        # needs throttle_scale
    {"throttle_scale": 0.45, "throttle_accel_limit": (0.0, 0.5)},
    {"throttle_scale": 0.45, "throttle_accel_limit": (0.5, 0.3)},
    {"throttle_scale": 0.45, "throttle_accel_limit": (0.3, float("inf"))},
    {"throttle_scale": 0.45, "throttle_start_delay_s": (-0.1, 0.5)},
    {"throttle_scale": 0.45, "throttle_decel_limit": (0.8, 1.4)},  # needs the accel limit
])
def test_bad_ranges_refuse_to_build(bad):
    with pytest.raises(SpecError):
        (_feature() >> DomainRandomizationActions(**bad)).build()


def test_a_fixed_value_is_a_degenerate_range_and_zero_delay_is_allowed():
    ok = dict(throttle_scale=0.45, throttle_accel_limit=(0.4, 0.4),
              throttle_start_delay_s=(0.0, 0.0))
    assert (_feature() >> DomainRandomizationActions(**ok)).build().id()


def test_the_catalog_lists_the_knobs_at_the_measured_bounds():
    assert BY_NAME["throttle_accel_limit"].wide == (0.3, 0.5)
    assert BY_NAME["throttle_decel_limit"].wide == (0.8, 1.4)
    assert BY_NAME["throttle_start_delay_s"].wide == (0.5, 0.7)


# -------------------------------------------------------------------------- CRN

def test_crn_off_keeps_the_bank_and_on_adds_one_draw_per_episode(tmp_path):
    base = build_scenario_bank(7, 8, _FakeEnv())
    assert base.digest() == "43e226f90fd57b1d7437ddcd54041682cf51c1191198a8d4b5acac32cbe2a7b0"
    assert "start_stop" not in base.env_sig

    ad = {"throttle_scale": 0.45, **{k: ON[k] for k in START_STOP_KNOBS}}
    env_single = _distinct_fake_env(["Singapore"], [0, 0])
    env_single.cfg["action_dr"] = dict(ad)
    env_pair = _distinct_fake_env(["Monaco", "Singapore"], [0, 1, 0, 1])
    env_pair.cfg["action_dr"] = dict(ad)
    plain = _distinct_fake_env(["Singapore"], [0, 0])
    plain.cfg["action_dr"] = {"throttle_scale": 0.45}

    b1 = build_scenario_bank(19, 4, env_single)
    b2 = ScenarioBank.load(build_scenario_bank(19, 4, env_pair).save(str(tmp_path / "b.json")))
    b0 = build_scenario_bank(19, 4, plain)
    for slot in range(2):
        for k in range(4):
            s1 = b1.scenario("Singapore", slot, k, track_geom=env_single.track)
            s2 = b2.scenario("Singapore", slot, k, track_geom=env_pair.track)
            s0 = b0.scenario("Singapore", slot, k, track_geom=plain.track)
            assert s1.dr == s2.dr
            for name in START_STOP_KNOBS:
                lo, hi = ON[name]
                assert lo <= s1.dr[name] <= hi and name not in s0.dr
            # every older draw is untouched by turning the shaper on
            assert {n: v for n, v in s1.dr.items() if n not in START_STOP_KNOBS} == s0.dr
            assert (s1.pos_x, s1.pos_y, s1.yaw) == (s0.pos_x, s0.pos_y, s0.yaw)
    a = b1.scenario("Singapore", 0, 0, track_geom=env_single.track).dr
    assert a != b1.scenario("Singapore", 1, 0, track_geom=env_single.track).dr


# ------------------------------------------------------------------- live (CPU)

def _sim(dr, n=4):
    torch.manual_seed(0)
    env = FeatureEnvironment(backend="cpu", num_envs=n, tracks=("reinvent_base",),
                             random_start=False)
    return Builder((env >> dr >> VectorPolicy(keys=("state",)) >> PPO()).build(seed=0)).sim()


def test_off_leaves_no_state_and_the_target_object_itself():
    sim = _sim(DomainRandomizationActions(throttle_scale=0.45, throttle_deadband=0.35))
    speed = torch.ones(4, 1)
    assert sim._v_cmd is None and sim._shape_speed(speed, 0.02) is speed


def test_off_rollout_is_identical_with_and_without_the_new_fields():
    kw = dict(throttle_scale=0.45, throttle_deadband=0.35,
              throttle_mps_per_unit=(2.25, 2.25))
    a = torch.tensor([[0.2, 0.6]] * 4)
    outs = []
    for dr in (DomainRandomizationActions(**kw),
               DomainRandomizationActions(**kw, throttle_accel_limit=None)):
        sim = _sim(dr)
        for _ in range(15):
            obs, rew, *_ = sim.step(a.clone())
        outs.append((obs["state"], rew))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def test_live_car_waits_ramps_rolls_and_redraws_per_episode():
    dr = DomainRandomizationActions(
        throttle_scale=0.45, throttle_mps_per_unit=(2.25, 2.25),
        throttle_accel_limit=(0.3, 0.5), throttle_decel_limit=(0.8, 1.4),
        throttle_start_delay_s=(0.5, 0.7))
    sim = _sim(dr, n=8)
    acc0 = sim._start_stop["throttle_accel_limit"].clone()
    assert acc0.std() > 0 and (acc0 >= 0.3).all() and (acc0 <= 0.5).all()
    go = torch.tensor([[0.0, 0.8]] * 8)
    cmds = []
    for _ in range(int(3.0 / sim.dt)):
        sim.step(go.clone())
        cmds.append(sim._v_cmd.clone().flatten())
    cmds = torch.stack(cmds)
    delay = sim._start_stop["throttle_start_delay_s"]
    assert (cmds[: int(0.45 / sim.dt)] == 0).all()                  # still waiting
    assert (cmds[-1] > 0).all() and (cmds[-1] <= 1.03).all()
    rate = (cmds[1:] - cmds[:-1]).max(dim=0).values / sim.dt
    assert (rate <= acc0 + 1e-4).all()
    assert (delay >= 0.5).all()
    sim.reset_idx(torch.tensor([0, 1]))
    assert (sim._v_cmd[:2] == 0).all() and (sim._v_cmd[2:] > 0).all()
    assert not torch.equal(sim._start_stop["throttle_accel_limit"][:2], acc0[:2])
    assert torch.equal(sim._start_stop["throttle_accel_limit"][2:], acc0[2:])


def test_decel_limit_lifts_the_wheel_torque_cap_only_when_set():
    from deepracer_genesis.envs.base_env import BRAKE_TORQUE_NM
    assert BRAKE_TORQUE_NM > 3.0
    seen = []
    from deepracer_genesis.envs import entities
    orig = entities.Car.configure

    def spy(self, car_cfg, device):
        seen.append(car_cfg["wheel_max_torque"])
        return orig(self, car_cfg, device)

    entities.Car.configure = spy
    try:
        _sim(DomainRandomizationActions(throttle_scale=0.45, throttle_accel_limit=(0.4, 0.4)), 2)
        _sim(DomainRandomizationActions(throttle_scale=0.45, throttle_accel_limit=(0.4, 0.4),
                                        throttle_decel_limit=(1.1, 1.1)), 2)
    finally:
        entities.Car.configure = orig
    assert seen == [3.0, BRAKE_TORQUE_NM]


def test_live_cpu_sim_replays_crn_start_stop_draws():
    from dataclasses import replace
    dr = DomainRandomizationActions(**ON)
    env = FeatureEnvironment(backend="cpu", tracks=("reinvent_base",), num_envs=4)
    spec = (env >> dr >> VectorPolicy() >> PPO()).build(seed=3)
    sim = Builder(replace(spec, crn=True)).sim()
    bank = build_scenario_bank(13, 4, sim)
    sim.attach_scenarios(bank)
    sim.reset_scenarios()
    sim.reset_idx(torch.arange(4))
    want = [bank.scenario("reinvent_base", i, 0, track_geom=sim.track).dr for i in range(4)]
    for name in START_STOP_KNOBS:
        assert torch.allclose(sim._start_stop[name],
                              torch.tensor([d[name] for d in want]))


# ------------------------------------------------------------------ measurements

def test_lab_values_are_recorded_but_move_no_default():
    from deepracer_genesis import measurements
    ms = measurements.CALIBRATED
    assert (ms.speed_per_throttle_mps, ms.stop_decel_mps2) == (2.25, 1.1)
    assert ms.start_delay_s == (0.5, 0.7) and ms.start_accel_mps2 == (0.3, 0.5)
    assert ms.provenance("stop_decel_mps2").status == "measured"
    assert ms.throttle_deadband == 0.35 and ms.fisheye_f_px == 600.0
    assert set(measurements.calibrated().action_dr) == {
        "latency_ms", "latency_jitter_ms", "decision_drop", "steer_asym_ratio_range",
        "steer_asym_trim", "steer_asym_symmetric_frac", "throttle_scale",
        "throttle_deadband"}
