"""Lap-target episode end (``laps_target``) and its per-track time guard.

GPU-free: the termination rules are exercised on a stub env, the guard
derivation on the pure helper, and the metrics on synthetic streams. The
timeout and the success terminal are asserted to stay separate: a run that
ran out of time must never be reported as an off-track failure or a finish.
"""

import math

import pytest
import torch

from deepracer_genesis.configs.lap_guard import (
    LAP_GUARD_FACTOR,
    LAP_GUARD_MIN_S,
    V_FLOOR_DEFAULT,
    lap_guard_s,
    lap_guard_steps,
)
from deepracer_genesis.envs import mdp
from deepracer_genesis.envs.rewards import SPEED_BAND_DEFAULTS, speed_band
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.evaluator import (
    EvalRecord,
    aggregate_episodes,
    episode_guard_block,
)
from deepracer_genesis.experiment.spec import (
    AlgorithmSpec,
    EnvSpec,
    ExperimentSpec,
    PolicySpec,
    SpecError,
)
from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationActions,
    DomainRandomizationCamera,
    FeatureEnvironment,
    RewardShaping,
    VectorPolicy,
)

L = 10.0          # metres per lap in the termination stubs
N = 3
DT = 0.07


class _StubEnv:
    """Exposes what ``check_termination`` reads/writes; all cars on-track."""

    def __init__(self, progress_laps, off=False, flipped=False, length=L,
                 episode_length_buf=10, max_episode_length=1000):
        self.cfg = {"termination": {"off_track_margin": 0.10,
                                    "crash_penalty": -10.0,
                                    "max_laps": None,
                                    "laps_target": 3}}
        self.emit_cost = False
        self.cost_fn = "offtrack"
        self.lateral = torch.full((N,), 5.0 if off else 0.0)
        self.half_width = torch.full((N,), 0.35)
        self.half_width_term = torch.full((N,), 0.35)
        self.up_z = torch.full((N,), -1.0 if flipped else 1.0)
        self.laps = torch.zeros(N)
        self.episode_progress_m = torch.tensor(progress_laps) * torch.tensor(length)
        self.episode_length_buf = torch.full((N,), episode_length_buf)
        self.max_episode_length = max_episode_length
        self.track = type("T", (), {"total_len_env": torch.full((N,), length)})()
        self.rew_buf = torch.zeros(N)
        self.episode_sums = {}
        self.state_buf = torch.zeros(N, 3)
        self.reset_buf = torch.zeros(N, dtype=torch.bool)


# --------------------------------------------------------- termination rules
def test_terminates_at_exactly_the_lap_target():
    env = _StubEnv([1.0, 2.999, 3.0])
    mdp.check_termination(env)
    # env 1 is a hair short, env 2 is exactly on the target
    assert env.success_buf.tolist() == [False, False, True]
    assert env.reset_buf.tolist() == [False, False, True]


def test_no_termination_before_the_lap_target():
    env = _StubEnv([0.98, 2.5, 2.99])
    mdp.check_termination(env)
    assert not env.success_buf.any()
    assert not env.reset_buf.any()
    assert not env.time_out_buf.any()


def test_off_track_still_ends_early_and_is_not_a_success():
    # env 1 reaches the distance on the very step it leaves the road
    env = _StubEnv([0.4, 3.0, 0.4], off=True)
    env.lateral = torch.tensor([0.0, 5.0, 0.0])
    mdp.check_termination(env)
    assert env.reset_buf.tolist() == [False, True, False]
    assert env.success_buf.tolist() == [False, False, False]
    assert env.offtrack_buf.tolist() == [False, True, False]


def test_a_flip_on_the_target_step_is_not_a_success():
    env = _StubEnv([0.4, 3.0, 0.4])
    env.up_z = torch.tensor([1.0, -1.0, 1.0])
    mdp.check_termination(env)
    assert env.success_buf.tolist() == [False, False, False]
    assert env.reset_buf.tolist() == [False, True, False]


def test_each_track_times_out_at_its_own_guard():
    guards = lap_guard_steps(lap_guard_s(torch.tensor([8.0, 21.7, 60.0]), 3), DT)
    env = _StubEnv([0.5, 1.0, 2.9], max_episode_length=guards)
    env.episode_length_buf.fill_(guards[1])
    mdp.check_termination(env)
    assert env.time_out_buf.tolist() == [True, True, False]
    assert torch.equal(env.reset_buf, env.time_out_buf)


def test_time_cap_is_a_timeout_not_a_success():
    env = _StubEnv([0.5, 1.0, 2.9], episode_length_buf=1000)
    mdp.check_termination(env)
    assert env.time_out_buf.tolist() == [True, True, True]
    assert not env.success_buf.any()
    # a timeout is a truncation (bootstrapped), the success terminal is not
    assert not env.rew_buf.any()             # no crash penalty either way


# ------------------------------------------------------------- guard formula
def test_guard_is_derived_per_track_and_short_tracks_keep_the_floor():
    short = lap_guard_s(21.7, 3)
    long = lap_guard_s(60.0, 3)
    assert short == pytest.approx(max(LAP_GUARD_MIN_S, 3 * 21.7 / 1.2 * LAP_GUARD_FACTOR))
    assert long == pytest.approx(3 * 60.0 / 1.2 * LAP_GUARD_FACTOR)
    assert long > short > 0.0


def test_guard_rounds_up_to_whole_control_steps():
    assert lap_guard_steps(lap_guard_s(21.7, 3), DT) == math.ceil(lap_guard_s(21.7, 3) / DT)
    assert lap_guard_steps(31.0, DT) == math.ceil(31.0 / DT)


def test_guard_accepts_a_per_env_length_tensor():
    lengths = torch.tensor([21.7, 60.0, 8.0])
    guard = lap_guard_s(lengths, 3)
    assert guard.shape == (3,)
    assert float(guard[2]) == LAP_GUARD_MIN_S   # 8 m: floored at 30 s
    assert float(guard[1]) > float(guard[0]) > 0.0


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_laps_target_must_be_a_positive_int(bad):
    with pytest.raises(ValueError):
        lap_guard_s(21.7, bad)


def test_guard_honours_a_custom_pace_floor():
    assert lap_guard_s(60.0, 3, 2.0) == pytest.approx(3 * 60.0 / 2.0 * LAP_GUARD_FACTOR)


# --------------------------------------------------------------- spec wiring
def _spec(**env_kw):
    spec = ExperimentSpec(policy=PolicySpec(actor_keys=("state",),
                                            critic_keys=("state",)),
                          algorithm=AlgorithmSpec())
    return FeatureEnvironment(**env_kw).apply(spec)


def test_laps_target_threads_to_cfg_and_derives_an_unset_cap():
    cfg = Builder(_spec(laps_target=3)).sim_cfg()
    assert cfg["termination"]["laps_target"] == 3
    assert cfg["sim"]["episode_length_s"] is None      # derive per track
    assert cfg["termination"]["v_floor"] == V_FLOOR_DEFAULT
    assert Builder(_spec()).sim_cfg()["termination"]["laps_target"] is None
    assert Builder(_spec()).sim_cfg()["sim"]["episode_length_s"] == 30.0


def test_an_explicit_episode_length_wins_over_the_derivation():
    cfg = Builder(_spec(laps_target=3, episode_length_s=45.0)).sim_cfg()
    assert cfg["sim"]["episode_length_s"] == 45.0


def test_v_floor_threads_to_cfg_only_when_set():
    assert Builder(_spec(laps_target=3, v_floor=1.5)).sim_cfg()["termination"]["v_floor"] == 1.5
    assert Builder(_spec(laps_target=3)).sim_cfg()["termination"]["v_floor"] == V_FLOOR_DEFAULT


@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_laps_target_validation(bad):
    with pytest.raises(SpecError, match="laps_target"):
        _spec(laps_target=bad).validate()


@pytest.mark.parametrize("bad", [0.0, -1.2, float("nan")])
def test_v_floor_validation(bad):
    with pytest.raises(SpecError, match="v_floor"):
        _spec(laps_target=3, v_floor=bad).validate()


def test_laps_target_reaches_the_camera_env_too():
    base = ExperimentSpec(
        policy=PolicySpec(actor_keys=("camera",), critic_keys=("camera", "state"),
                          cnn={"channels": (32,)}),
        algorithm=AlgorithmSpec())
    cam = CameraEnvironment(laps_target=3).apply(base)
    assert cam.env.laps_target == 3
    assert Builder(cam).sim_cfg()["termination"]["laps_target"] == 3


# ------------------------------------------------------------------- hashing
def _six_golden_specs() -> dict:
    """Build the repo's six hash-exemption fixtures (same as the other tests)."""
    feature_base = FeatureEnvironment(num_envs=4, backend="cpu") >> VectorPolicy() >> PPO()
    camera_base = CameraEnvironment() >> AsymmetricCameraPolicy() >> PPO()
    minimal = ExperimentSpec(
        env=EnvSpec(modality="feature"),
        policy=PolicySpec(actor_keys=("state",), critic_keys=("state",)),
        algorithm=AlgorithmSpec())
    dr_spec = (FeatureEnvironment(num_envs=4, backend="cpu") >> VectorPolicy()
               >> DomainRandomizationActions(delay_steps=1, steer_noise=0.02) >> PPO())
    camera_car = (CameraEnvironment(control_dt_s=0.07, frame_stack=2,
                                    frame_interval_s=0.07)
                  >> DomainRandomizationCamera(
                      camera_jitter={"pitch_deg": 5.0, "pos_m": 0.005})
                  >> AsymmetricCameraPolicy()
                  >> DomainRandomizationActions(latency_ms=(30, 90))
                  >> RewardShaping(scales={"steering": 0.3})
                  >> PPO(horizon_s=3.99))
    camera_jitter = (CameraEnvironment(fov=90.0)
                     >> DomainRandomizationCamera(brightness=(0.7, 1.3),
                                                  camera_jitter=True)
                     >> AsymmetricCameraPolicy() >> PPO())
    return {
        "feature_base": feature_base.build(seed=0),
        "camera_base": camera_base.build(),
        "minimal_feature": minimal,
        "dr_spec": dr_spec.build(seed=0),
        "camera_car": camera_car.build(),
        "camera_jitter_fov": camera_jitter.build(),
    }


def test_unset_laps_target_keeps_the_six_golden_ids():
    """The repo's six hash-exemption fixtures: unset == the pre-change spec."""
    ids = {name: spec.id() for name, spec in _six_golden_specs().items()}
    assert ids == {
        "feature_base": "954bac4294db",
        "camera_base": "115343e98fa5",
        "minimal_feature": "24bb86d09cbc",
        "dr_spec": "4ed80d52ee6a",
        "camera_car": "1fe4c9196899",
        "camera_jitter_fov": "0f0c43508874",
    }


def test_setting_the_lap_target_changes_the_id():
    assert _spec().id() != _spec(laps_target=3).id()
    assert _spec(laps_target=3).id() != _spec(laps_target=3, v_floor=1.5).id()


# ------------------------------------------------------------------- metrics
def _streams(T=12, N=3, ends=(2, 3, 4), progress=None, halt_at=(), timeout_at=()):
    """Build evaluator-shaped (T, N) streams with one episode per env."""
    done = torch.zeros(T, N, dtype=torch.bool)
    offtrack = torch.zeros(T, N, dtype=torch.bool)
    timeout = torch.zeros(T, N, dtype=torch.bool)
    delta = torch.zeros(T, N)
    for i, e in enumerate(ends):
        done[e, i] = True
        offtrack[e, i] = i in halt_at
        timeout[e, i] = i in timeout_at
        if progress is not None:
            # one lump of progress on the terminal step
            delta[e, i] = progress[i]
    return {"reward": torch.zeros(T, N), "done": done, "progress_delta": delta,
            "offtrack": offtrack, "timeout": timeout}


def test_timeout_is_reported_separately_from_offtrack():
    s = _streams(progress=(5.0, 5.0, 30.0), halt_at={1}, timeout_at={0})
    m = aggregate_episodes(control_dt=DT, track_length=L, laps_target=3, **s)
    assert m["episodes"] == 3
    assert m["timeout_rate"] == pytest.approx(1 / 3)
    assert m["offtrack_rate"] == pytest.approx(1 / 3)
    assert m["halt_rate"] == pytest.approx(1 / 3)
    # only env 2 reached three laps without a halt
    assert m["clean_completion_rate"] == pytest.approx(1 / 3)


def test_clean_completion_needs_the_full_lap_target():
    # env 0 completed one lap cleanly, env 1 completed two: neither is a
    # 3-lap clean finish, so the rate is 0 (the old 1-lap rule would say 1)
    s = _streams(progress=(9.9, 20.0, 10.0))
    m = aggregate_episodes(control_dt=DT, track_length=L, laps_target=3, **s)
    assert m["completion_rate"] == pytest.approx(2 / 3)
    assert m["clean_completion_rate"] == 0.0
    m1 = aggregate_episodes(control_dt=DT, track_length=L, **s)
    assert m1["clean_completion_rate"] == pytest.approx(2 / 3)   # legacy rule


def test_laps_completed_counts_whole_laps():
    s = _streams(progress=(9.9, 20.0, 30.0))
    m = aggregate_episodes(control_dt=DT, track_length=L, laps_target=3, **s)
    assert m["mean_laps"] == pytest.approx((0.99 + 2.0 + 3.0) / 3)
    assert m["laps_completed"] == pytest.approx(5 / 3)     # 0 + 2 + 3


def test_default_rule_is_byte_identical_when_absent():
    s = _streams(progress=(10.0, 20.0, 5.0), halt_at={1})
    m = aggregate_episodes(control_dt=DT, track_length=L, **s)
    assert m["clean_completion_rate"] == pytest.approx(1 / 3)
    assert m["timeout_rate"] == 0.0
    assert "laps_target" not in m


# -------------------------------------------------------------------- record
def test_guard_is_recorded_per_track():
    spec = _spec(laps_target=3)
    holdout = {
        "2022_may_pro": {"episode_time_guard_s": 187.5, "episode_time_guard_steps": 2679,
                         "laps_completed": 2.5, "timeout_rate": 0.25},
        "reinvent_base": {"episode_time_guard_s": 67.8, "episode_time_guard_steps": 969,
                          "laps_completed": 3.0, "timeout_rate": 0.0},
    }
    block = episode_guard_block(spec, holdout)
    assert block["laps_target"] == 3
    assert block["time_cap_derived"] is True
    assert block["per_track"]["2022_may_pro"]["time_cap_s"] == 187.5
    assert block["per_track"]["reinvent_base"]["time_cap_steps"] == 969
    # no lap target: the historical record shape, nothing added
    assert episode_guard_block(_spec(), holdout) == {}


def test_episode_guard_round_trips_through_the_record(tmp_path):
    record = EvalRecord(spec_id="x", spec={}, seed=0, group=None, variant=None,
                        episode_guard={"laps_target": 3, "per_track": {}})
    path = record.save(str(tmp_path))
    assert EvalRecord.load(path).episode_guard["laps_target"] == 3


# ------------------------------------------------------- anti-crawl reward
class _RewardEnv:
    """Minimal env double for ``speed_band`` (one env, constant speed)."""

    def __init__(self, v, params):
        self.v_forward = torch.tensor([v])
        self.d_progress = torch.tensor([v * DT])
        self.lateral = torch.zeros(1)
        self.half_width = torch.full((1,), 0.35)
        self.half_width_term = torch.full((1,), 0.35)
        self.curvature_ahead = torch.zeros(1)
        self.laps = torch.zeros(1)
        self.episode_length_buf = torch.tensor([5])
        self.dt = DT
        self.cfg = {"termination": {"off_track_margin": 0.10}}
        self.reward_params = params


def _params(**extra):
    p = dict(SPEED_BAND_DEFAULTS)
    p.update(extra)
    return p


def test_gauss_band_peaks_at_v_star_and_trapezoid_does_not():
    g = _params(speed_shape="gauss", v_star=2.0, sigma=0.6)
    values = [float(speed_band(_RewardEnv(v, g))[0])
              for v in (1.5, 2.0, 2.6)]
    assert values[1] > values[0] and values[1] > values[2]
    trap = _params()
    # per-LAP payout (per-step reward / speed): the flat plateau pays a slower
    # car more for the same lap, which the unimodal band removes
    flat = [float(speed_band(_RewardEnv(v, trap))[0]) / v for v in (1.5, 2.0)]
    assert flat[0] > flat[1]
    gauss = [float(speed_band(_RewardEnv(v, g))[0]) / v for v in (1.5, 2.0)]
    assert gauss[1] > gauss[0]


def test_time_cost_is_charged_per_second():
    base = _params()
    charged = _params(w_time_s=1.6)
    env_base = _RewardEnv(2.0, base)
    env_cost = _RewardEnv(2.0, charged)
    assert float(speed_band(env_base)[0] - speed_band(env_cost)[0]) == pytest.approx(1.6 * DT)
