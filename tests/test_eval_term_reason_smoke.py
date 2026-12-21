"""End-to-end smoke: a CPU eval rollout where a stall and a tip are recorded.

Builds one small CPU-backend feature sim (no GPU, no rendering), injects two
faults a dashboard has to be able to tell apart — a dead drivetrain on env 0
(commanded to move, never moving) and a forced roll on env 1 — and asserts the
parquet the evaluator writes carries the schema-v3 block with ``stall`` set in
the stalled window, ``flipped``/``term_reason`` set on the tipped step, and the
per-episode ``term_*`` counts in the metrics, so a summary needs no parquet.
"""

import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from deepracer_genesis.analysis.telemetry import (
    COLUMNS,
    SCHEMA_KEY,
    SCHEMA_VERSION,
    STALL_CMD_EPS,
    STALL_HOLD_STEPS,
    STALL_SPEED_EPS,
    TERM_REASONS,
    episode_agg,
    term_reason_counts,
)
from deepracer_genesis.experiment import PPO, FeatureEnvironment, VectorPolicy
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.evaluator import evaluate_policy

STEPS = 300                 # a few hundred control steps: 3 episodes per env
TIP_AT = 40                 # control step at which env 1 is put on its side
TIP_ROLL = math.radians(110)
THROTTLE = 0.5              # commands 0.1 + 0.75 * (4.0 - 0.1) = 3.025 m/s
CMD_SPEED = 3.025
FAULTY_ENV, TIPPED_ENV = 0, 1


def _qmul(a, b):
    """Hamilton product of two wxyz quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw]


@pytest.fixture(scope="module")
def rollout(tmp_path_factory):
    """One CPU rollout with both faults injected; returns (metrics, parquet)."""
    spec = (FeatureEnvironment(backend="cpu", num_envs=2,
                               tracks=("reinvent_base",), random_start=False,
                               control_dt_s=0.02, episode_length_s=2.0)
            >> VectorPolicy(keys=("state",)) >> PPO()).build(seed=0)
    sim = Builder(spec).sim()

    # fault 1: env 0's drivetrain is dead — the wheel targets are forced to
    # zero while the command the recorder sees still asks for 3.025 m/s
    drive = sim.car.drive

    def dead_drivetrain(steer, speed):
        speed = speed.clone()
        speed[FAULTY_ENV] = 0.0
        drive(steer, speed)

    sim.car.drive = dead_drivetrain

    def tip_over(env_id: int, roll: float) -> None:
        """Teleport one env onto its side, keeping its position and heading."""
        ids = torch.tensor([env_id], device=sim.device)
        qpos = torch.zeros(1, 13, device=sim.device)
        qpos[:, 0:2] = sim.base_pos[ids, :2]
        qpos[:, 2] = sim.cfg["spawn"]["spawn_height"] + 0.03
        yaw = float(sim.yaw[ids][0])
        qpos[:, 3:7] = torch.tensor(
            _qmul([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
                  [math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0]),
            device=sim.device)
        sim.car.reset_pose(qpos, ids)

    clock = {"t": 0}

    def actor(td):
        if clock["t"] == 0:
            assert not sim.episode_length_buf.any()
            assert not sim.episode_progress_m.any()
            assert not sim.laps.any()
            assert not sim.d_progress.any()
        if clock["t"] == TIP_AT:               # fault 2, once, mid-rollout
            tip_over(TIPPED_ENV, TIP_ROLL)
        clock["t"] += 1
        td.set("action", torch.tensor([[0.0, THROTTLE]] * sim.num_envs))
        return td

    # Simulate a periodic eval starting in the middle of a training episode.
    sim.episode_length_buf.fill_(sim.max_episode_length - 1)
    sim.episode_progress_m.fill_(123.0)
    sim.laps.fill_(3)
    path = str(tmp_path_factory.mktemp("smoke") / "eval.parquet")
    metrics = evaluate_policy(sim, actor, steps=STEPS, telemetry=path)
    return metrics, path


@pytest.fixture(scope="module")
def df(rollout) -> pd.DataFrame:
    """The parquet the rollout wrote, as a DataFrame."""
    return pd.read_parquet(rollout[1])


def test_parquet_carries_the_whole_v3_schema(rollout, df):
    """Every column lands, in order, and the file states its schema version."""
    _, path = rollout
    assert list(df.columns) == list(COLUMNS)
    meta = pq.read_metadata(path).metadata
    assert meta[SCHEMA_KEY.encode()].decode() == SCHEMA_VERSION
    assert len(df) == STEPS * 2
    assert set(df["term_reason"].unique()) <= set(TERM_REASONS)


def test_forced_stall_is_flagged_from_the_hold_window_on(df):
    """The dead-drivetrain env stalls; the launch transient does not flag."""
    stuck = df[df["env"] == FAULTY_ENV].sort_values("step")
    assert stuck["cmd_speed"].iloc[0] == pytest.approx(CMD_SPEED, abs=1e-3)
    assert stuck["cmd_speed"].min() > STALL_CMD_EPS          # told to move
    assert stuck["speed_v"].abs().max() < STALL_SPEED_EPS    # never moved
    first = stuck[stuck["stall"]]["step"].min()
    assert first == STALL_HOLD_STEPS - 1
    assert not stuck[stuck["step"] < first]["stall"].any()
    assert stuck[stuck["step"] >= first]["stall"].all()


def test_a_driving_env_never_flags_a_stall(df):
    """The healthy env moves, so its stall flag stays false everywhere."""
    driving = df[df["env"] == TIPPED_ENV]
    assert not driving["stall"].any()
    assert driving["speed_v"].abs().max() > STALL_SPEED_EPS


def test_forced_tip_is_recorded_as_a_flip(df):
    """The tipped step carries the lean, the up-axis, and term_reason=flipped."""
    tipped = df[(df["env"] == TIPPED_ENV) & df["flipped"].astype(bool)]
    assert len(tipped) == 1
    row = tipped.iloc[0]
    assert int(row["step"]) == TIP_AT
    assert bool(row["done"])
    assert abs(float(row["roll"])) > 1.2                     # ~110 deg forced
    assert float(row["up_z"]) < 0.3                          # rules.is_flipped
    assert row["term_reason"] == "flipped"
    # the merged back-compat flag and the geometry-only flag disagree here,
    # which is exactly the decomposition v3 adds: it left no road
    assert bool(row["off_track"]) and not bool(row["off_track_raw"])


def test_stall_is_a_diagnostic_and_the_termination_is_the_timeout(df):
    """A stalled car is never halted by the sim, so its episodes end timeout."""
    agg = episode_agg(df)
    stuck = agg[agg["env"] == FAULTY_ENV]
    assert (stuck["term_reason"] == "timeout").all()
    assert (stuck["stall_steps"] > 0).all()
    tipped = agg[(agg["env"] == TIPPED_ENV) & (agg["episode"] == 0)].iloc[0]
    assert tipped["term_reason"] == "flipped"
    assert tipped["steps"] == TIP_AT + 1


def test_no_done_row_carries_the_respawn_state(df):
    """The census bug: a done row must not read as the zeroed, upright respawn."""
    done = df[df["done"].astype(bool)]
    assert len(done) >= 3
    # speed/steer/throttle were all exactly 0 on every done row before schema 3
    zeros = (done[["speed", "steer", "throttle"]].abs() < 1e-9).all(axis=1)
    assert not zeros.any()
    assert (done["is_terminal"].astype(bool) == done["done"].astype(bool)).all()


def test_terminal_row_is_not_the_next_spawn(df):
    """The tipped row shows the state that ended the episode; the next row respawns."""
    tip = df[(df["env"] == TIPPED_ENV) & df["done"].astype(bool)].iloc[0]
    prev = df[(df["env"] == TIPPED_ENV) & (df["step"] == tip["step"] - 1)].iloc[0]
    nxt = df[(df["env"] == TIPPED_ENV) & (df["step"] == tip["step"] + 1)].iloc[0]
    assert abs(float(tip["roll"])) > 1.2           # on its side
    assert abs(float(nxt["roll"])) < 0.2           # respawned upright
    # the done row sits with the live rows, not with the spawn: before the
    # pre-reset capture it WAS the next spawn, so this distance was exactly 0
    def _gap(a, b):
        return math.hypot(float(a["x"]) - float(b["x"]),
                          float(a["y"]) - float(b["y"]))
    assert _gap(tip, nxt) > 0.05
    assert _gap(tip, prev) < _gap(tip, nxt)


def test_metrics_carry_the_per_episode_reasons(rollout):
    """The eval record attributes every episode without opening the parquet."""
    metrics, _ = rollout
    keys = [f"term_{name}" for name in TERM_REASONS]
    assert all(k in metrics for k in keys)
    assert sum(metrics[k] for k in keys) == metrics["episodes"]
    assert metrics["term_flipped"] >= 1
    assert metrics["term_timeout"] >= 1
    assert metrics["term_flipped"] == metrics["flips"]
    assert metrics["term_none"] == 0


def test_reason_counts_from_the_frame_match_the_metrics(rollout, df):
    """term_reason_counts over the parquet agrees with the metric counters."""
    metrics, _ = rollout
    assert metrics["episodes"] == 2
    first = term_reason_counts(df[df["episode"] == 0])
    assert first == {name: metrics[f"term_{name}"] for name in TERM_REASONS}
    counts = term_reason_counts(df)
    # the window can end mid-episode: that censored tail is not an episode, so
    # the frame can hold one more `none` than the metrics counted
    for name in TERM_REASONS:
        assert counts[name] >= metrics[f"term_{name}"]
    assert counts["flipped"] == metrics["term_flipped"]
    assert sum(counts.values()) == len(
        df.groupby(["track", "env", "episode"], observed=True))
    assert np.isfinite(df[["roll", "pitch", "up_z", "speed_v", "speed_lat",
                           "cmd_speed"]].to_numpy(dtype=float)).all()
