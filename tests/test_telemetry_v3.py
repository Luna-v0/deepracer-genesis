"""Schema-v3 telemetry: the halt-explanation block and its classifiers.

Pins the three things a halt marker on a dashboard needs: the decomposed exit
predicates (``off_track_raw``/``flipped`` + ``term_reason``), the orientation
and speed channels that make a tip or a stall observable, and a reader that
still opens a pre-v3 parquet. Runs on tiny CPU env doubles (the
``test_telemetry_v2`` pattern), so no Genesis sim or GPU is involved; the
end-to-end rollout is ``test_eval_term_reason_smoke``.
"""

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from deepracer_genesis.analysis.telemetry import (
    COLUMNS,
    SCHEMA_KEY,
    SCHEMA_VERSION,
    STALL_HOLD_STEPS,
    STALL_THRESHOLDS,
    TERM_FLIPPED,
    TERM_NAN,
    TERM_NONE,
    TERM_OFF_TRACK,
    TERM_REASONS,
    TERM_TIMEOUT,
    V1_COLUMNS,
    V2_COLUMNS,
    V3_COLUMNS,
    TelemetryRecorder,
    commanded_speed,
    episode_agg,
    episode_ends,
    load_telemetry,
    roll_pitch,
    schema_of,
    stall_flags,
    term_codes,
    term_labels,
    term_reason_counts,
    with_v3_columns,
)


def _quat(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> list[float]:
    """A wxyz quaternion for one ZYX (yaw-pitch-roll) body orientation.

    Args:
        roll: Rotation about the body x axis, radians (positive leans right).
        pitch: Rotation about the body y axis, radians (positive nose up).
        yaw: Rotation about the world z axis, radians.

    Returns:
        The four quaternion components, w first.
    """
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cy * cr * cp + sy * sr * sp,
            cy * sr * cp - sy * cr * sp,
            cy * cr * sp + sy * sr * cp,
            sy * cr * cp - cy * sr * sp]


def _v3_env(n=4, *, quats=None, ang=None, with_v3=True, throttle=0.5):
    """A fake env carrying everything the v3 recorder reads.

    Args:
        n: Parallel envs.
        quats: ``(n, 4)`` base-link orientations; level cars when None.
        ang: ``(n, 3)`` base-link angular velocities; zeros when None.
        with_v3: When False the v3 attributes are absent, exercising the
            defensive fallbacks a partial env double takes.
        throttle: Commanded throttle channel of ``applied_actions``.

    Returns:
        A SimpleNamespace shaped like what ``TelemetryRecorder`` reads.
    """
    ar = torch.arange(n, dtype=torch.float32)
    track = SimpleNamespace(
        variant_idx=torch.zeros(n, dtype=torch.long),
        names=["a"], variant_offset=torch.zeros(1, 2),
        total_len_env=10.0 + ar)
    env = SimpleNamespace(
        num_envs=n, dt=0.02, track=track,
        base_pos=torch.stack([ar, ar, ar], 1), yaw=torch.zeros(n),
        actions=torch.stack([torch.zeros(n), torch.full((n,), throttle)], 1),
        signals={"v_forward": torch.full((n,), 2.0)},
        progress_m=ar, lateral=torch.zeros(n), half_width=torch.full((n,), 0.3),
        v_forward=torch.full((n,), 2.0), v_lateral=torch.zeros(n),
        yaw_rate=torch.zeros(n), dir_sign=torch.ones(n),
        heading_err=torch.zeros(n),
        cfg={"action": {"min_speed": 0.1, "max_speed": 4.0,
                        "max_steering_deg": 30.0}})
    env.applied_actions = env.actions
    if with_v3:
        env.base_quat = (torch.tensor(quats, dtype=torch.float32) if quats is not None
                         else torch.tensor([_quat() for _ in range(n)]))
        env.ang_vel = (torch.tensor(ang, dtype=torch.float32) if ang is not None
                       else torch.zeros(n, 3))
        env.up_z = torch.ones(n)
        env.action_latency_steps = torch.zeros(n)
        env.offtrack_buf = torch.zeros(n, dtype=torch.bool)
        env.flipped_buf = torch.zeros(n, dtype=torch.bool)
        env.time_out_buf = torch.zeros(n, dtype=torch.bool)
        env.nonfinite_buf = torch.zeros(n, dtype=torch.bool)
    return env


def _snapshot(env, **over) -> dict:
    """A ``step_info``-shaped pre-reset snapshot of the env's own state."""
    snap = {
        "offtrack": env.offtrack_buf, "flipped": env.flipped_buf,
        "time_out": env.time_out_buf, "nonfinite": env.nonfinite_buf,
        "base_quat": env.base_quat, "ang_vel": env.ang_vel,
        "yaw_rate": env.yaw_rate, "v_forward": env.v_forward,
        "v_lateral": env.v_lateral,
    }
    snap.update(over)
    return snap


def _record(env, n, *, snapshot=None, off_track=None, done=None):
    """Record one step and return the frame dict the recorder captured."""
    rec = TelemetryRecorder(env)
    rec.step(torch.zeros(n),
             torch.zeros(n, dtype=torch.bool) if done is None else done,
             torch.zeros(n, dtype=torch.bool) if off_track is None else off_track,
             torch.zeros(n), snapshot=snapshot)
    return rec, rec._frames[-1]


# --------------------------------------------------------------------- schema
def test_v3_columns_append_after_v2_without_moving_anything():
    """v3 keeps the 19 v1 and the 7 v2 columns in place and appends its own."""
    assert COLUMNS[:19] == V1_COLUMNS
    assert COLUMNS[19:26] == V2_COLUMNS
    assert COLUMNS[26:] == V3_COLUMNS
    assert V3_COLUMNS == ("roll", "pitch", "up_z", "ang_vel_x", "ang_vel_y",
                          "ang_vel_z", "speed_v", "speed_lat", "cmd_speed",
                          "action_latency_steps", "off_track_raw", "flipped",
                          "stall", "term_reason", "is_terminal")
    assert len(set(COLUMNS)) == len(COLUMNS)


def test_term_reason_enum_is_the_documented_one():
    """The reason names and their priority codes stay a closed set."""
    assert TERM_REASONS == ("none", "nan", "flipped", "off_track", "timeout")
    assert (TERM_NONE, TERM_NAN, TERM_FLIPPED, TERM_OFF_TRACK,
            TERM_TIMEOUT) == (0, 1, 2, 3, 4)


# ---------------------------------------------------------------- classifiers
def test_stall_needs_the_hold_window_so_a_launch_is_not_a_stall():
    """A stopped-but-commanded car flags only from the hold-th step onward."""
    t = 60
    speed = np.zeros((t, 1))
    cmd = np.full((t, 1), 2.05)
    flags = stall_flags(speed, cmd)
    assert not flags[:STALL_HOLD_STEPS - 1].any()
    assert flags[STALL_HOLD_STEPS - 1:].all()


def test_stall_is_false_when_the_car_moves_or_was_told_to_stop():
    """Neither a driving car nor a deadband-stopped car counts as stalled."""
    t = 3 * STALL_HOLD_STEPS
    moving = stall_flags(np.full((t, 1), 1.5), np.full((t, 1), 2.05))
    assert not moving.any()
    told_to_stop = stall_flags(np.zeros((t, 1)), np.zeros((t, 1)))
    assert not told_to_stop.any()
    # an unknown command (no action map on the env) falls back to speed alone
    assert stall_flags(np.zeros((t, 1))).any()
    # a NaN command keeps the test closed, as any failed comparison does
    assert not stall_flags(np.zeros((t, 1)), np.full((t, 1), np.nan)).any()


def test_stall_runs_restart_after_the_car_moves_again():
    """A stall run that breaks needs a fresh hold window to flag again."""
    t = 4 * STALL_HOLD_STEPS
    speed = np.zeros((t, 1))
    speed[STALL_HOLD_STEPS:2 * STALL_HOLD_STEPS] = 2.0     # drives off again
    flags = stall_flags(speed, np.full((t, 1), 2.05))
    assert flags[STALL_HOLD_STEPS - 1:STALL_HOLD_STEPS].all()
    assert not flags[STALL_HOLD_STEPS:2 * STALL_HOLD_STEPS].any()
    assert flags[3 * STALL_HOLD_STEPS - 1:].all()


def test_term_codes_resolve_by_the_documented_priority():
    """nan beats flipped, flipped beats the geometric exit, that beats timeout."""
    off = np.array([[True, False, False, True, False]])
    flip = np.array([[False, True, False, True, False]])
    nan = np.array([[False, False, True, True, False]])
    to = np.array([[False, False, False, False, True]])
    codes = term_codes(off, flip, nan, to)
    assert codes.tolist() == [[TERM_OFF_TRACK, TERM_FLIPPED, TERM_NAN,
                               TERM_NAN, TERM_TIMEOUT]]
    assert term_labels(codes).tolist() == [
        ["off_track", "flipped", "nan", "nan", "timeout"]]
    assert term_codes(np.zeros((1, 2), bool), np.zeros((1, 2), bool)).tolist() == [
        [TERM_NONE, TERM_NONE]]


def test_term_codes_tolerate_missing_predicates():
    """A caller that cannot see the NaN guard or the cap still classifies."""
    off = np.array([[True, False]])
    codes = term_codes(off, np.array([[False, True]]))
    assert codes.tolist() == [[TERM_OFF_TRACK, TERM_FLIPPED]]


# --------------------------------------------------------------- orientation
def test_roll_pitch_match_the_quaternion_they_came_from():
    """A pure roll/pitch quaternion round-trips, with the documented signs."""
    q = torch.tensor([_quat(roll=0.6), _quat(roll=-0.6),
                      _quat(pitch=0.4), _quat(pitch=-0.4)])
    roll, pitch = roll_pitch(q)
    np.testing.assert_allclose(roll.numpy(), [0.6, -0.6, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pitch.numpy(), [0.0, 0.0, 0.4, -0.4], atol=1e-6)
    # up_z == cos(roll)*cos(pitch) == rules.up_z_from_quat on the same quat
    from deepracer_genesis.envs.rules import up_z_from_quat
    np.testing.assert_allclose((torch.cos(roll) * torch.cos(pitch)).numpy(),
                               up_z_from_quat(q).numpy(), atol=1e-6)


def test_recorder_captures_a_forced_roll_as_a_flip():
    """A car put on its side records the lean and the reason it ended."""
    n = 2
    env = _v3_env(n, quats=[_quat(roll=math.radians(100)), _quat()])
    env.flipped_buf = torch.tensor([True, False])
    snap = _snapshot(env)
    _, frame = _record(env, n, snapshot=snap)
    assert frame["roll"][0] == pytest.approx(math.radians(100), abs=1e-5)
    assert frame["up_z"][0] == pytest.approx(math.cos(math.radians(100)), abs=1e-5)
    assert frame["up_z"][0] < 0.3                    # rules.is_flipped's cutoff
    assert frame["flipped"].tolist() == [True, False]
    assert frame["roll"][1] == pytest.approx(0.0, abs=1e-6)
    codes = term_codes(frame["off_track_raw"], frame["flipped"])
    assert term_labels(codes).tolist() == ["flipped", "none"]


def test_recorder_reads_the_terminal_step_from_the_snapshot():
    """The row that ended the episode carries THAT step's state, not the respawn."""
    n = 1
    env = _v3_env(n, quats=[_quat(roll=math.radians(100))])
    env.flipped_buf = torch.tensor([True])
    # the terminal state the env snapshotted before it respawned
    snap = _snapshot(env, base_quat=torch.tensor([_quat(roll=math.radians(100))]),
                     v_forward=torch.tensor([3.5]), yaw=torch.tensor([1.0]),
                     base_pos=torch.tensor([[4.0, 5.0, 0.03]]),
                     lateral=torch.tensor([0.25]),
                     applied_actions=torch.tensor([[0.3, 0.8]]))
    env.base_quat = torch.tensor([_quat()])           # the respawn pose
    env.v_forward = torch.tensor([0.0])               # respawn: stopped
    env.flipped_buf = torch.tensor([False])           # respawn: upright
    env.actions = torch.zeros(n, 2)                   # respawn: zeroed command
    env.applied_actions = env.actions
    env.yaw = torch.zeros(n)
    env.base_pos = torch.zeros(n, 3)
    env.lateral = torch.zeros(n)
    _, frame = _record(env, n, snapshot=snap,
                       done=torch.tensor([True]),
                       off_track=torch.tensor([True]))
    # physics
    assert frame["roll"][0] == pytest.approx(math.radians(100), abs=1e-5)
    assert frame["flipped"].tolist() == [True]
    # pose, speed and command too: the census bug was these three
    assert frame["x"][0] == pytest.approx(4.0)
    assert frame["y"][0] == pytest.approx(5.0)
    assert frame["yaw"][0] == pytest.approx(1.0)
    assert frame["speed"][0] == pytest.approx(3.5)
    assert frame["speed_v"][0] == pytest.approx(3.5)
    assert frame["steer"][0] == pytest.approx(0.3)
    assert frame["throttle"][0] == pytest.approx(0.8)
    assert frame["lateral"][0] == pytest.approx(0.25)
    assert frame["is_terminal"].tolist() == [True]
    # the merged v1 flag stays as passed; the v3 columns decompose it
    assert frame["off_track"].tolist() == [True]
    assert frame["off_track_raw"].tolist() == [False]


def test_recorder_splits_the_merged_off_track_flag():
    """off_track_raw keeps the geometry exit, flipped keeps the tip-over."""
    n = 3
    env = _v3_env(n)
    env.offtrack_buf = torch.tensor([True, False, False])
    env.flipped_buf = torch.tensor([False, True, False])
    snap = _snapshot(env)
    _, frame = _record(env, n, snapshot=snap,
                       off_track=torch.tensor([True, True, False]))
    assert frame["off_track"].tolist() == [True, True, False]
    assert frame["off_track_raw"].tolist() == [True, False, False]
    assert frame["flipped"].tolist() == [False, True, False]
    assert term_labels(term_codes(frame["off_track_raw"],
                                  frame["flipped"])).tolist() == [
        "off_track", "flipped", "none"]


def test_recorder_without_v3_attributes_records_benign_defaults():
    """A partial env double still records: zeros, no flip, no crash."""
    n = 2
    env = _v3_env(n, with_v3=False)
    _, frame = _record(env, n, off_track=torch.tensor([True, False]))
    for col in ("roll", "pitch", "ang_vel_x", "ang_vel_y", "ang_vel_z"):
        assert np.allclose(frame[col], 0.0)
    assert np.allclose(frame["up_z"], 1.0)
    assert frame["flipped"].tolist() == [False, False]
    # no snapshot and no flip predicate: the merged flag is all we can report
    assert frame["off_track_raw"].tolist() == [True, False]


def test_commanded_speed_uses_the_env_action_map():
    """cmd_speed is the throttle mapped through mdp.map_command, not a copy."""
    env = _v3_env(2, throttle=0.5)
    cmd = commanded_speed(env, env.applied_actions)
    assert cmd is not None
    # 0.1 + (0.5 + 1) / 2 * (4.0 - 0.1) with the double's action caps
    np.testing.assert_allclose(cmd.numpy(), [3.025, 3.025], atol=1e-5)
    bare = SimpleNamespace(num_envs=2)
    assert commanded_speed(bare) is None


# --------------------------------------------------------------------- flush
def test_flush_writes_the_schema_version_and_thresholds(tmp_path):
    """The parquet states its schema and the stall rule it was written under."""
    n = 2
    env = _v3_env(n)
    rec = TelemetryRecorder(env)
    for _ in range(3):
        rec.step(torch.zeros(n), torch.zeros(n, dtype=torch.bool),
                 torch.zeros(n, dtype=torch.bool), torch.zeros(n),
                 snapshot=_snapshot(env))
    path = rec.flush(str(tmp_path / "t.parquet"))
    meta = pq.read_metadata(path).metadata
    assert meta[SCHEMA_KEY.encode()].decode() == SCHEMA_VERSION == "3"
    for key, value in STALL_THRESHOLDS.items():
        assert float(meta[key.encode()].decode()) == value
    table = pq.read_table(path)
    assert table.schema.names == list(COLUMNS)
    assert table.num_rows == 3 * n
    df = pd.read_parquet(path)
    assert set(df["term_reason"].unique()) == {"none"}
    assert not df["stall"].any()
    assert schema_of(path) == "3"
    assert load_telemetry(path).attrs["telemetry_schema"] == "3"


def test_flush_marks_a_stalled_rollout(tmp_path):
    """A car that never moves under a drive command is flagged as stalled."""
    n = 1
    env = _v3_env(n, throttle=0.5)
    env.v_forward = torch.zeros(n)
    env.signals = {"v_forward": torch.zeros(n)}
    rec = TelemetryRecorder(env)
    for _ in range(STALL_HOLD_STEPS + 3):
        rec.step(torch.zeros(n), torch.zeros(n, dtype=torch.bool),
                 torch.zeros(n, dtype=torch.bool), torch.zeros(n),
                 snapshot=_snapshot(env))
    df = pd.read_parquet(rec.flush(str(tmp_path / "stall.parquet")))
    assert df["cmd_speed"].iloc[0] == pytest.approx(3.025, abs=1e-4)
    assert not df["stall"].iloc[:STALL_HOLD_STEPS - 1].any()
    assert df["stall"].iloc[STALL_HOLD_STEPS - 1:].all()
    assert set(df["term_reason"]) == {"none"}       # a stall never terminates
    assert episode_agg(df)["stall_steps"].iloc[0] == 4


def test_flush_resolves_a_terminal_reason_per_step(tmp_path):
    """Timeout, exit and flip episodes each carry their own term_reason."""
    n = 3
    env = _v3_env(n)
    rec = TelemetryRecorder(env)
    for step in range(2):
        last = step == 1
        snap = _snapshot(
            env,
            offtrack=torch.tensor([last, False, False]),
            flipped=torch.tensor([False, last, False]),
            time_out=torch.tensor([False, False, last]))
        rec.step(torch.zeros(n), torch.full((n,), last, dtype=torch.bool),
                 torch.tensor([last, last, False]), torch.zeros(n), snapshot=snap)
    df = pd.read_parquet(rec.flush(str(tmp_path / "term.parquet")))
    assert df["term_reason"].tolist() == ["none"] * 3 + ["off_track", "flipped",
                                                         "timeout"]
    agg = episode_agg(df)
    assert sorted(agg["term_reason"]) == ["flipped", "off_track", "timeout"]
    assert term_reason_counts(df) == {"none": 0, "nan": 0, "flipped": 1,
                                      "off_track": 1, "timeout": 1}


# --------------------------------------------------------------- old parquets
def _write_v1_parquet(path) -> str:
    """A 19-column v1 telemetry file, the schema every archived run carries."""
    rows = []
    for t in range(4):
        rows.append({"step": t, "env": 0, "episode": 0, "track": "reinvent_base",
                     "x": float(t), "y": 0.0, "yaw": 0.0, "steer": 0.0,
                     "throttle": 0.5, "speed": 2.0, "reward": 1.0,
                     "progress_delta": 0.05, "progress_m": 0.05 * t,
                     "lateral": 0.0, "half_width": 0.3,
                     "off_track": t == 3, "done": t == 3,
                     "track_len": 10.0, "dt": 0.02})
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)[list(V1_COLUMNS)],
                                        preserve_index=False), path)
    return str(path)


def test_old_parquet_still_loads_and_aggregates(tmp_path):
    """A v1 file reads, aggregates and reports its schema without the v3 block."""
    path = _write_v1_parquet(tmp_path / "old.parquet")
    assert schema_of(path) == "1"
    df = load_telemetry(path)
    assert df.attrs["telemetry_schema"] == "1"
    assert "roll" not in df.columns and "term_reason" not in df.columns
    agg = episode_agg(df)                        # no v3 columns, no v3 keys
    assert "term_reason" not in agg.columns
    assert agg["steps"].iloc[0] == 4
    assert term_reason_counts(df) == {}


def test_with_v3_columns_fills_what_an_old_file_lacks(tmp_path):
    """The reader fills the missing block: NaN, False, and 'unrecorded'."""
    df = load_telemetry(_write_v1_parquet(tmp_path / "old.parquet"))
    out = with_v3_columns(df)
    for col in ("roll", "pitch", "up_z", "ang_vel_x", "ang_vel_y", "ang_vel_z",
                "speed_v", "speed_lat", "cmd_speed", "action_latency_steps",
                "off_track_raw"):
        assert out[col].isna().all()
    assert not out["flipped"].any() and not out["stall"].any()
    assert set(out["term_reason"]) == {"unrecorded"}
    assert list(out[list(V1_COLUMNS)].itertuples(index=False, name=None)) == \
        list(df[list(V1_COLUMNS)].itertuples(index=False, name=None))


def test_analysis_readers_survive_an_old_parquet(tmp_path):
    """trackplots and tbdash read a v1 frame exactly as they always did."""
    from deepracer_genesis.analysis import trackplots
    from deepracer_genesis.analysis.tbdash import _coerce_frames

    path = _write_v1_parquet(tmp_path / "old.parquet")
    df = load_telemetry(path)
    assert _coerce_frames(path, "reinvent_base") is not None
    assert _coerce_frames(df, "reinvent_base") is not None
    pts = trackplots._crash_positions(df)
    assert len(pts) == 1                        # the off-track row's prior pose
    agg = episode_agg(with_v3_columns(df))      # uniform access still works
    assert set(agg["term_reason"]) == {"unrecorded"}


# ------------------------------------------------------------- episode ends
def _ends_frame(*, rows_after_terminal: bool = False) -> pd.DataFrame:
    """Three episodes: one exits, one is capped, one is censored by the window."""
    rows = []
    for step in range(3):                      # episode 0: drives, then exits
        rows.append({"step": step, "env": 0, "episode": 0, "x": 1.0 + step,
                     "y": 2.0, "done": step == 2, "off_track": step == 2,
                     "term_reason": "off_track" if step == 2 else "none"})
    for step in range(2):                      # episode 1: drives, then times out
        rows.append({"step": 3 + step, "env": 0, "episode": 1, "x": 10.0 + step,
                     "y": 20.0, "done": step == 1, "off_track": False,
                     "term_reason": "timeout" if step == 1 else "none"})
    for step in range(4):                      # episode 2: the window cuts it off
        rows.append({"step": 5 + step, "env": 0, "episode": 2, "x": 50.0,
                     "y": 60.0, "done": False, "off_track": False,
                     "term_reason": "none"})
    if rows_after_terminal:                    # a concatenated/stale-id frame
        rows.append({"step": 3, "env": 0, "episode": 0, "x": 77.0, "y": 77.0,
                     "done": False, "off_track": False, "term_reason": "none"})
    return pd.DataFrame(rows)


def test_episode_ends_skips_censored_tails_and_keeps_the_pose_before_terminal():
    """Only ended episodes are marked, on their last live row — never the spawn."""
    ends = episode_ends(_ends_frame())
    assert list(ends["episode"]) == [0, 1]
    assert list(ends["term_reason"]) == ["off_track", "timeout"]
    assert list(ends["term_category"]) == ["exit", "timeout"]
    assert list(ends["x"]) == [2.0, 10.0]      # one row before each terminal row


def test_episode_ends_ignores_rows_after_the_terminal_row():
    """A stale episode id must not drag the marker onto the next episode."""
    ends = episode_ends(_ends_frame(rows_after_terminal=True))
    assert list(ends["x"]) == [2.0, 10.0]


def test_episode_ends_infers_a_pre_v3_exit_and_reports_the_rest_as_unknown():
    """Without a reason column the old merged flag still splits exits."""
    df = _ends_frame().drop(columns=["term_reason"])
    ends = episode_ends(df)
    assert list(ends["term_reason"]) == ["off_track", "unrecorded"]
    assert list(ends["term_category"]) == ["exit", "unknown"]


def test_episode_ends_is_empty_when_no_episode_ended():
    """A fully censored window yields no ends, with the columns still present."""
    df = _ends_frame()
    ends = episode_ends(df[df["episode"] == 2])
    assert len(ends) == 0
    assert {"term_reason", "term_category"} <= set(ends.columns)
