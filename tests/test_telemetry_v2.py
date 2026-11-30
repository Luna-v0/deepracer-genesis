"""Schema-v2 telemetry capture: the new physics/teacher/state channels.

Closes the audit's blocker (reports/2026-11-18 §2): the per-track teacher-forced
MSE needed ``v_lateral``/``yaw_rate``/``dir_sign``/``heading_err`` plus the
teacher mean action and the full proprio ``state`` vector, none of which the v1
recorder stored. These tests pin the recorder's v2 behaviour on tiny CPU-only
env *doubles* (the same SimpleNamespace pattern as ``test_run_artifacts``), so
they need no Genesis sim or GPU. They check capture wiring and shape/sign — the
physics sign convention itself is the env's, tested where it is defined.
"""

import math

import numpy as np
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from types import SimpleNamespace

from deepracer_genesis.analysis.telemetry import (
    COLUMNS, TelemetryRecorder, _attr_slice,
)


def _v2_env(n=6, *, with_v2=True, d_state=28):
    """A fake env whose env-i tensor values are all ``float(i)``.

    Args:
        n: Parallel envs.
        with_v2: When False the v2 physics attrs are absent (tests the
            ``getattr`` fallback path a partial env double exercises).
        d_state: Width of the proprio ``state`` vector (28 for ClassicFeatures).

    Returns:
        A SimpleNamespace shaped like what ``TelemetryRecorder`` reads.
    """
    ar = torch.arange(n, dtype=torch.float32)
    track = SimpleNamespace(
        variant_idx=torch.tensor(([0] * 3 + [1] * 3)[:n]),
        names=["a", "b"], variant_offset=torch.zeros(2, 2),
        total_len_env=10.0 + ar)
    env = SimpleNamespace(
        num_envs=n, dt=0.02, track=track,
        base_pos=torch.stack([ar, ar, ar], 1), yaw=ar,
        actions=torch.stack([ar * 0.1, ar * 0.5], 1),
        signals={"v_forward": ar},
        progress_m=ar, lateral=ar, half_width=ar)
    if with_v2:
        # body-frame sideslip, yaw rate, the +/-1 spawn direction, and a wrapped
        # heading error with a deliberate sign mix so sign capture is exercised.
        env.v_lateral = torch.tensor(
            [0.1, -0.2, 0.3, -0.4, 0.5, -0.6][:n])
        env.yaw_rate = torch.tensor([0.01, -0.02, 0.03, -0.04, 0.05, -0.06][:n])
        env.dir_sign = torch.tensor([1.0, 1.0, -1.0, 1.0, -1.0, -1.0][:n])
        env.heading_err = torch.tensor(
            [math.pi, -0.1, 0.2, -math.pi, 0.0, 0.3][:n])
    return env


def _run_step(rec, n, *, teacher=True, state=True, d_state=28):
    """Record one step with the given captures and return the frame dict."""
    ar = torch.arange(n, dtype=torch.float32)
    ta = torch.stack([ar * 0.2 + 0.5, ar * 0.3 - 0.1], 1) if teacher else None
    st = (torch.arange(n * d_state, dtype=torch.float32)
          .reshape(n, d_state) if state else None)
    rec.step(ar, torch.zeros(n, dtype=torch.bool),
             torch.zeros(n, dtype=torch.bool), ar,
             teacher_actions=ta, state=st)
    return rec._frames[-1], (ta if teacher else None), (st if state else None)


def test_v2_columns_appended_after_v1_order():
    """Schema v2 keeps the 19 v1 columns in place and appends the new terms."""
    v1 = ("step", "env", "episode", "track", "x", "y", "yaw", "steer",
          "throttle", "speed", "reward", "progress_delta", "progress_m",
          "lateral", "half_width", "off_track", "done", "track_len", "dt")
    assert COLUMNS[:19] == v1
    assert COLUMNS[19:26] == ("v_lateral", "yaw_rate", "dir_sign", "heading_err",
                              "teacher_steer", "teacher_throttle", "state28")


def test_v2_physics_terms_populated_with_signs():
    """v_lateral/yaw_rate/dir_sign/heading_err copy the env values, signs kept."""
    env = _v2_env()
    rec = TelemetryRecorder(env)
    frame, _, _ = _run_step(rec, 6)
    np.testing.assert_allclose(frame["v_lateral"], env.v_lateral.numpy())
    np.testing.assert_allclose(frame["yaw_rate"], env.yaw_rate.numpy())
    np.testing.assert_allclose(frame["dir_sign"], env.dir_sign.numpy())
    np.testing.assert_allclose(frame["heading_err"], env.heading_err.numpy())
    # a +/-1 spawn sign must survive capture (not |dir_sign|, not wrapped)
    assert set(frame["dir_sign"].tolist()) == {-1.0, 1.0}
    for col in ("v_lateral", "yaw_rate", "dir_sign", "heading_err"):
        assert frame[col].shape == (6,)


def test_v2_partial_env_records_zeros():
    """An env double WITHOUT the v2 attrs records 0.0, not a crash (getattr path)."""
    env = _v2_env(with_v2=False)
    rec = TelemetryRecorder(env)
    frame, _, _ = _run_step(rec, 6, teacher=False, state=False)
    for col in ("v_lateral", "yaw_rate", "dir_sign", "heading_err"):
        assert frame[col].shape == (6,)
        assert np.allclose(frame[col], 0.0)
    # teacher absent -> zero label; state absent -> empty list rows
    assert np.allclose(frame["teacher_steer"], 0.0)
    assert np.allclose(frame["teacher_throttle"], 0.0)
    assert frame["state28"].shape == (6, 0)


def test_v2_teacher_action_and_state_capture():
    """teacher_steer/teacher_throttle split from teacher_actions[:,0/1]; state28 == state."""
    env = _v2_env()
    rec = TelemetryRecorder(env)
    frame, ta, st = _run_step(rec, 6, teacher=True, state=True, d_state=28)
    assert ta is not None and st is not None
    np.testing.assert_allclose(frame["teacher_steer"], ta[:, 0].numpy())
    np.testing.assert_allclose(frame["teacher_throttle"], ta[:, 1].numpy())
    assert frame["state28"].shape == (6, 28)
    np.testing.assert_allclose(frame["state28"], st.numpy())


def test_attr_slice_falls_back_to_zeros():
    """_attr_slice returns a tensor slice when present, zeros when absent."""
    env = _v2_env()
    i = torch.as_tensor([0, 2, 4])
    np.testing.assert_allclose(_attr_slice(env, "yaw_rate", i).numpy(),
                               env.yaw_rate[i].numpy())
    out = _attr_slice(_v2_env(with_v2=False), "v_lateral", i)
    assert out.shape == (3,) and torch.equal(out, torch.zeros(3))


def test_v2_flush_writes_state28_list_column(tmp_path):
    """flush round-trips every v2 column, with state28 a fixed-width list."""
    env = _v2_env()
    rec = TelemetryRecorder(env)
    _run_step(rec, 6, teacher=True, state=True, d_state=28)
    _run_step(rec, 6, teacher=True, state=True, d_state=28)
    path = rec.flush(str(tmp_path / "t.parquet"))
    table = pq.read_table(path)
    assert table.schema.names == list(COLUMNS)
    assert table.num_rows == 2 * 6
    field = table.schema.field("state28")
    assert pa.types.is_list(field.type) or pa.types.is_large_list(field.type)
    assert pa.types.is_float32(field.type.value_type)
    state_col = table.column("state28").to_pylist()
    assert all(len(r) == 28 for r in state_col)
    # dir_sign survived the parquet hop with its signs
    dir_sign = np.asarray(table.column("dir_sign").to_pylist())
    assert set(dir_sign.tolist()) == {-1.0, 1.0}
