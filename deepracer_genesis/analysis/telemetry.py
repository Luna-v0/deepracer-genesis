"""Per-step trajectory telemetry: the SIM_TRACE-equivalent log.

The community ``deepracer-utils`` analysis stack is built on one artifact —
a per-step, per-episode DataFrame of poses, actions, and rewards. This
simulator never persisted it (positions live only as GPU tensors); the
:class:`TelemetryRecorder` captures it during eval rollouts and flushes to
parquet inside the run directory. Column names follow the deepracer-utils
vocabulary where the concepts overlap, so anyone fluent in the community
notebooks is at home.

Positions are stored TRACK-LOCAL (the Part O tile offset of each env's
variant is subtracted at capture), because analysis wants the track frame —
world coordinates are meaningless across zoo tiles.

Schema versions (``telemetry_schema`` in the parquet key-value metadata)
-----------------------------------------------------------------------
``"1"``
    The 19 shipped columns: pose, action, reward, progress, the merged
    ``off_track`` flag, ``done``, and the per-env statics.
``"2"``
    The physics/teacher/state block: ``v_lateral``, ``yaw_rate``, ``dir_sign``,
    ``heading_err``, ``teacher_steer``, ``teacher_throttle``, ``state28``.
``"3"``
    The halt-explanation block, so a halt marker on a dashboard can be
    attributed instead of guessed: body ``roll``/``pitch``/``up_z``, the three
    ``ang_vel_*`` components, forward vs lateral vs COMMANDED speed
    (``speed_v``/``speed_lat``/``cmd_speed``), ``action_latency_steps``, the
    decomposed exit flags (``off_track_raw`` geometry only and ``flipped`` the
    env's own predicate, with ``off_track`` kept as their OR for back-compat),
    the ``stall`` diagnostic, and the per-step ``term_reason``.
    :func:`load_telemetry` reads every version; :func:`with_v3_columns` fills
    what an older file lacks so analysis code can index uniformly.

Row invariant (schema 3)
-----------------------
**Every row carries its own step's state — including the step that ended an
episode.** The env respawns done rows inside ``step()`` before it returns, so
the live attributes on which earlier schemas read pose/speed/command describe
the NEXT episode (a flipped car reads upright, a moving car reads stopped, and
the pose teleports to the spawn point). Schema 3 therefore reads them from the
pre-reset ``step_info`` snapshot the env publishes, so the row with
``done=True`` (and its spelled-out twin ``is_terminal``) holds the terminal
state and the row after it is the next episode's first step. ``reward``/
``done``/``off_track``/``progress_delta`` always came from that snapshot;
schema 3 extends the same guarantee to the pose, the speeds and the command.

Pre-v3 files keep the old respawn-pose meaning, which is why
``trackplots._crash_positions`` still shifts an off-track row one step back
for them; on a v3 frame that shift is unnecessary and the helper skips it.
"""

from __future__ import annotations

import glob
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    import pandas as pd

#: parquet key holding the schema version this file was written under.
SCHEMA_KEY = "telemetry_schema"

#: schema version written by this module (see the module docstring).
SCHEMA_VERSION = "3"

#: the 19 columns every telemetry parquet has carried since v1.
V1_COLUMNS = ("step", "env", "episode", "track", "x", "y", "yaw", "steer",
              "throttle", "speed", "reward", "progress_delta", "progress_m",
              "lateral", "half_width", "off_track", "done", "track_len", "dt")

#: the v2 physics / teacher / state block.
V2_COLUMNS = ("v_lateral", "yaw_rate", "dir_sign", "heading_err",
              "teacher_steer", "teacher_throttle", "state28")

#: the v3 halt-explanation block.
V3_COLUMNS = ("roll", "pitch", "up_z", "ang_vel_x", "ang_vel_y", "ang_vel_z",
              "speed_v", "speed_lat", "cmd_speed", "action_latency_steps",
              "off_track_raw", "flipped", "stall", "term_reason", "is_terminal")

#: parquet column order: v1 order untouched, then v2, then the v3 terms.
#: ``state28`` is the full proprio ``state`` vector as a flat list column.
COLUMNS = V1_COLUMNS + V2_COLUMNS + V3_COLUMNS

#: The optional output-controller block. Written ONLY when the env carries a
#: controller (``env.control``): ``steer``/``throttle`` stay the applied
#: command, ``cmd_steer``/``cmd_throttle`` are what the policy chose, and the
#: rest are the loops' integral terms, outputs, saturation flags and the
#: deadband-compensation counter. Absent on a controller-free run, so those
#: files keep exactly the v3 column set they had.
CONTROL_COLUMNS = ("cmd_steer", "cmd_throttle", "pid_i_steer", "pid_i_speed",
                   "pid_u_steer", "pid_u_speed", "pid_v_ref", "pid_d_steer",
                   "pid_d_speed", "pid_ff_steer", "pid_sat_steer",
                   "pid_sat_speed", "pid_deadband", "pid_db_events")

#: ---------------------------------------------------------------------------
#: Stall thresholds — the ONE documented place they are defined. Every parquet
#: records them in its key-value metadata beside :data:`SCHEMA_KEY`, so a file
#: states the rule it was written under even after these move.
#:
#: ``stall`` is a DIAGNOSTIC, not a termination class: the env's reset
#: predicate is ``off_track | flipped | time_out`` only, so a stalled car is
#: never halted by the sim — it sits until its timeout. On the current env the
#: flag is expected to be rare; it exists so a car that stops moving while
#: commanded to move is visible instead of reading as a slow lap.
STALL_SPEED_EPS = 0.05    # m/s of |forward speed| below which the car is not
#                         # moving; strictly under MIN_SPEED (0.1), the slowest
#                         # speed any legal throttle commands, so a car that
#                         # tracks its command never flags
STALL_CMD_EPS = 0.05      # m/s of commanded speed above which the car was told
#                         # to move (the throttle-curve DR's deadband commands
#                         # a full stop, and a stopped car is then correct)
STALL_HOLD_STEPS = 25     # consecutive control steps both must hold: 0.5 s at
#                         # the 50 Hz default. Filters the launch transient
#                         # (legitimately at rest with throttle applied) and
#                         # the single respawn step of a terminated episode.

#: the thresholds as written into every parquet's metadata.
STALL_THRESHOLDS = {
    "stall_speed_eps": STALL_SPEED_EPS,
    "stall_cmd_eps": STALL_CMD_EPS,
    "stall_hold_steps": STALL_HOLD_STEPS,
}

#: Per-step termination reasons, in the priority order :func:`term_codes`
#: resolves them when several predicates fire on the same step. ``nan`` wins
#: because a non-finite state is the least recoverable and the least visible
#: cause, ``flipped`` next (a physical failure that also drags the car out of
#: the corridor), then the geometric exit, then the truncation. ``none`` is
#: every step that did not end an episode.
TERM_REASONS = ("none", "nan", "flipped", "off_track", "timeout")
TERM_NONE, TERM_NAN, TERM_FLIPPED, TERM_OFF_TRACK, TERM_TIMEOUT = range(5)

#: value :func:`with_v3_columns` writes into ``term_reason`` for a pre-v3 file,
#: distinct from ``none`` (recorded, nothing wrong) because the older schema
#: never recorded a reason at all.
TERM_UNRECORDED = "unrecorded"

#: how a reason reads on a chart: a failure that cut the episode short, the
#: episode-cap truncation, or — on a pre-v3 frame, or an episode the window
#: merely censored — not attributable.
TERM_CATEGORIES = {"off_track": "exit", "flipped": "exit", "nan": "exit",
                   "timeout": "timeout", "none": "unknown",
                   TERM_UNRECORDED: "unknown"}


def telemetry_env_ids(num_envs: int, k: int | None) -> tuple[int, ...]:
    """Evenly spaced env ids to record, so every track block stays sampled.

    Args:
        num_envs: Envs in the sim.
        k: Envs to keep; None (or ``k >= num_envs``) keeps all.

    Returns:
        Sorted, unique env ids.
    """
    if k is None or k >= num_envs:
        return tuple(range(num_envs))
    return tuple(int(i) for i in np.unique(
        np.linspace(0, num_envs - 1, k).round().astype(np.int64)))


def _np(t: torch.Tensor) -> np.ndarray:
    """One captured tensor's GPU→CPU hop.

    Args:
        t: Any per-env tensor read off the live env.

    Returns:
        The detached numpy copy.
    """
    return t.detach().cpu().numpy()


def _attr_slice(env, name: str, i: torch.Tensor) -> torch.Tensor:
    """Slice ``getattr(env, name)[i]`` for the schema-v2 physics terms.

    Returns zeros ``(len(i),)`` when the env does not carry ``name`` (an
    older / partial env double), so the recorder never crashes on a missing
    per-step physics quantity (``v_lateral``/``yaw_rate``/``dir_sign``/
    ``heading_err``).

    Args:
        env: The sim the recorder reads tensors off.
        name: Attribute name to read.
        i: ``(n,)`` env index tensor selecting the recorded subset.

    Returns:
        ``(n,)`` slice of the env attribute, or zeros when absent.
    """
    attr = getattr(env, name, None)
    if attr is None:
        return torch.zeros(len(i), device=i.device, dtype=torch.float32)
    return attr[i]


def _snap_slice(snapshot: dict | None, env, name: str, i: torch.Tensor) -> torch.Tensor:
    """Slice one ``(N,)`` quantity, preferring the pre-reset ``step_info`` value.

    Falls back to the live env attribute when the caller passed no snapshot (a
    bare env double, or an eval site predating the v3 recorder), and to zeros
    when neither carries the name.

    Args:
        snapshot: ``env.step_info`` of the step being recorded, or None.
        env: The sim the recorder reads tensors off.
        name: Quantity name, shared by ``step_info`` and the env attribute.
        i: ``(n,)`` env index tensor selecting the recorded subset.

    Returns:
        ``(n,)`` slice of the quantity.
    """
    t = None if snapshot is None else snapshot.get(name)
    if t is None:
        return _attr_slice(env, name, i)
    return t[i]


def _snap_vec(snapshot: dict | None, env, name: str, i: torch.Tensor,
              dim: int) -> torch.Tensor:
    """Slice one ``(N, dim)`` quantity the way :func:`_snap_slice` does.

    Args:
        snapshot: ``env.step_info`` of the step being recorded, or None.
        env: The sim the recorder reads tensors off.
        name: Quantity name, shared by ``step_info`` and the env attribute.
        i: ``(n,)`` env index tensor selecting the recorded subset.
        dim: Width of the quantity (4 for a wxyz quaternion, 3 for a rate).

    Returns:
        ``(n, dim)`` slice, or zeros when the quantity is absent.
    """
    t = None if snapshot is None else snapshot.get(name)
    if t is None:
        t = getattr(env, name, None)
    if t is None:
        return torch.zeros(len(i), dim, device=i.device, dtype=torch.float32)
    return t[i]


def _bool_pred(snap_val, env_val, i: torch.Tensor, n: int) -> np.ndarray | None:
    """Capture one boolean predicate from the snapshot, else the env, else None.

    Args:
        snap_val: The ``step_info`` entry for this step, or None.
        env_val: The live env buffer of the same predicate, or None.
        i: ``(n,)`` env index tensor selecting the recorded subset.
        n: Number of recorded envs.

    Returns:
        ``(n,)`` booleans, or None when neither source carries the predicate.
    """
    t = snap_val if snap_val is not None else env_val
    if t is None:
        return None
    return np.asarray(_np(t[i])).astype(bool).reshape(-1)[:n]


def roll_pitch(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Body roll and pitch (radians) of the base link from its wxyz quaternion.

    Delegates to :func:`deepracer_genesis.envs.rules.roll_pitch_from_quat`, the
    same ZYX split the env's ``yaw`` comes from: the body frame is x forward,
    y left, z up, so a positive roll leans the car RIGHT (right side down) and
    a positive pitch raises the nose.

    Args:
        quat: ``(..., 4)`` orientation quaternions in wxyz order.

    Returns:
        ``(roll, pitch)``, each shaped like ``quat`` minus its last axis, in
        radians.
    """
    from ..envs.rules import roll_pitch_from_quat

    return roll_pitch_from_quat(quat)


def commanded_speed(env, applied: torch.Tensor | None = None) -> torch.Tensor | None:
    """Forward speed (m/s) the applied throttle commands, via the env's own map.

    Reads :func:`deepracer_genesis.envs.mdp.map_command`, so the throttle-curve
    DR (``throttle_scale`` / ``throttle_deadband``, whose deadband commands a
    full stop) is honoured instead of re-derived here.

    Args:
        env: The live env; needs ``cfg["action"]`` to map a command.
        applied: ``(N, 2)`` command to map; defaults to ``env.applied_actions``.

    Returns:
        ``(N,)`` commanded speed, or None when the env carries no action map (a
        bare env double) — callers then treat the command as unknown.
    """
    cfg = getattr(env, "cfg", None)
    if not isinstance(cfg, dict) or "action" not in cfg:
        return None
    from ..envs.mdp import map_command

    a = getattr(env, "applied_actions", None) if applied is None else applied
    return map_command(env, a)[1].reshape(-1)


def stall_flags(speed_v, cmd_speed=None, hold: int = STALL_HOLD_STEPS,
                speed_eps: float = STALL_SPEED_EPS,
                cmd_eps: float = STALL_CMD_EPS) -> np.ndarray:
    """Steps where the car was commanded to move and did not, for ``hold`` running.

    Args:
        speed_v: ``(T, N)`` (or ``(N,)``) forward speed in m/s, time first.
        cmd_speed: Same-shaped commanded speed in m/s. None — an env with no
            action map — drops the command test and flags on speed alone; NaN
            entries keep the test closed, as any failed comparison does.
        hold: Consecutive steps both conditions must hold before the flag sets.
        speed_eps: Forward-speed threshold below which the car is not moving.
        cmd_eps: Commanded-speed threshold above which the car was told to move.

    Returns:
        Boolean array of ``speed_v``'s shape.
    """
    raw = np.abs(np.asarray(speed_v, dtype=np.float64)) < speed_eps
    if cmd_speed is not None:
        raw = raw & (np.asarray(cmd_speed, dtype=np.float64) > cmd_eps)
    return _held(raw, hold)


def _held(mask: np.ndarray, hold: int) -> np.ndarray:
    """Keep only the runs of ``mask`` that reach ``hold`` consecutive steps.

    Args:
        mask: ``(T, N)`` (or ``(N,)``) boolean array, time on the first axis.
        hold: Run length at which a step starts counting as held.

    Returns:
        Boolean array of the same shape: True from the ``hold``-th consecutive
        True step of each run onward, so a 1-D input can only flag at
        ``hold <= 1``.
    """
    m = np.asarray(mask, dtype=bool)
    single = m.ndim == 1
    m2 = m[None, :] if single else m
    t = np.arange(m2.shape[0], dtype=np.int64)[:, None]
    # step index of the most recent False at or before each step (-1 = none yet)
    last_false = np.maximum.accumulate(np.where(m2, -1, t), axis=0)
    out = m2 & ((t - last_false) >= hold)
    return out[0] if single else out


def term_codes(off_track_raw, flipped, nonfinite=None, timeout=None) -> np.ndarray:
    """Resolve the env's per-step termination predicates into one reason code.

    Args:
        off_track_raw: Boolean array, geometry-only road departure (the env's
            ``offtrack_buf``, not the merged ``off_track`` telemetry flag).
        flipped: Boolean array, the env's own flip predicate (``up_z < 0.3``).
        nonfinite: Boolean array of the NaN/huge-state forced resets, or None
            when the caller cannot see them.
        timeout: Boolean array of truncations (episode cap or lap quota), or
            None when the caller cannot see them.

    Returns:
        ``uint8`` array of the same shape indexing :data:`TERM_REASONS`, in
        their documented priority order; 0 (``none``) where nothing fired.
    """
    codes = np.zeros(np.shape(off_track_raw), dtype=np.uint8)
    # written low priority first so the highest one wins a shared step
    for mask, code in ((timeout, TERM_TIMEOUT), (off_track_raw, TERM_OFF_TRACK),
                       (flipped, TERM_FLIPPED), (nonfinite, TERM_NAN)):
        if mask is not None:
            codes = np.where(np.asarray(mask, dtype=bool), code, codes)
    return codes


def term_labels(codes) -> np.ndarray:
    """Reason codes as their :data:`TERM_REASONS` strings.

    Args:
        codes: Integer array of termination reason codes.

    Returns:
        Object array of the same shape holding the reason names.
    """
    names = np.asarray(TERM_REASONS, dtype=object)
    return names[np.clip(np.asarray(codes), 0, len(TERM_REASONS) - 1)]


class TelemetryRecorder:
    """Capture per-step car telemetry from a live env during a rollout.

    Reads only tensors the env already computes each step (pose, the applied
    post-DR command, track-frame quantities, the ``v_forward`` signal, its
    ``step_info`` snapshot) — a handful of small GPU→CPU copies per step, no
    extra physics or render work, and nothing extra at all in training.

    Attributes:
        env: The live ``DeepRacerEnv`` being recorded.
        env_ids: Recorded env ids (all envs unless a subset was asked for).
        rows: Number of steps captured so far.
    """

    def __init__(self, env, envs: Sequence[int] | None = None) -> None:
        """Bind to a live env and cache its per-env static facts.

        Args:
            env: A built ``DeepRacerEnv`` (any modality with track-frame
                state; camera and feature envs both qualify).
            envs: Env ids to record (e.g. :func:`telemetry_env_ids`); None = all.
        """
        self.env = env
        # ask the env to publish the step's own pose/speed/command pre-reset:
        # without it a done row records the RESPAWN state (see the module docstring)
        enable = getattr(env, "enable_step_snapshot", None)
        if callable(enable):
            enable()
        ids = np.arange(env.num_envs) if envs is None else np.asarray(envs, np.int64)
        self.env_ids = ids
        self._idx = torch.as_tensor(ids, device=env.base_pos.device)
        ev = env.track.variant_idx[self._idx]
        self._names = np.array([env.track.names[i] for i in ev.tolist()])
        self._offset = env.track.variant_offset[ev]            # (n, 2) gpu
        self._track_len = env.track.total_len_env[self._idx].cpu().numpy()
        self._dt = float(env.dt)
        self._episode = np.zeros(len(ids), dtype=np.int64)
        self._frames: list[dict] = []
        # the two termination predicates that are not columns of their own;
        # flush() resolves `term_reason` from these plus off_track_raw/flipped
        self._timeout: list[np.ndarray] = []
        self._nonfinite: list[np.ndarray] = []
        # an env with an output controller also records the policy's own command
        # and the loops' internals (the CONTROL_COLUMNS block)
        self._control = getattr(env, "control", None) is not None
        self.rows = 0

    def step(self, reward: torch.Tensor, done: torch.Tensor,
             off_track: torch.Tensor, progress_delta: torch.Tensor,
             teacher_actions: torch.Tensor | None = None,
             state: torch.Tensor | None = None,
             snapshot: dict | None = None) -> None:
        """Record one control step for every env.

        Call AFTER ``env.step(...)`` with that step's outcome tensors (the
        eval loop has them in hand); pose/action/track-frame state is read
        off the env directly. Schema-v2 terms (``v_lateral``/``yaw_rate``/
        ``dir_sign``/``heading_err``) are read defensively via ``getattr`` so
        a bare or partial env double still records; they are ``0.0`` when the
        env does not carry them.

        Args:
            reward: ``(N,)`` per-env step reward.
            done: ``(N,)`` per-env done flags (episode ids advance after).
            off_track: ``(N,)`` off-track flags this step, written verbatim to
                the back-compat ``off_track`` column — the eval site passes the
                merged ``offtrack | flipped`` flag, which is why v3 also stores
                the two predicates separately.
            progress_delta: ``(N,)`` progress gained this step in metres
                (already lap-wrap-corrected by the env).
            teacher_actions: ``(N, 2)`` teacher mean action on the SAME step,
                read by the eval site for the DAgger label; ``0.0`` when None
                (the recorder does not know the teacher, only the eval loop
                that already calls it does).
            state: ``(N, D)`` teacher/student ``state`` observation this step
                (e.g. the 28-dim ClassicFeatures vector); stored as a flat
                list column ``state28``. Empty list column when None.
            snapshot: ``env.step_info`` of this step — the pre-reset values the
                env publishes before it respawns done rows. Required for the
                row invariant: without it a done row records the RESPAWN pose,
                speed and (zeroed) command instead of the state that ended the
                episode, which is the bug schema 3 exists to fix.
        """
        env, i = self.env, self._idx
        snap = snapshot or {}
        n_rec = len(self.env_ids)
        base_pos = _snap_vec(snap, env, "base_pos", i, 3)
        pos = _np(base_pos[:, :2] - self._offset)
        done_np = _np(done[i]).astype(bool)
        # the command the physics followed (= the issued one unless actuation
        # timing DR delays it, ADR 0005). Taken from the pre-reset snapshot, so
        # a done row carries the command that ended the episode instead of the
        # zeros reset_idx writes.
        applied_all = snap.get("applied_actions")
        if applied_all is None:
            applied_all = getattr(env, "applied_actions", env.actions)
        applied = applied_all[i]
        # schema-v2 physics/track-frame terms, snapshot-first too: read
        # defensively so a partial env double records zeros instead of crashing.
        v_lateral = _np(_snap_slice(snap, env, "v_lateral", i))
        yaw_rate = _np(_snap_slice(snap, env, "yaw_rate", i))
        dir_sign = _np(_snap_slice(snap, env, "dir_sign", i))
        heading_err = _np(_snap_slice(snap, env, "heading_err", i))
        # ---- v3: orientation, body rates, the split speeds, exit predicates ----
        quat = _snap_vec(snap, env, "base_quat", i, 4)
        roll_t, pitch_t = roll_pitch(quat)
        roll = _np(roll_t).astype(np.float32)
        pitch = _np(pitch_t).astype(np.float32)
        # the body up-axis on the SAME (pre-reset) quaternion, so it equals
        # rules.up_z_from_quat exactly and stays consistent with roll/pitch
        up_z = np.cos(roll) * np.cos(pitch)
        ang = _snap_vec(snap, env, "ang_vel", i, 3)
        ang_np = _np(ang).astype(np.float32)
        # forward vs lateral speed: `speed` has always been the body-frame
        # forward speed, so speed_v/speed_lat name the split explicitly
        speed_v = _np(_snap_slice(snap, env, "v_forward", i)).astype(np.float32)
        speed_lat = v_lateral.astype(np.float32)
        cmd = commanded_speed(env, applied_all)
        flipped = _bool_pred(snap.get("flipped"), getattr(env, "flipped_buf", None),
                             i, n_rec)
        offtrack_raw = _bool_pred(snap.get("offtrack"),
                                  getattr(env, "offtrack_buf", None), i, n_rec)
        timeout = _bool_pred(snap.get("time_out"), getattr(env, "time_out_buf", None),
                             i, n_rec)
        nonfinite = _bool_pred(snap.get("nonfinite"),
                               getattr(env, "nonfinite_buf", None), i, n_rec)
        off_np = _np(off_track[i]).astype(bool)
        if flipped is None:
            flipped = np.zeros(n_rec, dtype=bool)
        if offtrack_raw is None:
            # no geometry-only predicate available: the merged flag minus the
            # flips is the closest decomposition of what the caller passed
            offtrack_raw = off_np & ~flipped
        # teacher mean action (the DAgger label) captured on the same step.
        if teacher_actions is not None:
            ta = _np(teacher_actions[i])
            teacher_steer = ta[:, 0].astype(np.float32)
            teacher_throttle = ta[:, 1].astype(np.float32)
        else:
            teacher_steer = np.zeros(n_rec, dtype=np.float32)
            teacher_throttle = np.zeros(n_rec, dtype=np.float32)
        # full proprio state (28-dim teacher input) as a flat list column.
        state28 = (np.asarray(_np(state[i]), dtype=np.float32).reshape(n_rec, -1)
                   if state is not None else np.zeros((n_rec, 0), dtype=np.float32))
        self._frames.append({
            "env": self.env_ids,
            "episode": self._episode.copy(),
            "x": pos[:, 0],
            "y": pos[:, 1],
            "yaw": _np(_snap_slice(snap, env, "yaw", i)),
            "steer": _np(applied[:, 0]),
            "throttle": _np(applied[:, 1]),
            "speed": speed_v,
            "reward": _np(reward[i]),
            "progress_delta": _np(progress_delta[i]),
            "progress_m": _np(_snap_slice(snap, env, "progress_m", i)),
            "lateral": _np(_snap_slice(snap, env, "lateral", i)),
            "half_width": _np(_snap_slice(snap, env, "half_width", i)),
            "off_track": off_np,
            "done": done_np,
            "v_lateral": v_lateral,
            "yaw_rate": yaw_rate,
            "dir_sign": dir_sign,
            "heading_err": heading_err,
            "teacher_steer": teacher_steer,
            "teacher_throttle": teacher_throttle,
            "state28": state28,
            # ---- v3 ----
            "roll": roll,
            "pitch": pitch,
            "up_z": up_z.astype(np.float32),
            "ang_vel_x": ang_np[:, 0],
            "ang_vel_y": ang_np[:, 1],
            "ang_vel_z": ang_np[:, 2],
            "speed_v": speed_v,
            "speed_lat": speed_lat,
            "cmd_speed": (_np(cmd[i]).astype(np.float32) if cmd is not None
                          else np.full(n_rec, np.nan, dtype=np.float32)),
            "action_latency_steps": _np(
                _attr_slice(env, "action_latency_steps", i)).astype(np.float32),
            "off_track_raw": offtrack_raw.astype(bool),
            "flipped": flipped.astype(bool),
            # spelled-out twin of `done`: this row ended its episode, and its
            # state is that step's own (the next row starts the next episode)
            "is_terminal": done_np,
        })
        if self._control:
            chosen_all = snap.get("chosen_actions")
            if chosen_all is None:
                chosen_all = getattr(env, "actions", applied_all)
            chosen = chosen_all[i]
            self._frames[-1].update({
                "cmd_steer": _np(chosen[:, 0]),
                "cmd_throttle": _np(chosen[:, 1]),
                "pid_i_steer": _np(_snap_slice(snap, env, "pid_i_steer", i)),
                "pid_i_speed": _np(_snap_slice(snap, env, "pid_i_speed", i)),
                "pid_u_steer": _np(_snap_slice(snap, env, "pid_u_steer", i)),
                "pid_u_speed": _np(_snap_slice(snap, env, "pid_u_speed", i)),
                "pid_v_ref": _np(_snap_slice(snap, env, "pid_v_ref", i)),
                "pid_d_steer": _np(_snap_slice(snap, env, "pid_d_steer", i)),
                "pid_d_speed": _np(_snap_slice(snap, env, "pid_d_speed", i)),
                "pid_ff_steer": _np(_snap_slice(snap, env, "pid_ff_steer", i)),
                "pid_sat_steer": _np(_snap_slice(snap, env, "pid_sat_steer", i)
                                     ).astype(bool),
                "pid_sat_speed": _np(_snap_slice(snap, env, "pid_sat_speed", i)
                                     ).astype(bool),
                "pid_deadband": _np(_snap_slice(snap, env, "pid_deadband", i)
                                    ).astype(bool),
                "pid_db_events": _np(_snap_slice(snap, env, "pid_db_events", i)
                                     ).astype(np.float32),
            })
        self._timeout.append(timeout if timeout is not None
                             else np.zeros(n_rec, dtype=bool))
        self._nonfinite.append(nonfinite if nonfinite is not None
                               else np.zeros(n_rec, dtype=bool))
        self._episode += done_np.astype(np.int64)
        self.rows += 1

    def _static_columns(self) -> dict[str, np.ndarray]:
        """Columns known without capturing: step index and per-env facts.

        Returns:
            ``step``/``track``/``track_len``/``dt`` flat arrays, each of
            length ``rows * len(env_ids)`` (env-major within each step).
        """
        n, t = len(self.env_ids), self.rows
        return {
            "step": np.repeat(np.arange(t), n),
            "track": np.tile(self._names, t),
            "track_len": np.tile(self._track_len, t).astype(np.float32),
            "dt": np.full(t * n, self._dt, dtype=np.float32),
        }

    def _captured_columns(self) -> dict[str, np.ndarray]:
        """Per-step captures stacked into flat columns.

        Returns:
            One flat array per captured key, float64 narrowed to float32
            (parquet size — nothing here needs double precision).
        """
        cols = {}
        for key in self._frames[0]:
            stacked = np.concatenate([f[key] for f in self._frames])
            if stacked.dtype == np.float64:
                stacked = stacked.astype(np.float32)
            cols[key] = stacked
        return cols

    def _derived_columns(self, cols: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The two v3 columns resolved over the whole rollout at flush time.

        ``stall`` needs the time axis (its condition must hold for
        ``STALL_HOLD_STEPS`` consecutive steps) and ``term_reason`` needs every
        predicate side by side, so both are computed here once rather than per
        captured step.

        Args:
            cols: The flat captured columns from :meth:`_captured_columns`.

        Returns:
            ``stall`` (bool) and ``term_reason`` (str) flat columns.
        """
        t, n = self.rows, len(self.env_ids)

        def _grid(key: str) -> np.ndarray:
            return np.asarray(cols[key]).reshape(t, n)

        stall = stall_flags(_grid("speed_v"), _grid("cmd_speed"))
        codes = term_codes(_grid("off_track_raw"), _grid("flipped"),
                           np.stack(self._nonfinite), np.stack(self._timeout))
        return {"stall": stall.reshape(-1),
                "term_reason": term_labels(codes).reshape(-1)}

    def flush(self, path: str) -> str:
        """Write everything captured so far as one parquet file.

        Args:
            path: Destination ``.parquet`` path (parents are created).

        Returns:
            The written path.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        cols = {**self._static_columns(), **self._captured_columns()}
        cols.update(self._derived_columns(cols))
        # state28 is a per-row vector, stored as a fixed-width float32 list
        # column; every other column is scalar.
        array = pa.array(np.asarray(cols["state28"], dtype=np.float32).tolist(),
                         type=pa.list_(pa.float32()))
        cols["state28"] = array
        names = COLUMNS + (CONTROL_COLUMNS if self._control else ())
        table = pa.table({c: cols[c] for c in names})
        # schema version + the thresholds in force, so an archived file states
        # the rule its stall/term_reason columns were computed under
        meta = {SCHEMA_KEY: SCHEMA_VERSION,
                **{k: repr(v) for k, v in STALL_THRESHOLDS.items()}}
        table = table.replace_schema_metadata(
            {k.encode(): str(v).encode() for k, v in meta.items()})
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        pq.write_table(table, path, compression="zstd")
        return path


def schema_of(path: str) -> str:
    """Schema version a telemetry parquet was written under.

    Args:
        path: A ``.parquet`` telemetry file.

    Returns:
        The recorded ``telemetry_schema`` value, or the version inferred from
        the column set for files written before the metadata existed
        (``"1"``/``"2"``); ``"unknown"`` when neither is readable.
    """
    import pyarrow.parquet as pq

    try:
        raw = (pq.read_metadata(path).metadata or {}).get(SCHEMA_KEY.encode())
        if raw is not None:
            return raw.decode()
        names = set(pq.read_schema(path).names)
    except Exception:                                    # noqa: BLE001
        return "unknown"
    if set(V3_COLUMNS) <= names:
        return "3"
    if set(V2_COLUMNS) <= names:
        return "2"
    if set(V1_COLUMNS) <= names:
        return "1"
    return "unknown"


def _projected_columns(path: str, columns: Sequence[str]) -> list[str]:
    """The subset of ``columns`` the parquet at ``path`` actually carries.

    Args:
        path: A ``.parquet`` telemetry file.
        columns: Requested column names, in caller order.

    Returns:
        The names present in the file's schema (an older file silently lacks
        the v3 block); the caller sees the absence in ``df.columns``.
    """
    import pyarrow.parquet as pq

    available = set(pq.read_schema(path).names)
    return [c for c in columns if c in available]


def load_telemetry(path: str, columns: Sequence[str] | None = None
                   ) -> pd.DataFrame:
    """Load recorded telemetry as a pandas DataFrame, whatever its schema.

    Columns a file predates stay absent rather than being invented; use
    :func:`with_v3_columns` when downstream code wants to index the v3 block
    unconditionally. The version read off the file lands in
    ``df.attrs["telemetry_schema"]``.

    Args:
        path: One ``.parquet`` file, or a directory — every ``*.parquet``
            inside is concatenated with a ``source`` column (the file stem).
        columns: Optional projection — only these columns are read, and names
            the file predates are dropped instead of materialised as NaN.
            Projecting a wide frame down to the handful of columns an
            aggregate needs is what keeps a full run directory cheap to scan.

    Returns:
        The per-step DataFrame (one row per env per step).

    Raises:
        FileNotFoundError: If the path holds no telemetry.
    """
    import pandas as pd

    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.parquet")))
        if not files:
            raise FileNotFoundError(f"no telemetry parquet under {path}")
        parts, versions = [], set()
        for f in files:
            cols = _projected_columns(f, columns) if columns is not None else None
            df = pd.read_parquet(f, columns=cols)
            df["source"] = os.path.splitext(os.path.basename(f))[0]
            parts.append(df)
            versions.add(schema_of(f))
        out = pd.concat(parts, ignore_index=True)
        out.attrs["telemetry_schema"] = (versions.pop() if len(versions) == 1
                                         else "mixed")
        return out
    cols = _projected_columns(path, columns) if columns is not None else None
    out = pd.read_parquet(path, columns=cols)
    out.attrs["telemetry_schema"] = schema_of(path)
    return out


def with_v3_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with every v3 column present, so analysis indexes uniformly.

    A pre-v3 frame gets NaN in the numeric columns (never measured is not the
    same as zero), False in ``flipped``/``stall``, NaN in ``off_track_raw``
    (the old ``off_track`` merged it with flips, so the geometry-only flag is
    genuinely unknown), and ``"unrecorded"`` in ``term_reason``.

    Args:
        df: A telemetry DataFrame from :func:`load_telemetry`.

    Returns:
        A copy carrying the v3 columns; values already present are untouched.
    """
    out = df.copy()
    if "roll" not in out.columns:
        for col in ("roll", "pitch", "up_z", "ang_vel_x", "ang_vel_y",
                    "ang_vel_z", "speed_v", "speed_lat", "cmd_speed",
                    "action_latency_steps", "off_track_raw"):
            out[col] = np.nan
        out["flipped"] = False
        out["stall"] = False
    if "term_reason" not in out.columns:
        out["term_reason"] = TERM_UNRECORDED
    if "is_terminal" not in out.columns:
        # `done` has always meant "this step ended the episode"; what changed in
        # v3 is that such a row's state is the step's own, not the respawn's
        out["is_terminal"] = (out["done"].astype(bool) if "done" in out.columns
                              else False)
    return out


def episode_agg(df: pd.DataFrame) -> pd.DataFrame:
    """Per-episode summary — the ``AnalysisUtils.simulation_agg`` port.

    Args:
        df: A telemetry DataFrame from :func:`load_telemetry`. Its ``stall``
            and ``term_reason`` columns are folded in when present, so a
            pre-v3 frame aggregates exactly as it always did.

    Returns:
        One row per (track, env, episode): steps, ``time_s``, progress in
        metres and as a completion fraction of the lap, mean/max speed,
        total reward, off-track step count, and ``completed_lap`` — plus, on a
        v3 frame, ``stall_steps`` and the episode's ``term_reason``.
    """
    import pandas as pd

    v3 = "term_reason" in df.columns

    def _one(g: pd.DataFrame) -> pd.Series:
        progress = float(g["progress_delta"].sum())
        track_len = float(g["track_len"].iloc[0])
        row = {
            "steps": len(g),
            "time_s": len(g) * float(g["dt"].iloc[0]),
            "progress_total_m": progress,
            "completion": progress / max(track_len, 1e-9),
            "mean_speed": float(g["speed"].mean()),
            "max_speed": float(g["speed"].max()),
            "total_reward": float(g["reward"].sum()),
            "off_track_steps": int(g["off_track"].sum()),
            "completed_lap": progress >= 0.999 * track_len,
        }
        if v3:
            row["stall_steps"] = int(g["stall"].astype(bool).sum())
            # the reason the episode ended: its terminal step's, else the
            # highest-priority reason flagged anywhere inside it (a stall or a
            # lean that never terminated), else `none`.
            order = {r: k for k, r in enumerate(TERM_REASONS)}
            ended = g[g["done"].astype(bool)]
            flagged = g[g["term_reason"].astype(str) != TERM_REASONS[TERM_NONE]]
            if len(ended):
                row["term_reason"] = str(ended["term_reason"].iloc[-1])
            elif len(flagged):
                row["term_reason"] = min(flagged["term_reason"].astype(str),
                                         key=lambda r: order.get(r, 99))
            else:
                row["term_reason"] = TERM_REASONS[TERM_NONE]
        return pd.Series(row)

    keys = ["track", "env", "episode"]
    return (df.groupby(keys, observed=True)
              .apply(_one, include_groups=False)
              .reset_index())


def episode_ends(df: pd.DataFrame) -> pd.DataFrame:
    """The last pre-terminal row of every episode that ENDED inside the window.

    A chart marks a halt where an episode stopped, but the row carrying
    ``done`` holds the RESPAWN pose (the env resets done rows before ``step``
    returns), so the marker belongs on the last row before it. Episodes the
    recording window merely cut off — no ``done`` row anywhere in the group —
    are not ends and are excluded: drawing them invented one halt per env per
    track on every run.

    Args:
        df: One track's telemetry frame (filter on ``track`` before calling;
            the column itself is carried through untouched).

    Returns:
        A copy of those rows in frame order, plus ``term_reason`` (why the
        episode ended, ``"unrecorded"`` on a pre-v3 frame) and
        ``term_category`` (``"exit"``, ``"timeout"`` or ``"unknown"``). Empty,
        with both columns present, when nothing ended or the keys are missing.
    """
    import pandas as pd

    keys = ["env", "episode"]

    def _empty() -> pd.DataFrame:
        empty = df.iloc[0:0].copy()
        empty["term_reason"] = np.asarray([], dtype=object)
        empty["term_category"] = np.asarray([], dtype=object)
        return empty

    if not set(keys + ["done"]) <= set(df.columns):
        return _empty()
    d = (df.sort_values(keys + ["step"]) if "step" in df.columns else df)
    done = d["done"].astype(bool)
    ends = d[done].groupby(keys, observed=True).tail(1)
    if not len(ends):
        return _empty()
    if "step" in d.columns:
        # the marker is the last row of that episode BEFORE its terminal step:
        # a frame carrying rows after the terminal one (a stale episode id, two
        # concatenated tables) must not move the marker onto the next episode
        horizon = ends[keys].assign(_end_step=ends["step"].to_numpy())
        live = d[~done].merge(horizon, on=keys, how="inner")
        live = live[live["step"] < live["_end_step"]]
        tails = live.groupby(keys, observed=True).tail(1).drop(columns="_end_step")
    else:
        tails = (d[~done].merge(ends[keys], on=keys, how="inner")
                 .groupby(keys, observed=True).tail(1))
    term = ends.set_index(keys)
    if "term_reason" in d.columns:
        reason = term["term_reason"].astype(str)
    else:
        reason = pd.Series(TERM_UNRECORDED, index=term.index)
        if "off_track" in d.columns:
            # the pre-v3 flag merged the road exit with flips: it still says
            # the episode was cut short, just not by what
            reason = reason.mask(term["off_track"].astype(bool), "off_track")
    why = reason.rename("term_reason").to_frame().reset_index()
    why["term_category"] = (why["term_reason"].map(TERM_CATEGORIES)
                            .fillna("unknown").astype(str))
    tails = tails.drop(columns=[c for c in ("term_reason", "term_category")
                                if c in tails.columns])
    return tails.merge(why, on=keys, how="inner", sort=False)


def term_reason_counts(df: pd.DataFrame) -> dict[str, int]:
    """Per-episode termination reasons of one telemetry frame, counted.

    Args:
        df: A v3 telemetry DataFrame; a pre-v3 frame yields an empty dict,
            since it recorded no reason.

    Returns:
        ``{reason: episodes}`` over every name in :data:`TERM_REASONS`,
        counting each (track, env, episode) once.
    """
    if "term_reason" not in df.columns:
        return {}
    counts = episode_agg(df)["term_reason"].astype(str).value_counts().to_dict()
    return {r: int(counts.get(r, 0)) for r in TERM_REASONS}
