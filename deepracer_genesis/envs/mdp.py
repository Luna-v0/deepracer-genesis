"""Define the MDP interface over the raw simulator: reward (R) and termination (T).

Each function reads the live env's per-step attributes and writes its per-env buffers.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from . import rules

if TYPE_CHECKING:
    from .deepracer_env import DeepRacerEnv


def map_action(env: DeepRacerEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Map the normalized ``[-1, 1]`` action to physical steering and speed.

    Reads the per-experiment action caps from ``env.cfg["action"]`` (whose
    defaults are sourced from :mod:`~deepracer_genesis.physics.limits`), so an
    experiment can widen or narrow the control envelope without touching the
    immutable limits. The Ackermann/parallel split of the returned center angle
    happens downstream in :meth:`~deepracer_genesis.envs.entities.Car.drive`.

    ``env.actions`` is the command the policy chose. The env itself drives
    the car with ``map_command(env, env.applied_actions)``, the command after
    the actuation DR (noise, steering asymmetry, timing); the two are equal
    while no action DR is set.

    Args:
        env: The live env; reads ``actions`` ``(N, 2)`` in ``[-1, 1]`` and the
            ``max_steering_deg`` / ``min_speed`` / ``max_speed`` action caps.

    Returns:
        ``(steer, speed)``, each ``(N, 1)``: the commanded center steering angle
        in radians (positive = left) and the forward speed in m/s.
    """
    return map_command(env, env.actions)


def shape_wheel_speed(
    target: torch.Tensor,
    v_cmd: torch.Tensor,
    wait: torch.Tensor,
    dt: float,
    accel: torch.Tensor | None = None,
    decel: torch.Tensor | None = None,
    delay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move the wheel-speed command towards ``target`` with a start delay and slew limits.

    A car at rest ignores a positive target for ``delay`` seconds; afterwards
    the command rises by at most ``accel * dt`` and falls by at most ``decel * dt``.

    Args:
        target: Wanted wheel speed in m/s, ``(N, 1)``.
        v_cmd: Wheel-speed command after the previous call, ``(N, 1)``.
        wait: Seconds each car has been waiting to start, ``(N, 1)``.
        dt: Seconds since the previous call.
        accel: Per-car rise limit in m/s^2, ``(N, 1)``, or None for no limit.
        decel: Per-car fall limit in m/s^2, ``(N, 1)``, or None for no limit.
        delay: Per-car start delay in seconds, ``(N, 1)``, or None for none.

    Returns:
        The new ``(v_cmd, wait)``.
    """
    if delay is not None:
        waiting = (target > 0.0) & (v_cmd <= 0.0)
        wait = torch.where(waiting, wait + dt, torch.zeros_like(wait))
        target = torch.where(waiting & (wait < delay), torch.zeros_like(target), target)
    step = target - v_cmd
    if accel is not None:
        step = torch.minimum(step, accel * dt)
    if decel is not None:
        step = torch.maximum(step, -decel * dt)
    return v_cmd + step, wait


_HINGE_LIMIT_DEG = 57.0


@lru_cache(maxsize=16)
def _curve_knots(
    curve: tuple, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Put a curve's knots on the device once, not at every physics step."""
    with torch.inference_mode(False):
        commands = torch.tensor([k[0] for k in curve], dtype=dtype, device=device)
        degrees = torch.tensor([k[1] for k in curve], dtype=dtype, device=device)
    return commands, degrees


def _interp_curve_deg(curve, command: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate ``((command, degrees), ...)`` knots."""
    xs, ys = _curve_knots(curve, command.dtype, command.device)
    c = command.clamp(curve[0][0], curve[-1][0])
    i = torch.searchsorted(xs, c, right=True).clamp(1, len(curve) - 1)
    t = (c - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + t * (ys[i] - ys[i - 1])


@lru_cache(maxsize=16)
def _zero_command_deg(
    curve: tuple, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """The angle the wheels take at command 0."""
    with torch.inference_mode(False):
        return _interp_curve_deg(curve, torch.zeros((), dtype=dtype, device=device))


def _as_col(t: torch.Tensor | None) -> torch.Tensor | None:
    """Ensure a 1D per-env tensor broadcasts against ``(N, 1)`` command slices."""
    if t is None:
        return None
    return t.unsqueeze(-1) if t.ndim == 1 else t


def steer_curve_rad(
    curve,
    command: torch.Tensor,
    *,
    left_gain: torch.Tensor | float | None = None,
    right_gain: torch.Tensor | float | None = None,
    offset_deg: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Interpolate a measured command-to-angle curve with optional per-car DR.

    Gains scale excursion from the curve's zero-command angle (left for
    ``command > 0``, right for ``command <= 0``); ``offset_deg`` shifts zero.

    Args:
        curve: Knots ``((command, degrees), ...)``, commands increasing.
        command: Normalized steering command, any shape; clamped to the knot range.
        left_gain: Optional per-car left-side gain (broadcastable to ``command``).
        right_gain: Optional per-car right-side gain (broadcastable to ``command``).
        offset_deg: Optional per-car zero-command offset in degrees.

    Returns:
        The steering angle in radians, same shape as ``command``.
    """
    curve = tuple(map(tuple, curve))
    deg = _interp_curve_deg(curve, command)
    if left_gain is not None or right_gain is not None or offset_deg is not None:
        base0 = _zero_command_deg(curve, command.dtype, command.device)
        g_l = torch.as_tensor(
            1.0 if left_gain is None else left_gain,
            dtype=command.dtype,
            device=command.device,
        )
        g_r = torch.as_tensor(
            1.0 if right_gain is None else right_gain,
            dtype=command.dtype,
            device=command.device,
        )
        gain = torch.where(command > 0.0, g_l, g_r)
        off = 0.0 if offset_deg is None else offset_deg
        deg = (base0 + off + (deg - base0) * gain).clamp(
            -_HINGE_LIMIT_DEG, _HINGE_LIMIT_DEG
        )
    return torch.deg2rad(deg)


def map_command(env: DeepRacerEnv, command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map one normalized ``(N, 2)`` command to physical steering and speed.

    Args:
        env: The live env; reads the action caps from ``env.cfg["action"]``
            and, when set, ``env.action_dr["throttle_scale"]`` /
            ``["throttle_deadband"]`` (the stock throttle-curve knobs) and
            ``["steer_curve"]`` (a measured steering response replacing the
            linear ``command * max_steering_deg``).
        command: ``(N, 2)`` ``[steer, throttle]`` in ``[-1, 1]``.

    Returns:
        ``(steer, speed)``, each ``(N, 1)``, as :func:`map_action`.
    """
    act = env.cfg["action"]
    action_dr = getattr(env, "action_dr", None) or {}
    if action_dr.get("steer_curve"):
        # measured plant: the car's own command-to-angle response replaces the
        # linear map. The policy's features still use the nominal bicycle.
        steer = steer_curve_rad(
            action_dr["steer_curve"],
            command[:, 0:1],
            left_gain=_as_col(getattr(env, "_steer_curve_g_l", None)),
            right_gain=_as_col(getattr(env, "_steer_curve_g_r", None)),
            offset_deg=_as_col(getattr(env, "_steer_curve_off_deg", None)),
        )
    else:
        steer = command[:, 0:1] * math.radians(act["max_steering_deg"])
    scale = action_dr.get("throttle_scale")
    if scale:
        # stock navigation-node throttle law: throttle = scale * f(x),
        # f(x) = -1.2x^2 + 2.2x (f(0)=0, f(1)=1.0), x = (speed_action+1)/2,
        # replacing the direct linear action->speed map below. A static-
        # friction deadband (measured ~0.35 on the mat) forces a full stop
        # (not the min_speed floor) when the throttle fraction is too low
        # to overcome friction.
        # Provenance: the law matched the car node's logged throttle exactly
        # (run R05, 2026-10-16); 0.35 stalls / 0.45 drives on the mat was
        # measured before that session. The m/s per throttle is NOT measured:
        # the linear throttle -> [min_speed, max_speed] map below is assumed
        # unless throttle_mps_per_unit is drawn per episode.
        # docs/reference/calibration.md#throttle-curve
        x = (command[:, 1:2] + 1) * 0.5
        throttle = (scale * (-1.2 * x ** 2 + 2.2 * x)).clamp(min=0.0, max=1.0)
        deadband_t = _as_col(getattr(env, "_throttle_deadband", None))
        deadband = (
            deadband_t
            if deadband_t is not None
            else float(action_dr.get("throttle_deadband") or 0.0)
        )
        mps_t = _as_col(getattr(env, "_throttle_mps", None))
        drive_speed = (
            throttle * mps_t
            if mps_t is not None
            else act["min_speed"] + throttle * (act["max_speed"] - act["min_speed"])
        )
        speed = torch.where(
            throttle < deadband, torch.zeros_like(throttle), drive_speed
        )
    else:
        speed = act["min_speed"] + (command[:, 1:2] + 1) * 0.5 * (
            act["max_speed"] - act["min_speed"])
    return steer, speed


def _reward_verbatim(env: DeepRacerEnv, r: torch.Tensor) -> None:
    """Write ``r`` into ``rew_buf`` as the whole step reward (logged as ``total``)."""
    r = r.reshape(env.rew_buf.shape)
    env.rew_buf.copy_(r)
    env.episode_sums.setdefault("total", torch.zeros_like(env.rew_buf)).add_(r)


def compute_reward(env: DeepRacerEnv) -> None:
    """Reduce the reward fn's output into the env's reward buffer.

    A bare (N,) tensor (or a ``total`` term with no scales) is the reward
    verbatim; named terms are summed as ``scale * terms[name]``. Both paths
    accumulate ``episode_sums``; ``_``-prefixed terms are logged, never summed.

    Args:
        env: The live DeepRacer env whose ``reward_terms`` callable, per-term
            ``reward_scales``, ``rew_buf``, and ``episode_sums`` are read/written.

    Raises:
        ValueError: If a verbatim reward is mixed with ``reward_scales``, a
            scale names a ``_`` diagnostic term or the reserved
            ``crash_penalty``, or named terms have no scales.
        KeyError: If ``reward_scales`` references a term name the reward fn did
            not produce.
    """
    terms = env.reward_terms(env)          # named per-step terms (rewards.py)
    if isinstance(terms, torch.Tensor):
        if env.reward_scales:
            raise ValueError(
                "reward fn returned a bare tensor (the reward itself) but "
                f"reward_scales {sorted(env.reward_scales)} are set — they "
                "would be silently ignored; drop the scales or return named terms")
        _reward_verbatim(env, terms)
        return
    if env.reward_scales:
        bad = sorted(k for k in env.reward_scales if k.startswith("_"))
        if bad:
            raise ValueError(
                f"reward_scales references diagnostic term(s) {bad}: "
                "'_'-prefixed names are logged but never summed into the reward")
        if "crash_penalty" in env.reward_scales:
            raise ValueError(
                "'crash_penalty' is reserved for the terminal penalty "
                "check_termination logs (set it via EnvSpec.crash_penalty, "
                "not as a reward term)")
        env.rew_buf.zero_()
        for name, scale in env.reward_scales.items():
            try:
                r = terms[name] * scale
            except KeyError:
                raise KeyError(
                    f"reward_scales references term {name!r} but the reward fn "
                    f"produced {sorted(terms)}") from None
            env.rew_buf += r
            env.episode_sums[name] += r
    elif "total" in terms:
        stray = sorted(k for k in terms if k != "total" and not k.startswith("_"))
        if stray:
            raise ValueError(
                f"reward fn returned unscaled term(s) {stray} beside 'total': "
                "prefix them with '_' (diagnostic-only) or provide scales")
        _reward_verbatim(env, terms["total"])
    else:
        name = getattr(env.reward_terms, "__qualname__", env.reward_terms)
        raise ValueError(
            f"custom reward fn {name!r} returned named terms but no scales are "
            "set: pass RewardShaping(fn=..., scales={...}), or return the "
            "reward itself (a bare (N,) tensor, or a 'total' term)")
    for name, value in terms.items():
        if name.startswith("_"):
            env.episode_sums.setdefault(
                name, torch.zeros_like(env.rew_buf)).add_(value)


def check_termination(env: DeepRacerEnv) -> None:
    """Set the termination (and, under the CMDP framing, cost) buffers for the step.

    Evaluates the off-track, flipped, time-cap and lap-target predicates and
    writes the per-env termination buffers. The time cap is always a TIMEOUT;
    reaching ``laps_target`` is a separate SUCCESS terminal, so the two are
    never conflated in the metrics or in the runner's bootstrapping.

    Args:
        env: The live DeepRacer env; reads ``lateral``, ``half_width``,
            ``half_width_term``, ``up_z``,
            ``v_forward``, ``laps``, ``episode_progress_m``, ``track``,
            ``episode_length_buf``, ``max_episode_length``, ``emit_cost``,
            ``cost_fn``, and ``cfg``, and writes the termination (and cost)
            buffers listed above.
    """
    cfg = env.cfg
    off = rules.is_off_track(env.lateral, env.half_width_term, cfg["termination"]["off_track_margin"])
    flipped = rules.is_flipped(env.up_z)
    env.flipped_buf = flipped
    env.time_out_buf = env.episode_length_buf >= env.max_episode_length
    max_laps = cfg["termination"].get("max_laps")
    if max_laps is not None:
        # Completing the lap quota ends the episode as a TRUNCATION (like the
        # time cap): bootstrapped via extras["time_outs"], never penalized. A
        # terminal-no-bootstrap end would pay the policy to hover short of the
        # line and keep farming per-step bonuses.
        env.time_out_buf = env.time_out_buf | (env.laps >= max_laps)
    laps_target = cfg["termination"].get("laps_target")
    if laps_target is not None:
        # The owner's lap target: N full lap LENGTHS driven from the spawn (the
        # same progress/track_length quantity the holdout calls mean_laps), a
        # true success terminal — no bootstrap, no crash penalty. An off-track
        # or flipped step that happens to reach the distance is a failure, not
        # a clean finish, so those win the tie.
        reached = env.episode_progress_m >= laps_target * env.track.total_len_env
        env.success_buf = reached & (~off) & (~flipped)
    else:
        env.success_buf = torch.zeros_like(off)
    if env.emit_cost:
        # CMDP framing: offtrack is a COST, not a termination — declare
        # "violate at most `budget`" instead of hand-tuning a penalty.
        # Only unrecoverable states terminate (flip, or far off the road).
        hard_off = rules.is_off_track(env.lateral, env.half_width_term,
                                      cfg["termination"]["off_track_margin"] + 0.4)
        env.offtrack_buf = hard_off
        env.reset_buf = hard_off | flipped | env.time_out_buf | env.success_buf
        cost = off.float() + flipped.float()
        if env.cost_fn == "offtrack_or_overspeed":
            cost += (env.v_forward > cfg["termination"].get("overspeed_limit", 3.5)).float()
        elif env.cost_fn == "crash":
            cost = flipped.float() + hard_off.float()
        env.cost_buf = cost
        env.cost_episode_sum += cost
    else:
        env.offtrack_buf = off
        env.reset_buf = off | flipped | env.time_out_buf | env.success_buf
        # terminal penalty for genuine failures (not timeouts). Accumulated
        # into episode_sums under the reserved `crash_penalty` key (P11) so
        # the per-term TB breakdown sums to the reward the learner saw.
        pen = (off | flipped).float() * cfg["termination"]["crash_penalty"]
        env.rew_buf += pen
        env.episode_sums.setdefault(
            "crash_penalty", torch.zeros_like(env.rew_buf)).add_(pen)

    # A physics blow-up yields NaN/Inf (or absurdly large) state. NaN
    # comparisons are all False, so such an env passes every predicate above
    # and would poison training data until its timeout — terminate it now (its
    # reward too, so nothing non-finite reaches the learner) and let reset_idx
    # respawn it clean. Huge-but-finite states are included: they overflow to
    # inf in the loss backward pass before any NaN ever appears.
    broken = (~torch.isfinite(env.state_buf).all(dim=-1)
              | (env.state_buf.abs() > 1e6).any(dim=-1))
    # telemetry reads this to attribute a reset to the blow-up guard instead of
    # reporting it as an off-track exit or a timeout (the three are otherwise
    # indistinguishable after the fact)
    env.nonfinite_buf = broken
    if broken.any():
        env.reset_buf |= broken
        env.rew_buf = torch.where(broken, torch.zeros_like(env.rew_buf), env.rew_buf)
        first = not hasattr(env, "_nonfinite_resets")
        env._nonfinite_resets = getattr(env, "_nonfinite_resets", 0) + int(broken.sum())
        env._nonfinite_fires = getattr(env, "_nonfinite_fires", 0) + 1
        if first or env._nonfinite_fires % 200 == 0:
            print(f"[mdp] non-finite/huge state in {int(broken.sum())} env(s) -> "
                  f"forced reset (total {env._nonfinite_resets}, "
                  f"fires {env._nonfinite_fires})", flush=True)
        if first:
            _dump_body_fields(env)


def _dump_body_fields(env: DeepRacerEnv) -> None:
    """One-shot diagnostic on the first blow-up: report whether PERSISTENT body
    fields (which no reset ever rewrites) have been corrupted in place — the
    signature of the quadrants 1.0.2 allocator/zerocopy memory-safety bugs.
    """
    e = env.car.entity
    probes = {
        "dofs_kp": lambda: e.get_dofs_kp(),
        "dofs_kv": lambda: e.get_dofs_kv(),
        "links_inertial_mass": lambda: e.get_links_inertial_mass(),
        "dofs_armature": lambda: e.get_dofs_armature(),
        "qpos": lambda: e.get_qpos(),
        "dofs_velocity": lambda: e.get_dofs_velocity(),
    }
    for name, fn in probes.items():
        try:
            t = torch.as_tensor(fn())
            n_bad = int((~torch.isfinite(t)).sum())
            big = float(t.abs().max())
            print(f"[mdp:first-blowup] {name}: "
                  f"{'CORRUPTED' if n_bad or big > 1e8 else 'ok'} "
                  f"(non-finite {n_bad}, max|x| {big:.3g})", flush=True)
        except Exception as exc:  # diagnostic only — never break the step
            print(f"[mdp:first-blowup] {name}: probe failed ({exc})", flush=True)
