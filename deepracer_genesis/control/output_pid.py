"""Two optional output-space PID loops: steering on lateral error, speed on speed.

Both loops sit between the policy's normalized command and the actuator:

- **steering** adds ``kp*e + ki*∫e + kd*ė`` (radians) to the policy's own
  steering, where ``e = -lateral`` is the track-frame offset to the centre
  line (positive lateral = left of centre, positive steer = left, so a car
  left of centre needs a negative correction). The derivative term reads the
  measured lateral velocity instead of differencing the offset.
- **speed** tracks the speed the policy *commanded* (its throttle mapped
  through the action caps) with ``kp*e + ki*∫e`` in m/s, rate-limits the
  result and compensates the measured static-friction throttle deadband.

Every loop is vectorized over envs and keeps its integral accumulator, its
last output and its saturation/transition counters, so a caller can log the
policy command against the applied command and the integral term per step.
Both integrals are clamped (anti-windup) and freeze while the output saturates
in the direction of the error.
"""

from __future__ import annotations

import math

import torch

from .schema import LOOPS, check_loop_cfg


def _speed_span(action_cfg: dict) -> tuple[float, float, float]:
    """The ``(min_speed, span, max_speed)`` of the action-to-speed map.

    Args:
        action_cfg: The env's ``action`` config section.

    Returns:
        ``(min_speed, max_speed - min_speed, max_speed)`` in m/s.
    """
    lo = float(action_cfg["min_speed"])
    hi = float(action_cfg["max_speed"])
    return lo, hi - lo, hi


def throttle_fraction(speed: torch.Tensor, action_cfg: dict) -> torch.Tensor:
    """The actuator throttle fraction that a speed command maps to.

    The env's action-to-speed map is linear in the throttle fraction in both
    modes (``speed = min + t*span``), whether ``t`` comes straight from the
    action or through the stock navigation-node curve; so this inversion is
    mode-independent.

    Args:
        speed: Commanded speed in m/s, any shape.
        action_cfg: The env's ``action`` config section.

    Returns:
        The throttle fraction ``t`` in ``[0, 1]``, same shape as ``speed``.
    """
    lo, span, _ = _speed_span(action_cfg)
    return ((speed - lo) / span).clamp(0.0, 1.0)


def action_from_throttle(fraction: torch.Tensor, throttle_scale: float | None,
                         ) -> torch.Tensor:
    """Invert the action-to-throttle map: fraction in ``[0, 1]`` -> action.

    Args:
        fraction: Throttle fraction ``t`` in ``[0, 1]``, any shape.
        throttle_scale: The action-DR throttle-curve scale, or None for the
            legacy linear map.

    Returns:
        The normalized throttle action in ``[-1, 1]``, same shape as
        ``fraction``. With the curve on, the increasing branch of
        ``f(x) = -1.2x^2 + 2.2x`` is used (the branch the car's node drives
        on); fractions above ``scale`` are unreachable and clamp to x = 2.2/2.4.
    """
    if not throttle_scale:
        return (2.0 * fraction - 1.0).clamp(-1.0, 1.0)
    y = (fraction / float(throttle_scale)).clamp(0.0, 1.0)
    disc = (4.84 - 4.8 * y).clamp(min=0.0)
    x = (2.2 - torch.sqrt(disc)) / 2.4
    return (2.0 * x - 1.0).clamp(-1.0, 1.0)


class OutputController:
    """Correct a normalized command with a steering and/or speed PID loop.

    Attributes:
        steer_cfg: Resolved steering-loop config, or None when that loop is off.
        speed_cfg: Resolved speed-loop config, or None when that loop is off.
        i_steer: ``(N,)`` steering integral term in radians.
        i_speed: ``(N,)`` speed integral term in m/s.
        u_steer: ``(N,)`` last steering output in radians (after the clamp).
        u_speed: ``(N,)`` last speed output in m/s (after rate limit/deadband).
        sat_steer: ``(N,)`` bool, steering output hit the action cap this step.
        deadband_moves: ``(N,)`` bool, the deadband compensation lifted the
            throttle to the friction threshold this step.
        deadband_events: Per-env count of rest<->drive transitions.
    """

    def __init__(self, cfg: dict, *, action_cfg: dict, action_dr: dict,
                 num_envs: int, dt: float, device: torch.device) -> None:
        """Build the loops the config asks for.

        Args:
            cfg: The ``control`` config dict; ``{"steer": {...}, "speed": {...}}``,
                either loop absent to disable it.
            action_cfg: The env's ``action`` config (caps + action table).
            action_dr: The env's action-DR config (throttle curve knobs).
            num_envs: Parallel envs (every buffer is ``(N,)``).
            dt: Control period in seconds (the integral's step).
            device: Torch device of the env's tensors.

        Raises:
            ValueError: On an unknown top-level loop name or a bad loop config.
        """
        unknown = sorted(set(cfg) - set(LOOPS))
        if unknown:
            raise ValueError(f"control has unknown key(s) {unknown}; "
                             f"available: {sorted(LOOPS)}")
        self.action_cfg = dict(action_cfg)
        self.dt = float(dt)
        self.device = device
        self.num_envs = int(num_envs)
        self.steer_cfg = check_loop_cfg(dict(cfg.get("steer") or {}), "steer") \
            if "steer" in cfg else None
        self.speed_cfg = check_loop_cfg(dict(cfg.get("speed") or {}), "speed") \
            if "speed" in cfg else None
        self.throttle_scale = (float(action_dr["throttle_scale"])
                               if action_dr.get("throttle_scale") else None)
        deadband = (self.speed_cfg or {}).get("deadband")
        if deadband is None:
            deadband = float(action_dr.get("throttle_deadband") or 0.0)
        self.deadband = float(deadband)
        self.max_steer_rad = math.radians(float(action_cfg["max_steering_deg"]))
        _, self._span, self._max_speed = _speed_span(action_cfg)
        self._min_speed = float(action_cfg["min_speed"])
        # the fastest speed the action map can actually reach: the stock curve's
        # scale caps the throttle fraction (0.45 -> ~1.86 m/s on the default
        # caps), so the speed loop saturates there, not at max_speed
        top_frac = min(1.0, self.throttle_scale) if self.throttle_scale else 1.0
        self._v_cap = self._min_speed + top_frac * self._span

        zeros = torch.zeros(self.num_envs, dtype=torch.float32, device=device)
        self.i_steer = zeros.clone()
        self.i_speed = zeros.clone()
        self.u_steer = zeros.clone()
        self.u_speed = zeros.clone()
        self.sat_steer = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.sat_speed = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.deadband_moves = torch.zeros(self.num_envs, dtype=torch.bool,
                                          device=device)
        self.deadband_events = torch.zeros(self.num_envs, dtype=torch.int32,
                                           device=device)
        self._drive_on = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self._v_out_prev = zeros.clone()
        self._v_prev = zeros.clone()
        self._first = torch.ones(self.num_envs, dtype=torch.bool, device=device)

    # ------------------------------------------------------------------ core
    def __call__(self, command: torch.Tensor, state: dict) -> torch.Tensor:
        """Map ``(policy command, measured state)`` to the applied command.

        Args:
            command: ``(N, 2)`` normalized ``[steer, throttle]`` in ``[-1, 1]``
                — what the policy chose.
            state: Per-env measured tensors; reads ``lateral`` (m, positive
                left of centre), ``v_lateral`` (m/s) and ``v_forward`` (m/s).

        Returns:
            A new ``(N, 2)`` tensor with the controller's command; ``command``
            itself is not modified.
        """
        out = command.clone()
        if self.steer_cfg is not None:
            out[:, 0:1] = self._steer(command[:, 0:1], state)
        if self.speed_cfg is not None:
            out[:, 1:2] = self._speed(command[:, 1:2], state)
        return out

    def _steer(self, a: torch.Tensor, state: dict) -> torch.Tensor:
        """One steering PID step on the lateral error, in radians.

        Args:
            a: ``(N, 1)`` policy steering action in ``[-1, 1]``.
            state: Measured state (``lateral`` m, ``v_lateral`` m/s).

        Returns:
            ``(N, 1)`` applied steering action in ``[-1, 1]``.
        """
        cfg = self.steer_cfg
        assert cfg is not None
        lateral = state["lateral"].reshape(-1, 1)
        v_lat = state["v_lateral"].reshape(-1, 1)
        e = -lateral                      # positive e asks for a left steer
        de = -v_lat                       # d(e)/dt from the measured velocity
        cand = (self.i_steer.reshape(-1, 1) + e * self.dt).clamp(
            -cfg["i_clamp"], cfg["i_clamp"])
        ff = cfg["ff_gain"] * a * self.max_steer_rad
        u = ff + cfg["kp"] * e + cfg["ki"] * cand + cfg["kd"] * de
        sat = u.abs() >= self.max_steer_rad
        u = u.clamp(-self.max_steer_rad, self.max_steer_rad)
        # conditional integration: freeze the accumulator while the output is
        # saturated and the error still pushes further into the stop
        pushing = (torch.sign(e) == torch.sign(u)) & sat
        self.i_steer = torch.where(pushing.reshape(-1), self.i_steer,
                                   cand.reshape(-1))
        self.u_steer = u.reshape(-1)
        self.sat_steer = sat.reshape(-1)
        return (u / self.max_steer_rad).clamp(-1.0, 1.0)

    def _speed(self, a: torch.Tensor, state: dict) -> torch.Tensor:
        """One speed PID step tracking the policy's commanded speed.

        The policy's throttle is mapped to the speed it asks for (through the
        same caps the env uses), the loop corrects that speed with the
        measured forward speed, rate-limits it, compensates the static-friction
        deadband, and inverts the map back to a throttle action so the env's
        own mapping reproduces the commanded speed.

        Args:
            a: ``(N, 1)`` policy throttle action in ``[-1, 1]``.
            state: Measured state (``v_forward`` m/s).

        Returns:
            ``(N, 1)`` applied throttle action in ``[-1, 1]``.
        """
        cfg = self.speed_cfg
        assert cfg is not None
        v_meas = state["v_forward"].reshape(-1, 1)
        v_star = self._min_speed + (a + 1.0) * 0.5 * self._span
        if self.throttle_scale:
            # the stock curve is applied on top of the action, so the speed the
            # policy asks for is the curve-mapped one, not the linear one
            x = (a + 1.0) * 0.5
            t_star = (self.throttle_scale
                      * (-1.2 * x ** 2 + 2.2 * x)).clamp(0.0, 1.0)
            v_star = self._min_speed + t_star * self._span
        e = v_star - v_meas
        de = torch.where(self._first.reshape(-1, 1),
                         torch.zeros_like(e),
                         -(v_meas - self._v_prev.reshape(-1, 1)) / self.dt)
        cand = (self.i_speed.reshape(-1, 1) + e * self.dt).clamp(
            -cfg["i_clamp"], cfg["i_clamp"])
        u = v_star + cfg["kp"] * e + cfg["ki"] * cand + cfg["kd"] * de
        u = u.clamp(0.0, self._v_cap)
        # anti-windup: freeze the accumulator while the output sits on a stop
        # and the error still pushes into it
        pushing = ((u <= 0.0) & (e < 0)) | ((u >= self._v_cap) & (e > 0))
        self.i_speed = torch.where(pushing.reshape(-1), self.i_speed,
                                   cand.reshape(-1))
        # rate limit in the speed domain: a deployable speed loop cannot step
        step = cfg["rate_mps2"] * self.dt
        prev = torch.where(self._first.reshape(-1, 1),
                           u, self._v_out_prev.reshape(-1, 1))
        u = torch.clamp(u, prev - step, prev + step).clamp(0.0, self._v_cap)
        # deadband compensation with hysteresis: below the friction threshold
        # the actuator either stops or drives at >= the threshold, never slower
        frac_raw = throttle_fraction(u, self.action_cfg)
        frac = frac_raw
        lifted = torch.zeros_like(frac, dtype=torch.bool)
        if self.deadband > 0.0:
            move = torch.where(
                self._drive_on.reshape(-1, 1),
                frac_raw >= self.deadband * cfg["release_frac"],
                frac_raw >= self.deadband * cfg["engage_frac"])
            move = move & (u > 0.0)
            lifted = move & (frac_raw < self.deadband)
            frac = torch.where(move,
                               frac_raw.clamp(min=self.deadband
                                              + cfg["deadband_margin"]),
                               torch.zeros_like(frac_raw))
            moved = move.reshape(-1) != self._drive_on
            self.deadband_events = self.deadband_events + moved.to(torch.int32)
            self._drive_on = move.reshape(-1)
        a_out = action_from_throttle(frac, self.throttle_scale)
        self.u_speed = u.reshape(-1)
        self.sat_speed = ((u <= 0.0) | (u >= self._v_cap)).reshape(-1)
        self.deadband_moves = lifted.reshape(-1)
        self._v_out_prev = u.reshape(-1)
        self._v_prev = v_meas.reshape(-1)
        self._first = torch.zeros_like(self._first)
        return a_out

    # ----------------------------------------------------------------- reset
    def reset(self, env_ids: torch.Tensor) -> None:
        """Clear the loops' state for the envs that just respawned.

        Args:
            env_ids: Indices of the respawned envs (no-op when empty).
        """
        if len(env_ids) == 0:
            return
        self.i_steer[env_ids] = 0.0
        self.i_speed[env_ids] = 0.0
        self.u_steer[env_ids] = 0.0
        self.u_speed[env_ids] = 0.0
        self.sat_steer[env_ids] = False
        self.sat_speed[env_ids] = False
        self.deadband_moves[env_ids] = False
        self.deadband_events[env_ids] = 0
        self._drive_on[env_ids] = False
        self._v_out_prev[env_ids] = 0.0
        self._v_prev[env_ids] = 0.0
        self._first[env_ids] = True

    def diag(self) -> dict[str, torch.Tensor]:
        """The per-step controller internals, for telemetry (read-only).

        Returns:
            Per-env tensors: ``i_steer``/``i_speed`` (the integral terms),
            ``u_steer``/``u_speed`` (the outputs), the two saturation flags,
            the deadband-move flag and the cumulative transition counter.
        """
        return {
            "pid_i_steer": self.i_steer,
            "pid_i_speed": self.i_speed,
            "pid_u_steer": self.u_steer,
            "pid_u_speed": self.u_speed,
            "pid_sat_steer": self.sat_steer,
            "pid_sat_speed": self.sat_speed,
            "pid_deadband": self.deadband_moves,
            "pid_db_events": self.deadband_events,
        }


def build_controller(cfg: dict, *, action_cfg: dict, action_dr: dict,
                     num_envs: int, dt: float, device: torch.device,
                     ) -> OutputController | None:
    """Build the controller a ``control`` config asks for, or None.

    Args:
        cfg: The ``control`` config dict; empty/None builds nothing.
        action_cfg: The env's ``action`` config section.
        action_dr: The env's action-DR config section.
        num_envs: Parallel envs.
        dt: Control period in seconds.
        device: Torch device of the env's tensors.

    Returns:
        An :class:`OutputController`, or None when no loop is configured.
    """
    if not cfg:
        return None
    return OutputController(cfg, action_cfg=action_cfg, action_dr=action_dr,
                            num_envs=num_envs, dt=dt, device=device)
