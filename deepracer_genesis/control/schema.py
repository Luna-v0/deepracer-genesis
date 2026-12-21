"""Torch-free config schema for the output-space PID loops.

Lives apart from :mod:`~deepracer_genesis.control.output_pid` so the
declaration layer (``experiment/spec.py``) can validate a ``control`` config
without importing torch: the spec imports this module, the env imports the
controller.
"""

import math

#: Valid integrator modes for the steering and speed loops.
INTEGRAL_MODES = ("full", "window", "off")

#: Default leaky-integrator time constant (four 15 Hz decision periods).
DEFAULT_INTEGRAL_TAU_S = 0.267

#: Steering-loop defaults, in physical units so the gains read off the car:
#: rad per metre of lateral offset, rad per (m*s) of integral, rad per (m/s) of
#: lateral velocity. kp=0.8 rad/m means a 0.1 m offset asks for 4.6 deg.
STEER_DEFAULTS = {
    "kp": 0.8,
    "ki": 0.6,
    "kd": 0.2,
    "i_clamp": 0.35,     # rad; ~20 deg, two-thirds of the 30 deg action cap
    "ff_gain": 1.0,      # weight on the policy's own steering (feedforward)
    "integral_mode": "full",
    "integral_tau_s": DEFAULT_INTEGRAL_TAU_S,
}

#: Speed-loop defaults in m/s and seconds. rate_mps2 caps how fast the
#: commanded speed may move; 4 m/s^2 reaches 1.5 m/s in 0.38 s.
SPEED_DEFAULTS = {
    "kp": 0.6,
    "ki": 0.4,
    "kd": 0.0,           # derivative on a measured speed is noise-dominated
    "i_clamp": 1.0,      # m/s
    "rate_mps2": 4.0,
    "deadband": None,    # None inherits the action-DR throttle deadband
    "deadband_margin": 0.01,
    "engage_frac": 0.5,  # of the deadband speed, from rest
    "release_frac": 0.3, # of the deadband speed, back to rest
    "integral_mode": "full",
    "integral_tau_s": DEFAULT_INTEGRAL_TAU_S,
}

#: The loops a ``control`` config may switch on.
LOOPS = {"steer": STEER_DEFAULTS, "speed": SPEED_DEFAULTS}

#: Allowed top-level keys in a ``control`` config dict.
CONTROL_KEYS = frozenset(LOOPS) | frozenset({"observe_state"})


def check_loop_cfg(cfg: dict, loop: str) -> dict:
    """Fill one loop's config with its defaults and reject bad keys or values.

    Args:
        cfg: The loop's user dict (possibly empty).
        loop: ``"steer"`` or ``"speed"``.

    Returns:
        A new dict with every default applied.

    Raises:
        ValueError: On an unknown key, a negative gain or clamp, or a fraction
            outside ``[0, 1)``.
    """
    if loop not in LOOPS:
        raise ValueError(f"unknown control loop {loop!r}; "
                         f"available: {sorted(LOOPS)}")
    defaults = LOOPS[loop]
    unknown = sorted(set(cfg) - set(defaults))
    if unknown:
        raise ValueError(
            f"control.{loop} has unknown key(s) {unknown}; "
            f"available: {sorted(defaults)}")
    out = dict(defaults)
    out.update(cfg)
    for key, value in out.items():
        if value is None:
            continue
        if key == "integral_mode":
            if value not in INTEGRAL_MODES:
                raise ValueError(
                    f"control.{loop}.integral_mode must be one of "
                    f"{INTEGRAL_MODES}; got {value!r}")
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool) \
                or not math.isfinite(value):
            raise ValueError(f"control.{loop}.{key} must be a finite number; "
                             f"got {value!r}")
        if value < 0:
            raise ValueError(f"control.{loop}.{key} must be >= 0; got {value!r}")
    if out["i_clamp"] <= 0:
        raise ValueError(f"control.{loop}.i_clamp must be > 0; "
                         f"got {out['i_clamp']!r}")
    if out["integral_tau_s"] <= 0:
        raise ValueError(f"control.{loop}.integral_tau_s must be > 0; "
                         f"got {out['integral_tau_s']!r}")
    for key in ("engage_frac", "release_frac"):
        if key in out and not 0.0 <= out[key] < 1.0:
            raise ValueError(f"control.{loop}.{key} must be in [0, 1); "
                             f"got {out[key]!r}")
    return out


def check_control_cfg(cfg: dict) -> dict:
    """Validate a whole ``control`` config, returning it unchanged.

    Args:
        cfg: ``{"steer": {...}, "speed": {...}, "observe_state": bool}``,
            every key optional.

    Returns:
        The same dict (for chaining).

    Raises:
        ValueError: On an unknown top-level key, a non-bool ``observe_state``,
            or a bad loop config.
    """
    unknown = sorted(set(cfg) - set(CONTROL_KEYS))
    if unknown:
        raise ValueError(f"control has unknown key(s) {unknown}; "
                         f"available: {sorted(CONTROL_KEYS)}")
    if "observe_state" in cfg and not isinstance(cfg["observe_state"], bool):
        raise ValueError(
            f"control.observe_state must be a bool; got {cfg['observe_state']!r}")
    for loop, loop_cfg in cfg.items():
        if loop == "observe_state":
            continue
        if loop_cfg is not None:
            check_loop_cfg(dict(loop_cfg), loop)
    return cfg
