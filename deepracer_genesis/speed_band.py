"""Reachable speed bands: what the car can actually hold, given its throttle law.

A run's speed range is a spec knob (``action.min_speed``/``max_speed``), but not
every value inside it is drivable: the stock navigation-node throttle curve,
scaled by ``action_dr.throttle_scale`` and gated by a static-friction deadband,
only reaches a fraction of the legal range, and below the deadband the car stops
instead of creeping. Asking a policy to hold a speed the actuator cannot deliver
makes the target dead: the loop saturates and the car understeers off the corner.

This module turns that into a checked contract: one function reports the band a
given actuation configuration can hold, and one refuses a speed cap that lies
outside it, with a message naming the knob to change.
"""

import math

from .action_table import command_from_speed


def reachable_speed_band(action_cfg: dict, action_dr: dict | None = None,
                         resolution: int = 400) -> tuple:
    """Find the speeds this actuation configuration can hold.

    Scans the legal speed range and keeps the values whose inverse throttle law
    exists and whose forward map produces motion — an entry inside the deadband
    maps to zero speed and is therefore excluded.

    Args:
        action_cfg: The env ``action`` config (``min_speed``/``max_speed``).
        action_dr: The action-DR dict (``throttle_scale``/``throttle_deadband``).
        resolution: Number of points to sample across the legal range.

    Returns:
        ``(lo, hi)`` in m/s; ``(nan, nan)`` when nothing in the range is
        reachable.
    """
    lo = float(action_cfg["min_speed"])
    hi = float(action_cfg["max_speed"])
    reachable = []
    for i in range(resolution + 1):
        speed = lo + (hi - lo) * i / resolution
        command = command_from_speed(speed, action_cfg, action_dr or {})
        if command is None:
            continue
        if command.get("effective_speed_mps", 0.0) <= 1e-6:
            continue
        reachable.append(speed)
    if not reachable:
        return (float("nan"), float("nan"))
    return (min(reachable), max(reachable))


def validate_speed_cap(max_speed: float, action_cfg: dict,
                       action_dr: dict | None = None) -> float:
    """Refuse a speed cap the car cannot deliver.

    Args:
        max_speed: The cap a study wants to train towards, in m/s.
        action_cfg: The env ``action`` config.
        action_dr: The action-DR dict.

    Returns:
        The cap, unchanged, when it is reachable.

    Raises:
        ValueError: When the cap exceeds the reachable band, naming the two
            knobs that can fix it.
    """
    lo, hi = reachable_speed_band(action_cfg, action_dr or {})
    if math.isnan(hi):
        raise ValueError(
            "no speed in [{}, {}] is reachable with this actuation config"
            .format(action_cfg["min_speed"], action_cfg["max_speed"]))
    if max_speed > hi + 1e-6:
        raise ValueError(
            "speed cap {:.2f} m/s is above the reachable {:.2f} m/s "
            "(band {:.2f}-{:.2f}); raise action_dr.throttle_scale or lower "
            "action.max_speed".format(max_speed, hi, lo, hi))
    if max_speed < lo - 1e-6:
        raise ValueError(
            "speed cap {:.2f} m/s is below the reachable {:.2f} m/s, so the "
            "car could never leave the deadband".format(max_speed, lo))
    return max_speed
