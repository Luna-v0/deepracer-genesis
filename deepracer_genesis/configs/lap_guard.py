"""Per-track episode time guard derived from a lap target.

One source of truth for the ``laps_target`` time cap: the env build, the
builder and the eval analysis all call :func:`lap_guard_s`, so the guard a
sim runs under is the same number a record reports. The formula is one
conservative lap estimate — ``laps_target * lap_length / v_floor``, padded by
:data:`LAP_GUARD_FACTOR` — floored at :data:`LAP_GUARD_MIN_S`, so a short
track keeps the historical 30 s budget while a long one gets the time three
laps actually need.
"""

from __future__ import annotations

import torch

#: Multiplier on the ideal lap time: room for acceleration, corners and the
#: fact that ``v_floor`` is a floor, not the expected pace.
LAP_GUARD_FACTOR: float = 1.25

#: Guard floor in seconds: a short track never gets less than the historical cap.
LAP_GUARD_MIN_S: float = 30.0

#: Conservative pace floor (m/s) the guard divides by.
V_FLOOR_DEFAULT: float = 1.2


def lap_guard_s(lap_length_m, laps_target: int,
                v_floor: float | None = None, *,
                factor: float = LAP_GUARD_FACTOR,
                minimum_s: float = LAP_GUARD_MIN_S):
    """Return the per-track time guard for ``laps_target`` laps.

    ``max(minimum_s, factor * laps_target * lap_length / v_floor)``. Accepts a
    scalar length (returns a float) or a tensor of per-env lengths (returns a
    tensor of the same shape), so a multi-track training sim and a single-track
    eval derive the cap from the same formula.

    Args:
        lap_length_m: Track length(s) in metres, scalar or tensor.
        laps_target: Laps that must be achievable inside the guard; must be
            a positive integer.
        v_floor: Conservative pace floor in m/s (None = the 1.2 default).
        factor: Multiplier on the ideal lap time.
        minimum_s: Floor on the guard in seconds.

    Returns:
        The guard in seconds: a float for scalar input, else a tensor.

    Raises:
        ValueError: If ``laps_target`` is not a positive int, or ``v_floor``
            is not positive.
    """
    if not isinstance(laps_target, int) or isinstance(laps_target, bool) \
            or laps_target < 1:
        raise ValueError(f"laps_target must be a positive int, got {laps_target!r}")
    pace = V_FLOOR_DEFAULT if v_floor is None else float(v_floor)
    if not pace > 0.0:
        raise ValueError(f"v_floor must be positive, got {v_floor!r}")
    length = torch.as_tensor(lap_length_m, dtype=torch.float64)
    guard = (factor * laps_target * length / pace).clamp(min=minimum_s)
    return float(guard) if guard.ndim == 0 else guard


def lap_guard_steps(guard_s, dt: float) -> int | torch.Tensor:
    """Round a guard in seconds up to whole control steps.

    Args:
        guard_s: Guard in seconds, scalar or per-env tensor.
        dt: Control timestep in seconds.

    Returns:
        ``ceil(guard_s / dt)``: an int for scalar input, else a long tensor.
    """
    steps = torch.ceil(torch.as_tensor(guard_s, dtype=torch.float64) / dt)
    return int(steps) if steps.ndim == 0 else steps.long()
