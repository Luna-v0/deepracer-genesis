"""Steering-asymmetry DR: a per-episode left/right gain pull plus trim.

Models a real car that pulls to one side (sim2real calibration target: the
EVO pulls ~1.5x to one side per the 2026-10-17 car session). Applied to the
commanded steering AFTER the env's other action DR (steer_noise/speed_noise/
latency), right before the command would reach the actuator:

    s' = clip(s * (g_L if s > 0 else g_R) + b, -1, 1)

It acts on the actuated command only (``env.applied_actions``); the policy is
observed and penalised on the steering it chose (``env.actions``).

Provenance: the ~1.5x is the user's report of 2026-10-17 (method not recorded,
side not stated), so ranges should cover both sides (r and 1/r). The trim is
not measured (``car-straight`` runs pending); the calibrated example's +/-0.12
is the scratch wrapper's value. See docs/reference/calibration.md.

Ported from the scratch wrapper that trained asym-cal_t7s5
(``~/.cache/claude-agent-scratch/asym-2026-10-17/asym_wrapper.py``), kept
numerically identical so that run stays reproducible from a spec. The
wrapper wrapped ``DeepRacerEnv`` in-process (a training-script-local monkey
patch); here the same math is wired in directly at :mod:`~deepracer_genesis.envs.base_env`'s
``reset_idx`` (resample) / ``_apply_action_dr`` (apply) hook points, the
catalog/config pattern every other actuation knob in this repo follows.
"""

from __future__ import annotations

import math

import torch


def gains_from_ratio(r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(g_L, g_R)`` for the left/right gain ratio ``r = g_L / g_R``.

    Args:
        r: Per-env gain ratio, strictly positive.

    Returns:
        ``(g_L, g_R) = (sqrt(r), 1 / sqrt(r))``, so ``g_L * g_R == 1``: the
        pair that is symmetric in log-space around a gain of 1.
    """
    g_l = torch.sqrt(r)
    g_r = 1.0 / g_l
    return g_l, g_r


def sample_steer_asym(n: int, device: torch.device | str, *,
                      ratio_lo: float, ratio_hi: float,
                      trim: float, symmetric_frac: float,
                      generator: torch.Generator | None = None,
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw ``(g_L, g_R, b)`` for ``n`` episodes.

    Args:
        n: Number of envs (rows) to draw for.
        device: Torch device for the returned tensors.
        ratio_lo: Lower bound of the log-uniform gain-ratio range (``> 0``).
        ratio_hi: Upper bound of the log-uniform gain-ratio range.
        trim: Trim magnitude; the draw is ``b ~ U(-trim, trim)``.
        symmetric_frac: Fraction of rows forced to the symmetric draw
            ``(g_L, g_R, b) = (1, 1, 0)`` instead.
        generator: Optional torch generator for every draw (reproducible);
            ``None`` uses the global RNG.

    Returns:
        ``(g_l, g_r, b)``, each an ``(n,)`` tensor.
    """
    log_lo, log_hi = math.log(ratio_lo), math.log(ratio_hi)
    r = torch.exp(log_lo + (log_hi - log_lo)
                  * torch.rand(n, device=device, generator=generator))
    g_l, g_r = gains_from_ratio(r)
    b = (torch.rand(n, device=device, generator=generator) * 2.0 - 1.0) * trim
    if symmetric_frac > 0:
        symmetric = torch.rand(n, device=device, generator=generator) < symmetric_frac
        one = torch.ones_like(g_l)
        zero = torch.zeros_like(b)
        g_l = torch.where(symmetric, one, g_l)
        g_r = torch.where(symmetric, one, g_r)
        b = torch.where(symmetric, zero, b)
    return g_l, g_r, b


def apply_steer_asym(a: torch.Tensor, g_l: torch.Tensor, g_r: torch.Tensor,
                     b: torch.Tensor) -> torch.Tensor:
    """Apply the per-env gain/trim to the steering channel (column 0).

    Args:
        a: ``(N, 2)`` command ``[steer, speed]``, already clamped to [-1, 1].
        g_l: ``(N,)`` gain applied when ``steer > 0`` (left).
        g_r: ``(N,)`` gain applied when ``steer <= 0`` (right).
        b: ``(N,)`` trim added after the gain.

    Returns:
        ``a`` with column 0 replaced by
        ``clip(steer * (g_L if steer > 0 else g_R) + b, -1, 1)``; column 1
        (speed) is returned unchanged.
    """
    out = a.clone()
    s = a[:, 0]
    gain = torch.where(s > 0, g_l, g_r)
    out[:, 0] = torch.clamp(s * gain + b, -1.0, 1.0)
    return out
