"""Curvature-gated speed ceiling: a camera-only governor on the commanded speed.

The deploy realisation of the adaptive ceiling
``v_cap = clip(sqrt(a_eff / max(|kappa|, kappa_floor)), v_lo, v_hi)``: it clamps
the policy's OWN speed command (the throttle channel of the action), never
``action.max_speed``. The distinction matters twice — lowering ``max_speed``
also rescales the env's own ``speed_cmd`` that builds the 22 onboard
speed-error channels, so the observation moves with the cap and the arm no
longer measures the governor; and on a real car the governor is a node
downstream of the policy, which is what this mirrors.

The ``kappa`` it reads is whatever the front stashed on the env at observation
time (``env.perception_curvature``), so with the scan-curvature front the value
is a frozen CNN's estimate of ``curv@1m`` and no privileged geometry is read.
The governor is attached by the feature set rather than by the spec, so its
constants live in ``feature_params`` and travel inside the spec hash.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

__all__ = ["SpeedGovernor", "curvature_ceiling"]

#: ``env`` attribute a camera front writes its curvature estimate into, per
#: control step, in 1/m. Absent or None means "no estimate" (no clamp).
CURVATURE_ATTR: str = "perception_curvature"

#: Speed reduction (m/s) at or above which a step counts as "the governor bit".
BIND_EPS_MPS: float = 0.02


def curvature_ceiling(kappa: torch.Tensor, *, a_eff: float = 2.0,
                      kappa_floor: float = 0.02, v_lo: float = 0.6,
                      v_hi: float = 2.64) -> torch.Tensor:
    """Return the curvature-gated speed ceiling for one step's estimates.

    Args:
        kappa: ``(N,)`` curvature magnitude in 1/m (signed values are taken
            absolute).
        a_eff: Effective lateral acceleration the car can hold, m/s^2. This is
            a property of the car+policy, not the tyre constant (measured
            bracket 1.0-2.64 m/s^2; 2.0 is the spike's calibrated value).
        kappa_floor: Smallest curvature the law will divide by, 1/m. It bounds
            the straight-line ceiling at ``sqrt(a_eff / kappa_floor)``.
        v_lo: Lowest ceiling the law may command, m/s.
        v_hi: Highest ceiling the law may command, m/s; set it at the car's own
            top speed so the law is non-binding on open track.

    Returns:
        ``(N,)`` ceiling in m/s.

    Raises:
        ValueError: If ``a_eff <= 0``, ``kappa_floor <= 0`` or the clip bounds
            are not ordered ``0 < v_lo <= v_hi``.
    """
    if not a_eff > 0.0:
        raise ValueError(f"a_eff must be > 0, got {a_eff}")
    if not kappa_floor > 0.0:
        raise ValueError(f"kappa_floor must be > 0, got {kappa_floor}")
    if not 0.0 < v_lo <= v_hi:
        raise ValueError(
            f"the ceiling needs 0 < v_lo <= v_hi, got v_lo={v_lo}, v_hi={v_hi}")
    kappa = kappa.abs().clamp(min=kappa_floor)
    return (a_eff / kappa).sqrt().clamp(min=v_lo, max=v_hi)


@dataclass
class SpeedGovernor:
    """Clamp a policy's speed command to the curvature-gated ceiling.

    Attributes:
        a_eff: Effective lateral acceleration, m/s^2 (see
            :func:`curvature_ceiling`).
        kappa_floor: Curvature floor of the law, 1/m.
        v_lo: Lowest commanded speed the governor allows, m/s.
        v_hi: Highest commanded speed the governor allows, m/s.
        steps: Control steps the governor ran over (``apply`` calls).
        bind_steps: Steps on which at least one env's command was clamped.
        bind_env_steps: Env-steps whose commanded speed the governor cut.
        env_steps: Env-steps observed (``sum(N)`` over ``apply`` calls).
        stats: Most recent call's ceiling/clamp statistics.
    """

    a_eff: float = 2.0
    kappa_floor: float = 0.02
    v_lo: float = 0.6
    v_hi: float = 2.64
    steps: int = 0
    bind_steps: int = 0
    bind_env_steps: int = 0
    env_steps: int = 0
    stats: dict = field(default_factory=dict)

    @classmethod
    def from_params(cls, params: dict | None) -> SpeedGovernor | None:
        """Build the governor from a feature set's ``governor`` params block.

        Args:
            params: The ``governor`` sub-dict of a front's ``feature_params``;
                empty/absent means the front trains without a governor.

        Returns:
            The governor, or None when the block is absent or falsy.
        """
        block = dict(params or {})
        if not block or block.get("enabled", True) is False:
            return None
        return cls(a_eff=float(block.get("a_eff", 2.0)),
                   kappa_floor=float(block.get("kappa_floor", 0.02)),
                   v_lo=float(block.get("v_lo", 0.6)),
                   v_hi=float(block.get("v_hi", 2.64)))

    # ---- the law -------------------------------------------------------
    def ceiling(self, kappa: torch.Tensor) -> torch.Tensor:
        """Return the speed ceiling for ``kappa`` (see :func:`curvature_ceiling`)."""
        return curvature_ceiling(kappa, a_eff=self.a_eff,
                                 kappa_floor=self.kappa_floor,
                                 v_lo=self.v_lo, v_hi=self.v_hi)

    def command_cap(self, env, ceiling: torch.Tensor) -> torch.Tensor:
        """Invert the env's throttle law: the action channel for ``ceiling``.

        The env's forward map is either the linear
        ``speed = min_speed + (a + 1)/2 * (max_speed - min_speed)`` or, when
        ``action_dr.throttle_scale`` is set, the stock navigation-node curve
        ``speed = min_speed + scale * f(x), f(x) = -1.2x^2 + 2.2x`` with
        ``x = (a + 1)/2``. Both are inverted here so the clamp stays a clamp on
        the *speed*, whatever the actuator curve is.

        Args:
            env: The live env (reads ``cfg["action"]`` and ``action_dr``).
            ceiling: ``(N,)`` speed ceiling in m/s.

        Returns:
            ``(N, 1)`` throttle-channel cap in ``[-1, 1]``.
        """
        act = env.cfg["action"]
        lo, hi = float(act["min_speed"]), float(act["max_speed"])
        scale = (getattr(env, "action_dr", None) or {}).get("throttle_scale")
        v = ceiling.clamp(min=lo, max=hi)
        if not scale:
            return (2.0 * (v - lo) / (hi - lo) - 1.0).unsqueeze(1)
        y = ((v - lo) / (hi - lo)) / float(scale)
        disc = 2.2 * 2.2 - 4.0 * 1.2 * y
        x = (2.2 - disc.clamp(min=0.0).sqrt()) / (2.0 * 1.2)
        return (2.0 * x.clamp(min=0.0, max=1.0) - 1.0).unsqueeze(1)

    def apply(self, env, actions: torch.Tensor) -> torch.Tensor:
        """Return ``actions`` with its speed channel clamped to the ceiling.

        The clamp is applied to the command the env is about to execute and the
        clamped value is what ``env.actions`` reports, so the policy's
        ``last_action`` feature, its action-rate penalty and the 22 onboard
        error channels all see the commanded (governed) speed — the same value
        the car's node would log.

        Args:
            env: The live env; ``env.perception_curvature`` supplies the
                per-env curvature estimate in 1/m (absent or None = no clamp).
            actions: ``(N, 2)`` clipped ``[steer, throttle]`` action.

        Returns:
            A new ``(N, 2)`` tensor; ``actions`` itself is never modified.
        """
        kappa = getattr(env, CURVATURE_ATTR, None)
        if kappa is None:
            return actions
        ceiling = self.ceiling(kappa)
        cap = self.command_cap(env, ceiling)
        throttle = torch.minimum(actions[:, 1:2], cap)
        out = torch.cat([actions[:, :1], throttle], dim=1)
        # Clamp depth in m/s along the env's own forward throttle map, so the
        # share counts "the command was reduced by a real speed", not by a
        # throttle-channel epsilon whose size depends on the action range.
        act = env.cfg["action"]
        span = float(act["max_speed"]) - float(act["min_speed"])
        dropped = (actions[:, 1:2] - throttle) * 0.5 * span
        bit = dropped >= BIND_EPS_MPS
        self.steps += 1
        n = int(out.shape[0])
        self.env_steps += n
        self.bind_steps += int(bit.any().item())
        self.bind_env_steps += int(bit.sum().item())
        self.stats["ceiling_min"] = float(ceiling.min().item())
        self.stats["ceiling_mean"] = float(ceiling.mean().item())
        self.stats["dropped_mean_mps"] = float(dropped.mean().item())
        return out

    # ---- reading -------------------------------------------------------
    def clamp_share(self) -> float:
        """Return the share of env-steps whose commanded speed the governor cut.

        A step counts when the command was reduced by at least
        :data:`BIND_EPS_MPS` along the env's throttle map.

        Returns:
            Clamped env-steps / observed env-steps, in ``[0, 1]``; NaN before
            the first :meth:`apply`.
        """
        if self.env_steps <= 0:
            return math.nan
        return self.bind_env_steps / self.env_steps

    def summary(self) -> dict:
        """Return a JSON-ready block of the clamp diagnostics.

        Returns:
            ``{a_eff, kappa_floor, v_lo, v_hi, steps, env_steps,
            clamp_share, last}`` with ``last`` the most recent step's ceiling
            statistics.
        """
        return {"a_eff": self.a_eff, "kappa_floor": self.kappa_floor,
                "v_lo": self.v_lo, "v_hi": self.v_hi, "steps": self.steps,
                "env_steps": self.env_steps,
                "clamp_share": self.clamp_share(), "last": dict(self.stats)}

    def reset_stats(self) -> None:
        """Clear the clamp accumulators (a per-track reading starts here)."""
        self.steps = 0
        self.bind_steps = 0
        self.bind_env_steps = 0
        self.env_steps = 0
        self.stats = {}
