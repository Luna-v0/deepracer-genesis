"""Discrete action tables in AWS DeepRacer's own units (degrees, m/s).

The env consumes normalized ``[-1, 1]`` ``[steer, throttle]`` pairs
(``envs/mdp.map_command``). AWS and the physical car speak degrees and m/s.
This module is the one place that converts between them, so a table written
as ``[(-30, 1.0), (0, 1.0), (30, 1.0)]`` is validated, stored and exported in
the units a DeepRacer user reads, while the sim keeps its normalized contract.

The speed direction is the non-trivial half: with the stock navigation-node
throttle curve (``action_dr.throttle_scale``) the action -> speed map is
``speed = f(x)`` with ``x = (action + 1)/2`` and a static-friction deadband, so
inverting it (and detecting entries the deadband silently stops) is
:func:`command_from_speed`.

Google-style docstrings; no `from __future__` in this module.
"""

import json
import math
from dataclasses import dataclass, field

from .physics.limits import MAX_SPEED, MAX_STEERING_DEG, MIN_SPEED

#: Steering bins the AWS-style grid builder uses by default: -30, -15, 0, 15,
#: 30 deg. DeepRacer's own discrete-space examples are 3-7 bins over the same
#: +-30 deg envelope, so 5 is the documented middle.
DEFAULT_STEER_BINS = 5
#: Speeds the AWS-style grid builder uses by default (m/s), inside the car's
#: legal ``[MIN_SPEED, MAX_SPEED]`` range.
DEFAULT_SPEEDS_MPS = (1.0, 2.0, 3.0)


@dataclass(frozen=True)
class ActionTable:
    """A validated discrete ``(steer_deg, speed_mps)`` table.

    Attributes:
        entries: The ``(steering in degrees, speed in m/s)`` pairs, sorted by
            steering then speed (the canonical form two builders converge on).
    """

    entries: tuple

    def __post_init__(self) -> None:
        pairs = [(float(s), float(v)) for s, v in self.entries]
        object.__setattr__(self, "entries", tuple(sorted(pairs)))

    def __len__(self) -> int:
        """Number of discrete actions K."""
        return len(self.entries)

    def validate(self, action_cfg: dict, action_dr: dict | None = None
                 ) -> "ActionTable":
        """Check the table is a legal, reachable DeepRacer action space.

        The rules are the ones that make a discrete table comparable to the
        AWS console's: at least two actions, unique pairs, steering inside the
        car's ``max_steering_deg`` envelope with no direction inversion,
        speeds inside ``[min_speed, max_speed]``, and every entry actually
        reachable through the throttle law the spec trains with (an entry the
        deadband reduces to a true stop is rejected, not silently shipped).

        Args:
            action_cfg: The env ``action`` config (``max_steering_deg``,
                ``min_speed``, ``max_speed``).
            action_dr: Optional action-DR dict; its ``throttle_scale`` /
                ``throttle_deadband`` decide reachability.

        Returns:
            The table itself, so validation chains.

        Raises:
            ValueError: On a duplicate pair, a steering/speed outside the legal
                range, non-monotone steering, or an unreachable speed.
        """
        cap = float(action_cfg["max_steering_deg"])
        lo, hi = float(action_cfg["min_speed"]), float(action_cfg["max_speed"])
        if len(self.entries) < 2:
            raise ValueError("a discrete action space needs >= 2 actions; "
                             f"got {len(self.entries)}")
        if len(set(self.entries)) != len(self.entries):
            dupes = sorted({e for e in self.entries if self.entries.count(e) > 1})
            raise ValueError(f"duplicate action pairs {dupes}")
        steers = [s for s, _ in self.entries]
        if any(abs(s) > cap + 1e-9 for s in steers):
            raise ValueError(
                f"steering outside +-{cap:g} deg: {[s for s in steers if abs(s) > cap]}")
        if any(b < a for a, b in zip(steers, steers[1:])):
            raise ValueError(f"steering must be monotone (sorted); got {steers}")
        if not any(abs(s) <= 1e-9 for s in steers):
            raise ValueError("a table with no near-zero steering cannot go straight")
        for _, v in self.entries:
            if not lo - 1e-9 <= v <= hi + 1e-9:
                raise ValueError(
                    f"speed {v:g} m/s outside the legal [{lo:g}, {hi:g}] range")
            cmd = command_from_speed(v, action_cfg, action_dr or {})
            if cmd is None:
                raise ValueError(
                    f"speed {v:g} m/s is not reachable with throttle_scale="
                    f"{(action_dr or {}).get('throttle_scale')!r}")
            if cmd["effective_speed_mps"] <= 1e-9:
                raise ValueError(
                    f"speed {v:g} m/s sits inside the throttle deadband "
                    f"({(action_dr or {}).get('throttle_deadband')!r}) and the "
                    "car would stop instead of driving")
        return self

    def normalized(self, action_cfg: dict, action_dr: dict | None = None
                   ) -> tuple:
        """Convert the table to the env's normalized ``[-1, 1]`` pairs.

        Args:
            action_cfg: The env ``action`` config holding the caps.
            action_dr: Optional action-DR dict (throttle curve).

        Returns:
            ``((steer_norm, throttle_norm), ...)`` in the same order, ready for
            ``PolicySpec.actions`` / ``env_cfg["action"]["action_table"]``.
        """
        out = []
        for steer, speed in self.entries:
            cmd = command_from_speed(speed, action_cfg, action_dr or {})
            if cmd is None:
                raise ValueError(f"speed {speed:g} m/s is not reachable")
            out.append((float(steer) / float(action_cfg["max_steering_deg"]),
                        float(cmd["action"])))
        return tuple(out)

    @staticmethod
    def from_normalized(pairs, action_cfg: dict, action_dr: dict | None = None
                        ) -> "ActionTable":
        """Rebuild a physical table from normalized pairs (round-trip helper).

        Args:
            pairs: ``(steer_norm, throttle_norm)`` pairs in ``[-1, 1]``.
            action_cfg: The env ``action`` config holding the caps.
            action_dr: Optional action-DR dict (throttle curve).

        Returns:
            The equivalent :class:`ActionTable` in degrees and m/s.

        Raises:
            ValueError: If a pair falls outside ``[-1, 1]``.
        """
        cap = float(action_cfg["max_steering_deg"])
        out = []
        for s, t in pairs:
            if not (-1.0 - 1e-9 <= s <= 1.0 + 1e-9
                    and -1.0 - 1e-9 <= t <= 1.0 + 1e-9):
                raise ValueError(f"normalized pairs must be in [-1, 1]; got {(s, t)}")
            out.append((float(s) * cap, action_to_speed(float(t), action_cfg,
                                                        action_dr or {})))
        return ActionTable(tuple(out))

    def to_dict(self) -> dict:
        """JSON-shaped dump in AWS units.

        Returns:
            ``{"steer_deg": [...], "speed_mps": [...], "actions": [[s, v], ...]}``.
        """
        return {
            "steer_deg": [s for s, _ in self.entries],
            "speed_mps": [v for _, v in self.entries],
            "actions": [[s, v] for s, v in self.entries],
        }

    @staticmethod
    def from_dict(payload: dict) -> "ActionTable":
        """Load a table from :meth:`to_dict` (or a plain list of pairs).

        Args:
            payload: A dump, or an iterable of ``[steer_deg, speed_mps]`` pairs.

        Returns:
            The reconstructed table.

        Raises:
            KeyError: If the payload has no ``actions`` list and is not pairs.
        """
        pairs = payload["actions"] if isinstance(payload, dict) else payload
        return ActionTable(tuple((float(a), float(b)) for a, b in pairs))

    def save(self, path: str) -> str:
        """Write the table as JSON beside a run or export.

        Args:
            path: Destination path (parent directories are created).

        Returns:
            The written path.
        """
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path


def action_to_speed(throttle: float, action_cfg: dict, action_dr: dict) -> float:
    """Forward map: a normalized throttle action to the speed the car drives.

    Mirrors ``envs.mdp.map_command`` exactly (linear map by default, the stock
    ``-1.2x^2 + 2.2x`` throttle law with a static-friction deadband when
    ``throttle_scale`` is set).

    Args:
        throttle: Normalized action channel in ``[-1, 1]``.
        action_cfg: The env ``action`` config (``min_speed``/``max_speed``).
        action_dr: The action-DR dict (``throttle_scale``/``throttle_deadband``).

    Returns:
        Speed in m/s the actuator would be commanded (0.0 inside the deadband).
    """
    return float(speeds_from_actions(throttle, action_cfg, action_dr))


def speeds_from_actions(throttle, action_cfg: dict, action_dr: dict):
    """Vectorized forward throttle map (tensor in, tensor out).

    Args:
        throttle: Normalized action channel(s) in ``[-1, 1]`` (tensor or float).
        action_cfg: The env ``action`` config (``min_speed``/``max_speed``).
        action_dr: The action-DR dict (``throttle_scale``/``throttle_deadband``).

    Returns:
        Speed(s) in m/s, same shape as ``throttle``; 0.0 inside the deadband.
    """
    import torch

    lo, hi = float(action_cfg["min_speed"]), float(action_cfg["max_speed"])
    scale = action_dr.get("throttle_scale")
    deadband = float(action_dr.get("throttle_deadband") or 0.0)
    if not scale:
        return lo + (throttle + 1.0) * 0.5 * (hi - lo)
    x = (throttle + 1.0) * 0.5
    curve = -1.2 * x * x + 2.2 * x
    if isinstance(throttle, torch.Tensor):
        thr = torch.clamp(curve * float(scale), 0.0, 1.0)
        return torch.where(thr < deadband, torch.zeros_like(thr),
                           lo + thr * (hi - lo))
    thr = min(1.0, max(0.0, float(scale) * curve))
    return 0.0 if thr < deadband else lo + thr * (hi - lo)


def command_from_speed(speed_mps: float, action_cfg: dict, action_dr: dict
                       ) -> dict | None:
    """Invert the throttle law: which normalized action commands ``speed_mps``.

    Args:
        speed_mps: Target speed in m/s (the table's authored speed).
        action_cfg: The env ``action`` config (``min_speed``/``max_speed``).
        action_dr: The action-DR dict (``throttle_scale``/``throttle_deadband``).

    Returns:
        ``{"action", "throttle", "effective_speed_mps"}`` where ``action`` is
        the normalized channel, or None when the speed is unreachable (above
        what the throttle curve can ask for). ``effective_speed_mps`` is what
        the forward map actually produces (0.0 inside the deadband), so a
        caller can detect a dead entry.
    """
    lo, hi = float(action_cfg["min_speed"]), float(action_cfg["max_speed"])
    if not lo - 1e-9 <= speed_mps <= hi + 1e-9:
        return None
    scale = action_dr.get("throttle_scale")
    if not scale:
        action = 2.0 * (speed_mps - lo) / (hi - lo) - 1.0
        return {"action": float(action),
                "throttle": float((action + 1.0) * 0.5),
                "effective_speed_mps": action_to_speed(float(action), action_cfg,
                                                       action_dr)}
    fraction = (speed_mps - lo) / (hi - lo)
    y = fraction / float(scale)
    # f(x) = -1.2x^2 + 2.2x has max 1.00833 at x=11/12; beyond that, unreachable.
    disc = 2.2 * 2.2 - 4.0 * 1.2 * y
    if y > 1.0 + 1e-9 or disc < 0:
        return None
    x = (2.2 - math.sqrt(max(disc, 0.0))) / (2.0 * 1.2)
    x = min(1.0, max(0.0, x))
    action = 2.0 * x - 1.0
    return {"action": float(action),
            "throttle": float(float(scale) * (-1.2 * x * x + 2.2 * x)),
            "effective_speed_mps": action_to_speed(float(action), action_cfg,
                                                   action_dr)}


def build_action_table(steers_deg, speeds_mps, action_cfg: dict | None = None,
                       action_dr: dict | None = None) -> ActionTable:
    """Build the Cartesian grid of explicit steering angles and speeds.

    Args:
        steers_deg: Steering angles in degrees (each inside the cap).
        speeds_mps: Speeds in m/s (each inside the legal range).
        action_cfg: Caps to validate against; defaults to the physics limits.
        action_dr: Optional action-DR dict (throttle curve/deadband).

    Returns:
        The validated :class:`ActionTable`.

    Raises:
        ValueError: If the grid fails :meth:`ActionTable.validate`.
    """
    cfg = action_cfg or {"max_steering_deg": MAX_STEERING_DEG,
                         "min_speed": MIN_SPEED, "max_speed": MAX_SPEED}
    table = ActionTable(tuple((float(s), float(v))
                              for s in steers_deg for v in speeds_mps))
    return table.validate(cfg, action_dr)


def aws_style_table(steer_bins: int = DEFAULT_STEER_BINS,
                    speeds_mps=DEFAULT_SPEEDS_MPS,
                    action_cfg: dict | None = None,
                    action_dr: dict | None = None) -> ActionTable:
    """The AWS-console-shaped grid: ``steer_bins`` even bins over +-30 deg.

    Args:
        steer_bins: Number of steering bins (>= 3 and odd, so 0 deg is a bin —
            AWS's discrete steering sets always include straight ahead).
        speeds_mps: Speed values in m/s.
        action_cfg: Caps to validate against; defaults to the physics limits.
        action_dr: Optional action-DR dict (throttle curve/deadband).

    Returns:
        The validated :class:`ActionTable`.

    Raises:
        ValueError: On an even or too-small bin count, or an invalid grid.
    """
    if steer_bins < 3 or steer_bins % 2 == 0:
        raise ValueError(f"steer_bins must be odd and >= 3; got {steer_bins}")
    cap = float((action_cfg or {}).get("max_steering_deg", MAX_STEERING_DEG))
    half = (steer_bins - 1) // 2
    step = cap / half
    steers = [round(-cap + i * step, 6) for i in range(steer_bins)]
    return build_action_table(steers, speeds_mps, action_cfg, action_dr)


def nearest_index(table: ActionTable, commands, action_cfg: dict,
                  action_dr: dict | None = None):
    """Quantize continuous commands onto the nearest table entry.

    Distance is measured in PHYSICAL units, each normalized by its full range
    (steering degrees over 2*cap, speed over ``max-min``), so a degree and a
    m/s weigh comparably instead of the raw units deciding it.

    Args:
        table: The table to quantize onto.
        commands: ``(N, 2)`` normalized commands.
        action_cfg: The env ``action`` config (caps).
        action_dr: Optional action-DR dict (throttle curve).

    Returns:
        ``(N,)`` long tensor of table indices, plus the ``(N, 2)`` table
        commands the indices resolve to (normalized).
    """
    import torch

    cap = float(action_cfg["max_steering_deg"])
    lo, hi = float(action_cfg["min_speed"]), float(action_cfg["max_speed"])
    norm = table.normalized(action_cfg, action_dr or {})
    tgt = torch.as_tensor(norm, dtype=torch.float32, device=commands.device)
    # physical target of each candidate, through the SAME throttle law
    cand_steer = tgt[:, 0] * cap
    cand_speed = speeds_from_actions(tgt[:, 1], action_cfg, action_dr or {})
    cmd_steer = commands[:, 0:1] * cap
    cmd_speed = speeds_from_actions(commands[:, 1:2], action_cfg, action_dr or {})
    d_steer = (cmd_steer - cand_steer[None, :]) / (2.0 * cap)
    d_speed = (cmd_speed - cand_speed[None, :]) / (hi - lo)
    dist = d_steer ** 2 + d_speed ** 2
    idx = dist.argmin(dim=1)
    return idx, tgt[idx]


__all__ = ["ActionTable", "DEFAULT_SPEEDS_MPS", "DEFAULT_STEER_BINS",
           "action_to_speed", "aws_style_table", "build_action_table",
           "command_from_speed", "nearest_index"]
