"""Swappable reward functions, written in plain torch and passed as parameters.

Each fn maps the env to named per-step (N,) terms weighted by ``reward_scales``,
or to a bare (N,) tensor that IS the step reward (see ``mdp.compute_reward``).

Reward + cost as combinations over the shared signal vocabulary (Part K.4): a
reward fn declares which :mod:`~deepracer_genesis.envs.signals` names it reads,
so the build-time learnability check (K.5) can verify the critic can see them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .base_env import DeepRacerEnv

__all__ = [
    "REWARD_TERMS",
    "RewardFn",
    "cost_reads",
    "deepracer",
    "reads",
    "reward_reads",
    "speed_target",
]

#: term names the built-in ``deepracer`` shaping returns, i.e. the weights a
#: reward-scale search may tune (``reward_scale.<term>`` in an HPO space;
#: ``steering_sq`` is off by default but a valid, scalable term)
REWARD_TERMS: tuple[str, ...] = (
    "progress", "speed", "centered", "heading", "steering", "steering_sq",
    "action_rate", "off_track")

#: a reward fn maps the env to ``{term_name: (N,) tensor}`` (weighted by
#: ``reward_scales``; ``_``-prefixed names are diagnostic-only) or to a bare
#: ``(N,)`` tensor that is the step reward verbatim (no scales involved)
RewardFn = Callable[["DeepRacerEnv"], "dict[str, torch.Tensor] | torch.Tensor"]


def reads(*signals: str) -> Callable[[RewardFn], RewardFn]:
    """Declare the signal names a reward fn reads (Part K.4).

    Attaches a ``reads`` frozenset to the fn so the K.5 learnability check can
    statically verify ``reward.reads ⊆ critic-visible signals``. Purely
    declarative metadata — it does not change what the fn computes.

    Args:
        *signals: registered signal names (see :data:`envs.signals.SIGNALS`).

    Returns:
        A decorator that sets ``fn.reads`` and returns the fn unchanged.
    """
    frozen = frozenset(signals)

    def decorate(fn: RewardFn) -> RewardFn:
        fn.reads = frozen  # type: ignore[attr-defined]
        return fn

    return decorate


def reward_reads(fn: RewardFn) -> frozenset[str]:
    """Return the signal names ``fn`` declared it reads (empty if undeclared).

    An undeclared custom reward returns ``frozenset()``, which the K.5 check
    treats as "nothing to verify" (``spec.validate()`` warns that it skipped).
    """
    return getattr(fn, "reads", frozenset())


#: signal names each cost fn reads (Part K.4; ``cost_fn`` name -> reads). The
#: env's default cost is the plain ``offtrack`` term (see mdp.check_termination).
COST_READS: dict[str, frozenset[str]] = {
    "offtrack": frozenset({"off_track", "up_z"}),
    "offtrack_or_overspeed": frozenset({"off_track", "up_z", "v_forward"}),
    "crash": frozenset({"off_track", "up_z"}),
}


def cost_reads(cost_fn: str | None) -> frozenset[str]:
    """Return the signal names the named cost fn reads (empty if none/unknown)."""
    return COST_READS.get(cost_fn or "", frozenset())


# up_z is read by the flip terminal penalty the DEFAULT (non-cost) path adds in
# mdp.check_termination — declared here so the K.5 trace covers the effective
# reward, not just the terms this fn returns (the CMDP path models it via COST_READS).
@reads("d_progress", "v_forward", "lateral", "half_width", "heading_err",
       "actions", "action_rate", "off_track", "up_z")
def deepracer(env: DeepRacerEnv) -> dict[str, torch.Tensor]:
    """Compute the built-in DeepRacer shaping: progress-dominated with stability.

    Declares ``reads`` (Part K.4) covering every signal the terms plus the flip
    terminal penalty read, so the K.5 build-time check can verify they are
    critic-visible; ``up_z`` is not a term this fn returns — it feeds the
    penalty ``mdp.check_termination`` adds on the default (non-cost) path.

    Args:
        env: The live DeepRacerEnv, providing the driving-direction-aware (N,)
            per-car state tensors (lateral, half_width, d_progress, v_forward,
            heading_err, actions, last_actions, dt) and the ``cfg`` dict
            (wheel_margin, max_speed) read here.

    Returns:
        A mapping from term name to its (N,) per-car reward tensor: progress,
        speed, centered, heading, steering, steering_sq, action_rate, and
        off_track. The weighted sum under the spec's ``reward_scales`` is the
        step reward; ``steering_sq`` is absent from the default scales, so it
        is off unless a spec scales it.
    """
    on_track = env.lateral.abs() < (env.half_width - env.cfg["termination"]["wheel_margin"])
    action_rate = -((env.actions - env.last_actions) ** 2).sum(dim=1) * env.dt
    ref_dt = env.cfg.get("reward", {}).get("action_rate_dt_ref")
    if ref_dt:
        # Not period-invariant on its own: for a smooth command |Δa|² grows
        # with the decision period squared, so the per-second penalty is
        # referenced to the 50 Hz period when control_dt_s is set (ADR 0005).
        action_rate = action_rate * (ref_dt / env.dt) ** 2
    return {
        "progress": env.d_progress,
        "speed": env.v_forward.clamp(0.0, env.cfg["action"]["max_speed"]) * env.dt,
        "centered": torch.exp(-((env.lateral / env.half_width.clamp(min=0.1)) ** 2)) * env.dt,
        "heading": -env.heading_err.abs() * env.dt,
        "steering": -env.actions[:, 0].abs() * env.dt,
        # quadratic (L2) steering effort, OFF by default (no default scale).
        # The linear term above charges a full-lock burst and a gentle
        # sustained turn the same for the same integrated steering; this one
        # charges full lock 4x a half-lock command, so it discourages
        # bang-bang steering (2026-10-12 car-timing eval: |steer| ~0.85).
        "steering_sq": -env.actions[:, 0] ** 2 * env.dt,
        "action_rate": action_rate,
        # negative like heading/steering: signs live in the TERM, scales stay
        # positive. (This was +1*dt until 2026-08: a positive scale *rewarded*
        # edge-riding at 4x the centered bonus — pinned by test_rewards.)
        "off_track": -(~on_track).float() * env.dt,
    }


@reads("d_progress", "v_forward", "lateral", "half_width", "heading_err",
       "actions", "action_rate", "off_track", "up_z")
def speed_target(env: DeepRacerEnv) -> dict[str, torch.Tensor]:
    """Built-in shaping with the speed term pulled toward a target speed.

    The reference comes from ``env.reward_params["target_speed"]`` (m/s), so
    the target is a spec-recorded constant a study can fix per front.

    Args:
        env: The live DeepRacerEnv, providing the same tensors ``deepracer``
            reads plus ``reward_params``.

    Returns:
        The built-in named terms with ``speed`` replaced by the negative
        absolute error against the target (times dt).

    Raises:
        ValueError: If ``reward_params`` carries no ``target_speed``.
    """
    if "target_speed" not in env.reward_params:
        raise ValueError(
            "the speed_target reward needs reward_params['target_speed'] (m/s)")
    terms = deepracer(env)
    target = float(env.reward_params["target_speed"])
    terms["speed"] = -(env.v_forward - target).abs() * env.dt
    return terms
