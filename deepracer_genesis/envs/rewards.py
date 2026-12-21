"""Swappable reward functions, written in plain torch and passed as parameters.

Each fn maps the env to named per-step (N,) terms weighted by ``reward_scales``,
or to a bare (N,) tensor that IS the step reward (see ``mdp.compute_reward``).

Reward + cost as combinations over the shared signal vocabulary (Part K.4): a
reward fn declares which :mod:`~deepracer_genesis.envs.signals` names it reads,
so the build-time learnability check (K.5) can verify the critic can see them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from . import rules

if TYPE_CHECKING:
    from .base_env import DeepRacerEnv

__all__ = [
    "REWARD_TERMS",
    "SPEED_BAND_DEFAULTS",
    "RewardFn",
    "cost_reads",
    "deepracer",
    "reads",
    "reward_reads",
    "speed_band",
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


# ---------------------------------------------------------------------------
# speed_band: the owner's trapezoid speed band, weighted inside the formula
# ---------------------------------------------------------------------------

#: Every constant :func:`speed_band` reads, with the owner's defaults. All of
#: them live in ``reward_params`` (hence in the spec hash and the HPO space);
#: nothing is a module-level constant the reward silently closes over.
SPEED_BAND_DEFAULTS: dict[str, float] = {
    "v_ref": 2.0,       # m/s: progress is worth 1 per step at or above this
    "w_prog": 1.0,      # per-metre progress, capped at 1 per control step
    "w_band": 0.5,      # trapezoid speed-band weight
    "w_centre": 0.3,    # track-relative centring weight
    "w_grip": 1.0,      # corner-entry grip-excess weight
    "w_rate": 0.05,     # longitudinal jerk (|a_t - a_{t-1}|) weight
    "w_lap": 10.0,      # bonus per clean completed lap
    "w_off": 10.0,      # terminal off-track penalty
    "a_max": 9.81,      # m/s^2: lateral grip the tyres can supply
    "v_lo": 1.5,        # m/s: bottom of the band plateau
    "v_hi": 2.5,        # m/s: top of the band plateau
    "v_cap": 3.0,       # m/s: above this the band pays nothing
    "band_floor": 0.3,  # band value at standstill and at v_cap
}


def speed_band_params(env: DeepRacerEnv) -> dict[str, float]:
    """Return the preset's constants from ``env.reward_params``, all required.

    Args:
        env: The live env holding ``reward_params``.

    Returns:
        Every name in :data:`SPEED_BAND_DEFAULTS` mapped to its float value.

    Raises:
        ValueError: If ``reward_params`` omits a name (so a preset can never
            fall back to a hidden constant).
    """
    missing = sorted(set(SPEED_BAND_DEFAULTS) - set(env.reward_params))
    if missing:
        raise ValueError(
            f"the speed_band reward needs reward_params missing {missing}; "
            f"every constant is an argument (see SPEED_BAND_DEFAULTS)")
    return {name: float(env.reward_params[name]) for name in SPEED_BAND_DEFAULTS}


def band_speed_value(v: torch.Tensor, *, v_lo: float, v_hi: float,
                     v_cap: float, floor: float) -> torch.Tensor:
    """Evaluate the trapezoid band ``r_speed(v)`` the preset's second term uses.

    Flat-topped: rises linearly from 0 at standstill to 1 at ``v_lo``, holds 1
    through ``v_hi``, tapers linearly to ``floor`` at ``v_cap``, and pays 0
    above ``v_cap`` (the hard "too fast" regime the taper warns about).

    Args:
        v: Forward speed (m/s), any shape.
        v_lo: Bottom of the plateau (m/s).
        v_hi: Top of the plateau (m/s).
        v_cap: Speed above which the band pays nothing (m/s).
        floor: Band value at standstill and at ``v_cap`` (fraction of 1).

    Returns:
        The band value, same shape as ``v``, in ``[0, 1]``.

    Raises:
        ValueError: If the band edges are not ordered ``0 < v_lo <= v_hi < v_cap``.
    """
    if not 0.0 < v_lo <= v_hi < v_cap:
        raise ValueError(
            f"speed_band needs 0 < v_lo <= v_hi < v_cap, got "
            f"v_lo={v_lo}, v_hi={v_hi}, v_cap={v_cap}")
    rise = floor * (v / v_lo).clamp(min=0.0, max=1.0)
    taper = floor + (1.0 - floor) * ((v_cap - v) / (v_cap - v_hi)).clamp(0.0, 1.0)
    value = torch.where(v < v_lo, rise, torch.where(v <= v_hi, torch.ones_like(v), taper))
    return torch.where(v <= v_cap, value, torch.zeros_like(v))


def _curvature_magnitude(env: DeepRacerEnv) -> torch.Tensor:
    """Return the local track curvature magnitude the reward terms read, 1/m.

    Args:
        env: The live env, holding either the ``curvature_ahead`` signal or the
            per-env track curvature table.

    Returns:
        ``(N,)`` ``|kappa|`` in 1/m.
    """
    curvature = env.signals["curvature_ahead"] if hasattr(env, "signals") else (
        getattr(env, "curvature_ahead", None))
    if curvature is None:
        curvature = env.track.curvature[env.track._ev, env.wp_idx]
    return curvature.abs()


def curvature_speed_target(env: DeepRacerEnv, *, a_eff: float,
                           kappa_floor: float, v_floor: float,
                           v_ceil: float,
                           source: str = "estimate") -> torch.Tensor:
    """Return the curvature-matched target speed ``v*(kappa)``, m/s.

    The same law as the deploy speed ceiling
    (:func:`~deepracer_genesis.envs.governor.curvature_ceiling`), so a reward
    that pays for ``v ~ v*(kappa)`` pays for exactly the speed the governor
    would allow.

    Args:
        env: The live env; a camera front publishes its estimate on
            ``env.perception_curvature`` (1/m) each observation.
        a_eff: Effective lateral acceleration, m/s^2.
        kappa_floor: Curvature floor of the law, 1/m.
        v_floor: Lowest target the law may ask for, m/s.
        v_ceil: Highest target the law may ask for, m/s.
        source: ``"estimate"`` (the CNN's published ``curv@1m``, falling back
            to the geometry when no front published one) or ``"truth"`` (the
            simulator's own curvature, a teacher/diagnosis setting).

    Returns:
        ``(N,)`` target speed in m/s.

    Raises:
        ValueError: If ``source`` is neither ``"estimate"`` nor ``"truth"``.
    """
    from deepracer_genesis.envs.governor import curvature_ceiling

    if source == "estimate":
        kappa = getattr(env, "perception_curvature", None)
        if kappa is None:
            kappa = _curvature_magnitude(env)
    elif source == "truth":
        kappa = _curvature_magnitude(env)
    else:
        raise ValueError(
            f"curvature_speed_target source must be 'estimate' or 'truth', "
            f"got {source!r}")
    return curvature_ceiling(kappa, a_eff=a_eff, kappa_floor=kappa_floor,
                             v_lo=v_floor, v_hi=v_ceil)


@dataclass
class _BandHistory:
    """One-step history ``speed_band`` needs and cannot read off the env.

    The env exposes the current step only, so the jerk term and the lap bonus
    need the previous control step's speed/acceleration and lap count. The
    buffers live on the env (one per env object) and are refreshed every call.

    Attributes:
        v_prev: Forward speed (m/s) at the previous control step.
        a_prev: Longitudinal acceleration (m/s^2) at the previous control step.
        laps_prev: Completed-lap count at the previous control step.
        n: Batch size the buffers were allocated for.
        device: Device the buffers live on.
    """

    v_prev: torch.Tensor
    a_prev: torch.Tensor
    laps_prev: torch.Tensor
    n: int
    device: torch.device


def _band_history(env: DeepRacerEnv) -> _BandHistory:
    """Return the per-env history buffers, allocating them on first use.

    Args:
        env: The live env the preset is being evaluated against.

    Returns:
        The env's :class:`_BandHistory`, reset when the batch or device changed.
    """
    n = int(env.v_forward.shape[0])
    device = env.v_forward.device
    hist = getattr(env, "_speed_band_history", None)
    if hist is None or hist.n != n or hist.device != device:
        hist = _BandHistory(
            v_prev=env.v_forward.detach().clone(),
            a_prev=torch.zeros_like(env.v_forward).detach(),
            laps_prev=env.laps.detach().clone(),
            n=n, device=device)
        env._speed_band_history = hist
    return hist


@reads("d_progress", "v_forward", "lateral", "half_width", "curvature_ahead",
       "off_track", "up_z")
def speed_band(env: DeepRacerEnv) -> torch.Tensor:
    """The owner's speed-band reward, weighted inside the formula.

    One step is the sum of six terms: capped per-metre progress, the speed
    band (a trapezoid by default, or a Gaussian when ``speed_shape='gauss'``),
    track-relative centring, a corner-entry grip-excess penalty, a
    longitudinal-jerk penalty and a per-clean-lap bonus, minus a terminal
    off-track penalty and an optional per-second time cost. Every weight and
    every envelope edge comes from ``reward_params`` (see
    :data:`SPEED_BAND_DEFAULTS`), so the reward is searched through
    ``reward_params`` and needs no ``reward_scales``.

    The Gaussian shape is the anti-crawl option: on the trapezoid's flat
    plateau the per-lap band payout scales as ``1/v`` (a slower car takes more
    steps for the same lap), so the bottom of the band pays more per lap than
    the top. ``r_speed = exp(-((v - v_star) / sigma)^2)`` is unimodal, so the
    per-lap payout peaks at ``v_star`` instead. ``w_time_s`` (reward units per
    second, applied as ``w_time_s * dt`` per step) additionally prices
    duration; see the README of the study that calibrated it.

    ``speed_shape="curv"`` is the adaptive variant: the peak is not a constant
    but ``v*(kappa) = clip(sqrt(a_eff / max(|kappa|, kappa_floor)), v_floor,
    v_ceil)`` — the same law the deploy speed ceiling applies — so the reward
    pays for the curvature-matched speed instead of a fixed one. By default
    ``kappa`` is the front's own published estimate
    (``env.perception_curvature``, a frozen camera CNN's ``curv@1m``), which is
    what the policy can know; ``target_from="truth"`` switches it to the
    simulator's geometry for a teacher/diagnosis run. The grip term below keeps
    reading the true geometry whatever the band's shape.

    The jerk term reads the env's previous control step through
    :class:`_BandHistory`; a row's first step after a respawn reports zero jerk
    (the respawn is not a manoeuvre). The lap bonus pays once on the step the
    count increments, and only if that step is on track. The off-track penalty
    fires on the step the car leaves the road (the same predicate
    ``mdp.check_termination`` uses), so a spec running this preset should set
    ``crash_penalty=0`` to avoid charging the exit twice.

    Args:
        env: The live env, providing ``d_progress``, ``v_forward``, ``lateral``,
            ``half_width``, ``half_width_term``, ``curvature_ahead``, ``laps``,
            ``episode_length_buf``, ``dt``, ``cfg`` and ``reward_params``.
            Optional params: ``speed_shape`` (``"trapezoid"`` default or
            ``"gauss"``), ``v_star`` (Gaussian peak, default ``v_ref``),
            ``sigma`` (Gaussian width, default 0.6) and ``w_time_s``
            (per-second time cost, default 0.0 = off).

    Returns:
        The (N,) step reward itself (verbatim: no ``reward_scales`` involved).

    Raises:
        ValueError: If ``reward_params`` is missing a constant, or the band
            edges are not ordered ``0 < v_lo <= v_hi < v_cap``.
    """
    p = speed_band_params(env)
    v = env.v_forward
    dt = env.dt

    progress = torch.minimum(env.d_progress / (p["v_ref"] * dt),
                             torch.ones_like(env.d_progress))
    # anti-crawl opt-in: a Gaussian band replaces the flat plateau, and a
    # per-second time cost prices the duration a slower policy spends.
    shape = str(env.reward_params.get("speed_shape", "trapezoid"))
    v_star: torch.Tensor | None = None
    if shape == "trapezoid":
        band = band_speed_value(v, v_lo=p["v_lo"], v_hi=p["v_hi"],
                               v_cap=p["v_cap"], floor=p["band_floor"])
    elif shape == "gauss":
        peak = float(env.reward_params.get("v_star", p["v_ref"]))
        sigma = float(env.reward_params.get("sigma", 0.6))
        if not sigma > 0.0:
            raise ValueError(f"speed_band sigma must be > 0, got {sigma}")
        band = torch.exp(-(((v - peak) / sigma) ** 2))
    elif shape == "curv":
        # Curvature-matched target (the adaptive arm): the peak of the band
        # follows v*(kappa) instead of sitting at a constant speed, so the
        # per-lap payout peaks at the geometry's own speed. Read from the
        # front's published estimate by default — what the policy can know —
        # with "truth" as the teacher/diagnosis setting.
        sigma = float(env.reward_params.get("sigma", 0.5))
        if not sigma > 0.0:
            raise ValueError(f"speed_band sigma must be > 0, got {sigma}")
        v_star = curvature_speed_target(
            env,
            a_eff=float(env.reward_params.get("a_eff", 2.0)),
            kappa_floor=float(env.reward_params.get("kappa_floor", 0.02)),
            v_floor=float(env.reward_params.get("v_floor", p["v_lo"])),
            v_ceil=float(env.reward_params.get("v_ceil", p["v_hi"])),
            source=str(env.reward_params.get("target_from", "estimate")))
        band = torch.exp(-(((v - v_star) / sigma) ** 2))
    else:
        raise ValueError(
            f"speed_band speed_shape must be 'trapezoid', 'gauss' or 'curv', "
            f"got {shape!r}")
    w_time_s = float(env.reward_params.get("w_time_s", 0.0))
    centre = torch.exp(-((env.lateral / env.half_width.clamp(min=0.1)) ** 2))

    grip_excess = (v ** 2 * _curvature_magnitude(env) / p["a_max"] - 1.0).clamp(min=0.0)

    hist = _band_history(env)
    fresh = env.episode_length_buf <= 1          # first step after a respawn
    accel = (v.detach() - hist.v_prev) / dt
    jerk = (accel - hist.a_prev).abs() * (~fresh).float()
    accel = accel * (~fresh).float()
    lap_done = ((env.laps.detach() - hist.laps_prev) > 0.5) & (~fresh)

    margin = float(env.cfg["termination"].get("off_track_margin", 0.0))
    off = rules.is_off_track(env.lateral, env.half_width_term, margin)
    clean_lap = lap_done & (~off)

    hist.v_prev = v.detach().clone()
    hist.a_prev = accel.detach().clone()
    hist.laps_prev = env.laps.detach().clone()

    return (p["w_prog"] * progress
            + p["w_band"] * band
            + p["w_centre"] * centre
            - p["w_grip"] * grip_excess
            - p["w_rate"] * jerk
            + p["w_lap"] * clean_lap.float()
            - p["w_off"] * off.float()
            - w_time_s * dt)
