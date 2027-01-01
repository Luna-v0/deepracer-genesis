"""Frozen ExperimentSpec value the `>>` DSL builds, hashed by content into a
run id (identical configs share a run dir; runs retrain and overwrite)."""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Literal, Sequence

from ..configs.cfgs import (
    CAMERA_LINK_TILT_DEG,
    DEFAULT_CAMERA_PITCH_DEG,
    DEFAULT_CONTROL_DT_S,
    SIM_DT,
)
from ..crn import START_STOP_KNOBS
from ..physics.limits import MAX_SPEED, MAX_STEERING_DEG, MIN_SPEED

if TYPE_CHECKING:
    from ..envs.features import FeatureSet
    from ..envs.rewards import RewardFn


def _json_default(o):
    """Record a pluggable callable/class by its name so the spec dump stays
    JSON and the run-dir id stays stable."""
    return getattr(o, "__qualname__", None) or getattr(o, "__name__", None) or repr(o)


# Per-key values that leave the physics/geometry/mount DR inert: the builder
# seeds cfg["rand"] from this and knob-compat validation uses it to tell "the
# stage's neutral default" apart from "an actually-activated knob" (the physics
# stage always emits every key, neutral or not).
NEUTRAL_PHYSICS = {
    "friction_range": (1.0, 1.0),
    "mass_shift_kg": 0.0,
    "com_shift_m": 0.0,
    "steer_kp_scale": (1.0, 1.0),
    "wheel_kv_scale": (1.0, 1.0),
    "armature_range": (0.0, 0.0),
    "track_width_scale": (1.0, 1.0),
}


def _obs_noise_active(value) -> bool:
    """Return True when ``EnvSpec.obs_noise`` enables non-zero noise."""
    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        return len(value) == 2 and float(value[1]) > 0.0
    return float(value) > 0.0


def _direction_active(value) -> bool:
    """Return True when ``EnvSpec.random_direction`` enables direction flips."""
    if isinstance(value, bool):
        return value
    return isinstance(value, (int, float)) and float(value) > 0.0


def _spec_route_value(spec: ExperimentSpec, container: str, leaf: str):
    """Read one DR value from the spec by its catalog ``target`` route.

    Args:
        spec: The experiment spec to read.
        container: Catalog route container (``"env"``, ``"obs_dr"``,
            ``"action_dr"``, or a dotted ``obs_dr`` sub-container such as
            ``"obs_dr.physics"``).
        leaf: Field name inside that container.

    Returns:
        The spec's value for the route, or None when the container/field is
        absent from this spec.
    """
    if container == "env":
        return None if spec.env is None else getattr(spec.env, leaf, None)
    if container == "obs_dr":
        return getattr(spec.obs_dr, leaf, None)
    if container == "action_dr":
        return getattr(spec.action_dr, leaf, None)
    if container.startswith("obs_dr."):
        sub = container.rsplit(".", 1)[1]
        return getattr(spec.obs_dr, sub, {}).get(leaf)
    return None


def _spec_with_route(spec: ExperimentSpec, container: str, leaf: str,
                     value) -> ExperimentSpec:
    """Return a copy of ``spec`` with one DR value written at its catalog route.

    Args:
        spec: The experiment spec to copy.
        container: Catalog route container (see :func:`_spec_route_value`).
        leaf: Field name inside that container.
        value: Value to write.

    Returns:
        The updated spec (the original is untouched; all slices are frozen).
    """
    if container == "env":
        return replace(spec, env=replace(spec.env, **{leaf: value}))
    if container == "obs_dr":
        return replace(spec, obs_dr=replace(spec.obs_dr, **{leaf: value}))
    if container == "action_dr":
        return replace(spec, action_dr=replace(spec.action_dr, **{leaf: value}))
    sub = container.rsplit(".", 1)[1]
    d = dict(getattr(spec.obs_dr, sub))
    d[leaf] = value
    return replace(spec, obs_dr=replace(spec.obs_dr, **{sub: d}))


def strip_dr(spec: ExperimentSpec,
             keep: Sequence[str] | None = None) -> ExperimentSpec:
    """Return a copy of ``spec`` with DR stripped, minus the knobs named in ``keep``.

    Every DR slice (``obs_dr``, ``action_dr``, ``env.obs_noise``,
    ``env.random_direction``) is reset to its nominal value first, then the
    catalog knobs named in ``keep`` are written back at their spec values. That
    makes the holdout condition-aware: a study whose condition IS a randomised
    knob (e.g. ``direction``) evaluates the same condition every arm trains
    under, while the knobs the study leaves nominal stay nominal.

    ``keep=None`` reads :attr:`EvalConfig.keep_dr` — the spec-level setting that
    ``ExperimentSpec.id()`` hashes — so the evaluation condition travels with
    the run record instead of being a call-site decision.

    Args:
        spec: The experiment spec to strip.
        keep: Catalog knob names to keep active (``("*",)`` keeps every knob
            the spec activates). None reads ``spec.eval.keep_dr``; the empty
            tuple reproduces the all-nominal holdout exactly.

    Returns:
        A nominal-conditions copy of ``spec``, with the kept knobs still active.

    Raises:
        SpecError: If a name in ``keep`` is not a catalog knob, or names a knob
            that has no spec route (so it could never be re-applied).
    """
    keep = tuple(spec.eval.keep_dr if keep is None else keep)
    if keep == ("*",):
        return spec          # the whole training condition, also knobs without a route
    env = (replace(spec.env, obs_noise=None, random_direction=False)
           if spec.env is not None else None)
    # the steering response and the car's nominal lens are the car itself,
    # not randomisation, so they stay
    lens = getattr(spec.obs_dr, "car_lens", None)
    car_obs = ObsDRSpec(car_lens=dict(lens) if lens else None)
    car = ActionDRSpec(steer_curve=getattr(spec.action_dr, "steer_curve", None))
    nominal = replace(spec, env=env, obs_dr=car_obs, action_dr=car)
    if not keep:
        return nominal
    from ..randomization.catalog import BY_NAME

    unknown = [name for name in keep if name not in BY_NAME]
    if unknown:
        raise SpecError(
            "%s: keep_dr names unknown DR knob(s) %s; known knobs: %s"
            % ("strip_dr", unknown, sorted(BY_NAME)))
    out = nominal
    for name in keep:
        knob = BY_NAME[name]
        if knob.target is None:
            raise SpecError(
                "keep_dr names knob %r, which has no spec route (target=None), "
                "so it cannot be kept active at evaluation" % name)
        container, leaf = knob.target
        value = _spec_route_value(spec, container, leaf)
        if value is None:
            continue
        out = _spec_with_route(out, container, leaf, value)
    return out


def _is_neutral(leaf: str, value) -> bool:
    """True when ``value`` for a ``rand.*`` leaf equals its inert default.

    Args:
        leaf: The ``cfg["rand"]`` key (e.g. ``"friction_range"``).
        value: The value the spec carries for it (tuple/list/scalar).

    Returns:
        Whether applying this value is a no-op (so compat checks skip it).
    """
    neutral = NEUTRAL_PHYSICS.get(leaf)
    if neutral is None:
        return False
    v = tuple(value) if isinstance(value, (list, tuple)) else value
    return v == neutral


def active_knobs(spec: ExperimentSpec) -> list[tuple]:
    """Resolve every DR knob this spec activates to its catalog entry.

    The spec's DR containers are stringly-keyed dicts; this is the single
    place mapping them onto ``randomization.catalog`` entries, so a typo
    fails loudly here instead of silently sampling nothing at runtime.

    Args:
        spec: The experiment spec being validated.

    Returns:
        ``(knob, value)`` pairs for every activated catalog knob. Falsy values
        and physics values equal to their :data:`NEUTRAL_PHYSICS` default are
        not activations (the physics stage always emits every key).

    Raises:
        SpecError: If a DR dict carries a key no catalog knob claims.
    """
    from ..randomization.catalog import BY_NAME, CATALOG

    image = {k.cfg_key.rsplit(".", 1)[1]: k for k in CATALOG
             if k.cfg_key.startswith("obs_dr.image_aug.")}
    physics = {k.cfg_key.rsplit(".", 1)[1]: k for k in CATALOG
               if k.cfg_key.startswith("rand.")
               and k.layer in ("physics", "geometry")}
    action = {k.cfg_key.rsplit(".", 1)[1]: k for k in CATALOG
              if k.cfg_key.startswith("action_dr.")}
    active: list[tuple] = []

    def resolve(dct: dict, table: dict, what: str) -> None:
        unknown = sorted(set(dct) - set(table))
        if unknown:
            raise SpecError(
                "%s has unknown key(s) %s (they would be silently ignored at "
                "runtime); known keys: %s" % (what, unknown, sorted(table)))
        active.extend((table[k], v) for k, v in dct.items()
                      if v and not _is_neutral(table[k].cfg_key.rsplit(".", 1)[1], v))

    resolve(spec.obs_dr.image_aug, image, "obs_dr.image_aug")
    resolve(spec.obs_dr.physics, physics, "obs_dr.physics")
    resolve(spec.obs_dr.camera_jitter,
            {"pitch_deg": BY_NAME["camera_pitch_jitter"],
             "pos_m": BY_NAME["camera_pos_jitter"],
             "fov_deg": BY_NAME["camera_fov_range"],
             "height_m": BY_NAME["camera_mount_height"]}, "obs_dr.camera_jitter")
    resolve(spec.obs_dr.appearance,
            {"world_color": BY_NAME["world_color"]}, "obs_dr.appearance")
    resolve(spec.obs_dr.env_map,
            {"tint": BY_NAME["env_map_tint"],
             "multiplier": BY_NAME["env_map_multiplier"]}, "obs_dr.env_map")
    if spec.obs_dr.pixel_noise:
        active.append((BY_NAME["pixel_noise"], spec.obs_dr.pixel_noise))
    if spec.obs_dr.car_lens_f_range is not None:
        active.append((BY_NAME["car_lens_f_range"], spec.obs_dr.car_lens_f_range))
    if spec.obs_dr.car_lens_k1_range is not None:
        active.append((BY_NAME["car_lens_k1_range"], spec.obs_dr.car_lens_k1_range))
    if spec.env is not None and _obs_noise_active(spec.env.obs_noise):
        active.append((BY_NAME["obs_noise"], spec.env.obs_noise))
    if spec.env is not None and _direction_active(spec.env.random_direction):
        active.append((BY_NAME["direction"], spec.env.random_direction))
    for leaf, knob in action.items():
        value = getattr(spec.action_dr, leaf)
        if value:
            active.append((knob, value))
    return active


#: Back-compatible private alias: the resolver predates being public API.
_active_knobs = active_knobs


def _range_pair(value, what: str) -> tuple[float, float]:
    """Parse a DR range value as a ``(lo, hi)`` float pair for validation.

    Args:
        value: The pair to parse (stringly-dict value; any 2-element
            sequence of numbers).
        what: Full SpecError message prefix naming the field.

    Returns:
        The parsed ``(lo, hi)`` floats.

    Raises:
        SpecError: If ``value`` is not a 2-element numeric pair.
    """
    try:
        if isinstance(value, (str, bytes)) or len(value) != 2:
            raise TypeError
        return float(value[0]), float(value[1])
    except (TypeError, ValueError):
        raise SpecError(f"{what}; got {value!r}") from None


class SpecError(ValueError):
    """A structurally or semantically invalid experiment declaration."""


def _steps_of(period_s: float, base_s: float, what: str, unit: str) -> int:
    """Return ``period_s / base_s`` as a whole number of ``unit``.

    Args:
        period_s: The period being resolved, in seconds.
        base_s: The base period it must be a multiple of, in seconds.
        what: Spec field name for the error message.
        unit: Name of the base unit for the error message.

    Raises:
        SpecError: If ``period_s`` is not a positive whole multiple of ``base_s``.
    """
    if not isinstance(period_s, (int, float)) or isinstance(period_s, bool) \
            or period_s <= 0:
        raise SpecError(f"{what} must be a positive number of seconds; "
                        f"got {period_s!r}")
    ratio = period_s / base_s
    steps = round(ratio)
    if steps < 1 or abs(ratio - steps) > 1e-6:
        raise SpecError(
            f"{what}={period_s} s is not a whole number of {unit} "
            f"({base_s} s): {ratio:.4f}; pick a multiple of {base_s} s")
    return steps


def control_decimation(control_dt_s: float, sim_dt: float = SIM_DT) -> int:
    """Return the physics substeps per decision for a control period.

    Args:
        control_dt_s: The policy decision period in seconds.
        sim_dt: The physics step in seconds.

    Returns:
        ``control_dt_s / sim_dt`` as an integer.

    Raises:
        SpecError: If the period is not a positive whole multiple of ``sim_dt``.
    """
    return _steps_of(control_dt_s, sim_dt, "control_dt_s", "physics steps")


def frame_stride(frame_interval_s: float, control_dt_s: float) -> int:
    """Return the control steps between stacked frames for a frame interval.

    Args:
        frame_interval_s: Spacing of stacked camera frames in seconds.
        control_dt_s: The policy decision period in seconds.

    Returns:
        ``frame_interval_s / control_dt_s`` as an integer.

    Raises:
        SpecError: If the interval is not a positive whole multiple of the
            control period.
    """
    return _steps_of(frame_interval_s, control_dt_s, "frame_interval_s",
                     "control periods")


def control_period_s(env: EnvSpec) -> float:
    """Return the decision period an env spec trains at, in seconds.

    Args:
        env: The env spec (``control_dt_s`` None means the 50 Hz default).

    Returns:
        ``env.control_dt_s`` or the config default.
    """
    return (DEFAULT_CONTROL_DT_S if env.control_dt_s is None
            else float(env.control_dt_s))


def frame_interval_s_of(env: EnvSpec) -> float:
    """Return the stacked-frame spacing an env spec trains at, in seconds.

    Args:
        env: The env spec (``frame_interval_s`` None means one control period).

    Returns:
        ``env.frame_interval_s`` or the control period.
    """
    return (control_period_s(env) if env.frame_interval_s is None
            else float(env.frame_interval_s))


def camera_tilt_deg_of(env: EnvSpec) -> float:
    """Return the downward tilt below horizontal an env spec's camera trains at.

    Args:
        env: The env spec (``camera_tilt_deg`` None means the cfg default).

    Returns:
        ``env.camera_tilt_deg``, or the tilt the default link-relative cfg
        pitch gives (``CAMERA_LINK_TILT_DEG - DEFAULT_CAMERA_PITCH_DEG``, 5).
    """
    if env.camera_tilt_deg is not None:
        return float(env.camera_tilt_deg)
    return CAMERA_LINK_TILT_DEG - DEFAULT_CAMERA_PITCH_DEG


def action_caps(env: EnvSpec) -> dict[str, float]:
    """Return the physical action caps an env spec trains with.

    The one source for both the sim config and the exported model card/metadata.

    Args:
        env: The env spec (``max_speed`` None means the physics default).

    Returns:
        ``max_steering_deg``, ``min_speed`` and ``max_speed``, keyed as in the
        sim config's ``action`` section.
    """
    # Only max_speed has a spec knob; the floor and the steering cap are the
    # physics defaults for every run (a min_speed knob would land here).
    return {
        "max_steering_deg": MAX_STEERING_DEG,
        "min_speed": MIN_SPEED,
        "max_speed": MAX_SPEED if env.max_speed is None else env.max_speed,
    }


VALID_COST_FNS = ("offtrack", "offtrack_or_overspeed", "crash")

#: checkpoint retention policies (``EvalConfig.keep_checkpoints``)
KEEP_CHECKPOINTS = ("best_last", "all")

#: eval metrics that may pick ``model_best.pt`` — all higher-is-better
BEST_METRICS = ("mean_progress_m", "mean_return", "completion_rate",
                "mean_laps", "mean_speed_mps")

#: ``EvalConfig`` fields that shape run OUTPUT, never training — hash-exempt
_OUTPUT_ONLY_EVAL = ("telemetry_envs", "keep_checkpoints", "best_metric")

#: ``EnvSpec`` fields added after launch: absent from ``id()`` while None, so
#: pre-existing hashes and run dirs stay valid (absent == the old default)
HASH_EXEMPT_ENV_WHEN_NONE = ("crash_penalty", "episode_length_s", "max_laps",
                             "laps_target", "v_floor",
                             "control_dt_s", "frame_interval_s",
                             "camera_tilt_deg", "look", "obs_noise")
#: ``ObsDRSpec`` fields added after launch: absent from ``id()`` while None, so
#: pre-existing hashes and run dirs stay valid (ADR 0013)
HASH_EXEMPT_OBS_DR_WHEN_NONE = (
    "car_lens", "car_lens_f_range", "car_lens_k1_range",
)
#: ``ActionDRSpec`` timing fields: absent from ``id()`` while unset (falsy)
HASH_EXEMPT_ACTION_DR_WHEN_UNSET = (
    "latency_ms", "latency_jitter_ms", "decision_drop",
    # steering asymmetry + throttle curve (2026-10-17 calibration round):
    # added after launch, so pre-existing run hashes stay stable while unset
    "steer_asym_ratio_range", "steer_asym_trim", "steer_asym_symmetric_frac",
    "throttle_scale", "throttle_deadband",
    # measured steering response + per-episode curve/drive DR (2026-12-21)
    "steer_curve",
    "steer_curve_left_gain", "steer_curve_right_gain", "steer_curve_offset_deg",
    "throttle_mps_per_unit", "throttle_deadband_range",
    # slow start and rolling stop of the wheel-speed target (ADR 0012)
    "throttle_accel_limit", "throttle_decel_limit", "throttle_start_delay_s")


@dataclass(frozen=True)
class EnvSpec:
    """The simulator slice of the spec (filled by an Environment stage).

    Attributes:
        modality: whether the env yields camera images or feature vectors.
        render: which renderer backs a camera env (or none for feature envs).
        resolution: rendered image width/height.
        fov: camera field of view in degrees (vertical, as Genesis defines it).
        camera_tilt_deg: downward tilt of the onboard camera below horizontal,
            in degrees (None = the cfg default: 5 deg down).
        look: opt-in Madrona look (``envs/look.py`` LOOKS, e.g. "calibrated"):
            fixed exposure, sky and camera response applied to every frame
            before the DR chain (None = the plain render).
        lookahead_k: number of upcoming waypoints exposed to the policy.
        feature_set: FeatureSet subclass to assemble the state, or None for the default.
        feature_params: tuning knobs (horizons, history lengths) for the feature set.
        obs_routing: per-signal actor/critic routing (Part K.3), or None for the
            single ``state`` vector.
        obs_noise: Per-episode Gaussian std (scalar or ``(lo, hi)`` range)
            added to the actor's state vector, or None for off.
        tracks: track names the env trains across.
        num_envs: parallel environment count.
        max_speed: action-cap speed in m/s, or None for the physics default.
        random_start: randomize spawn waypoint and lateral/yaw offset per episode.
        random_direction: flip driving direction (CW/CCW) per episode;
            ``False``/``0.0`` = nominal (+1), ``True``/``0.5`` = 50/50 flip,
            or a probability in ``[0, 1]``.
        reward: reward callable, or None for the built-in default.
        reward_scales: per-term scale overrides for the reward.
        reward_params: constants the reward fn reads via ``env.reward_params``.
        crash_penalty: terminal off-track/flip penalty override (None = -10.0).
        episode_length_s: episode time limit override in seconds (None = 30.0).
        max_laps: truncate the episode after N completed laps (None = endless).
        laps_target: terminate SUCCESSFULLY once N full lap lengths have been
            driven cleanly (None = off; an off-track exit still ends early).
        v_floor: conservative pace floor (m/s) for the per-track time guard a
            ``laps_target`` derives (None = 1.2 m/s).
        control_dt_s: policy decision period in seconds, a whole multiple of
            the 0.01 s physics step (None = the 0.02 s / 50 Hz default).
        frame_interval_s: spacing of the stacked camera frames in seconds, a
            whole multiple of the control period (None = one control period).
        wheel_speeds: "rolling" drives each wheel at its own rolling speed;
            "equal" is the drive before ADR 0015, kept to reproduce old runs.
        emits_cost: whether the env produces a cost signal for SafeRL.
        cost_fn: which cost function to emit.
        cost_budget: per-episode cost budget.
        backend: Genesis compute backend ("gpu" or "cpu") — Part M.
        view: interactive/offscreen view renderer ("none"/"gui"/"spectator"/
            "topdown") — Part M.
    """

    modality: Literal["camera", "feature"]
    render: Literal["madrona", "nyx", "none"] = "none"
    backend: Literal["gpu", "cpu"] = "gpu"
    view: Literal["none", "gui", "spectator", "topdown"] = "none"
    realtime_factor: float = 1.0   # viewer pacing (view="gui"); <=0 = uncapped
    resolution: tuple[int, int] = (160, 120)
    fov: float = 90.0
    # total downward camera tilt; the builder turns it into the cfg's
    # link-relative vision.camera_pitch_deg (= 15 - tilt). The per-env pitch DR
    # is the camera_jitter "pitch_deg" +/- around it. Excluded from id() when None.
    camera_tilt_deg: float | None = None
    # opt-in Madrona look (envs/look.py); excluded from id() when None
    look: str | None = None
    max_speed: float | None = None
    # camera frames stacked along channels (1 = single frame). Gives the
    # actor temporal context (ego-velocity is unobservable from one frame);
    # stack order oldest-first, fresh episodes prime by repeating the first
    # frame — both mirrored exactly by the car node (deployment contract).
    # Default 4 per the maintainer's ruling (matches AWS/dr-gym precedent).
    frame_stack: int = 4
    lookahead_k: int = 10
    # the FeatureSet subclass the env assembles (envs/features.py): None keeps
    # the default ClassicFeatures (waypoint lookahead); PerceptionFeatures gives
    # the sim2real CNN targets + error channels. feature_params tunes it.
    feature_set: type[FeatureSet] | None = None
    feature_params: dict = field(default_factory=dict)
    # per-signal actor/critic obs routing (Part K.3). None = the single "state"
    # vector (default). When set:
    #   {"base": (block names...), "actor": sel, "critic": sel}
    # where each sel is a subset of base or ("*",) (= all base blocks). The env
    # then emits distinct "obs_actor"/"obs_critic" vectors instead of "state" —
    # the vector-mode privileged-critic analogue (critic sees a superset). On a
    # camera env they ride beside "camera" (a camera policy's proprioception;
    # training only — the exporter takes camera-only actors).
    obs_routing: dict | None = None
    # Per-episode Gaussian std (scalar or (lo, hi) range) added to the actor's
    # state vector at obs assembly (base_env._post_physics). None = off;
    # hash-exempt at that default so pre-existing spec ids and run dirs stay valid.
    obs_noise: float | tuple[float, float] | None = None
    tracks: tuple[str, ...] = ("reinvent_base",)
    num_envs: int = 512
    # spawn randomization: every episode starts at a random waypoint with
    # lateral/yaw noise; laps are measured by cumulative progress from the
    # spawn, so a "completed lap" ends back at that same random location
    random_start: bool = True
    # per-episode driving direction DR (CW vs CCW): False/0.0 = nominal (+1),
    # True/0.5 = 50/50 flip, or any flip probability in [0, 1]; heading /
    # progress / lookahead observations follow the chosen direction
    random_direction: bool | float = False
    # reward: a reward CALLABLE (envs/rewards.py: env -> {term: (N,) tensor},
    # or -> a bare (N,) reward tensor) + scale overrides. None keeps the
    # built-in `deepracer` default. The fn's NAME is recorded in the run-dir
    # id (not its body); runs always retrain.
    reward: RewardFn | None = None
    reward_scales: dict = field(default_factory=dict)
    # spec-hashed constants the reward fn reads via `env.reward_params` — the
    # searchable/recorded home for what would otherwise be closure constants.
    # Excluded from id() when empty so pre-existing content hashes are stable.
    reward_params: dict = field(default_factory=dict)
    # terminal crash penalty override (P11.c) — searchable like any weight.
    # None keeps the config default (-10.0) and is excluded from id() so
    # pre-existing content hashes are stable. Ignored under emits_cost (the
    # CMDP path constrains crashes instead of penalizing them).
    crash_penalty: float | None = None
    # episode time limit override (P3): long tracks (arctic_open 42 m, Albert
    # 51 m) are unwinnable in the 30 s default. None keeps the config default
    # and is excluded from id() so pre-existing content hashes are stable.
    episode_length_s: float | None = None
    # lap-quota episode end: N truncates the episode once `laps >= N` (a
    # bootstrapped truncation like the time cap — no penalty), None keeps the
    # endless default. Excluded from id() when None (hash-stable).
    max_laps: int | None = None
    # lap-target episode end (success): N terminates the episode once N full
    # lap lengths have been driven cleanly — a true terminal, never a timeout.
    # An off-track exit still ends the episode early. Excluded from id() when
    # None (hash-stable).
    laps_target: int | None = None
    # pace floor (m/s) the derived per-track time guard divides by; None keeps
    # the 1.2 m/s default and is excluded from id() (hash-stable).
    v_floor: float | None = None
    # control timing (ADR 0005): the decision period the policy acts at, and
    # the spacing of the frames it sees stacked. Both are whole multiples of
    # their base (physics step / control period) and both are excluded from
    # id() when None, so pre-existing content hashes are stable. The frame
    # interval is a deployment contract: dataset, CNN checkpoint, env stack
    # and model card all carry the same value.
    control_dt_s: float | None = None
    frame_interval_s: float | None = None
    # wheel drive (ADR 0015). "equal" is excluded from id(): a spec from before the
    # field drove that way, so its id must name that car and not the new one.
    wheel_speeds: Literal["rolling", "equal"] = "rolling"
    emits_cost: bool = False
    cost_fn: str | None = None
    cost_budget: float | None = None

    @property
    def effective_renderer(self) -> str | None:
        """The renderer that will actually back this env's camera, or None.

        The single source of truth for renderer resolution, mirrored by
        ``Builder.sim_cfg``: feature envs render nothing; camera envs on the
        CPU backend always fall to the per-env rasterizer (cpu wins over an
        explicit ``render='nyx'``, matching the builder's branch order);
        otherwise ``render`` picks Nyx or Madrona.

        Returns:
            ``"madrona"``, ``"nyx"``, or ``"rasterizer"`` for camera envs;
            ``None`` for feature envs.
        """
        if self.modality != "camera":
            return None
        if self.backend == "cpu":
            return "rasterizer"
        return "nyx" if self.render == "nyx" else "madrona"


@dataclass(frozen=True)
class ObsDRSpec:
    """Observation-side domain randomization applied at reset/render.

    Attributes:
        image_aug: image augmentation settings for the rendered observation.
        camera_jitter: per-env camera pose/intrinsics DR: ``pitch_deg`` and
            ``pos_m`` mount jitter, ``fov_deg`` a vertical-FOV ``(lo, hi)``.
        physics: physics parameter overrides applied env-side at reset.
        appearance: per-env, per-episode color remap of the rendered scene.
        pixel_noise: gaussian per-pixel noise scale added in the render path
            (0 = off); the catalogued ``vision.pixel_noise`` visual knob.
    """

    image_aug: dict = field(default_factory=dict)
    camera_jitter: dict = field(default_factory=dict)
    physics: dict = field(default_factory=dict)   # applied env-side at reset
    # per-env, per-episode color remap of the rendered observation
    # ({"world_color": strength}); see DomainRandomizationTrackAppearance
    appearance: dict = field(default_factory=dict)
    pixel_noise: float = 0.0                       # gaussian render-path noise
    # Part P.1: per-env Nyx sky DR ({"tint": (lo,hi), "multiplier": (lo,hi)}),
    # baked at scene.build() -> per-env-fixed (per run), not per-episode.
    env_map: dict = field(default_factory=dict)
    # Real-car fisheye lens remap (ADR 0013): nominal lens dict
    # {"f": px@640x480, "k1": <=0, "render_scale": >=1.0} (kept by strip_dr)
    # and optional per-episode ranges around it (stripped by strip_dr).
    car_lens: dict | None = None
    car_lens_f_range: tuple[float, float] | None = None
    car_lens_k1_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class EncoderSpec:
    """Optional feature-encoder stage inserted between env and policy.

    Attributes:
        kind: which encoder to apply (none or a frozen CNN).
        checkpoint: path to the pretrained encoder weights.
        output_dim: dimensionality of the encoded feature vector.
        layer: which network layer to tap for features.
        out_key: observation key under which encoded features are exposed.
    """

    kind: Literal["none", "frozen_cnn"] = "none"
    checkpoint: str | None = None
    output_dim: int | None = None
    layer: str | None = None
    out_key: str = "encoded"


@dataclass(frozen=True)
class PolicySpec:
    """The policy/network slice of the spec (filled by a Policy stage).

    Attributes:
        actor_keys: observation keys the actor consumes.
        critic_keys: observation keys the critic consumes.
        cnn: CNN config, or None for a pure vector policy.
        mlp: MLP head configuration.
        actions: discrete (steer, speed) action list, or None for continuous.
    """

    actor_keys: tuple[str, ...]
    critic_keys: tuple[str, ...]
    cnn: dict | None = None               # None => pure vector policy
    mlp: dict = field(default_factory=dict)
    # None => continuous TanhNormal over [steer, speed] in [-1, 1]^2 (default).
    # A tuple of (steer, speed) pairs => DISCRETE Categorical policy over that
    # action list — the original AWS DeepRacer action-space style.
    actions: tuple | None = None
    # Overrides merged into the rsl-rl distribution_cfg (e.g. init_std,
    # std_range, learn_std). Needed because the unbounded learned std is
    # bistable on the camera task: entropy_coef=0.01 explodes it (18+),
    # <=0.001 collapses it (0.02) — a std_range ceiling gives entropy a
    # stable operating point. None => backend defaults.
    distribution: dict | None = None


@dataclass(frozen=True)
class ActionDRSpec:
    """Action-side domain randomization for continuous policies.

    The noise and the steering asymmetry perturb the actuated command only;
    the policy is observed and penalised on the command it chose (only the
    legacy ``delay_steps`` changes what the features read). Car-measured
    values and their sources: docs/reference/calibration.md.

    Attributes:
        steer_noise: magnitude of noise added to the steering action.
        speed_noise: magnitude of noise added to the speed action.
        delay_steps: number of steps to delay applied actions (legacy: the
            features read the delayed command; prefer ``latency_ms``).
        latency_ms: per-episode command latency range ``(lo, hi)`` in ms, or
            None; resolved to whole 10 ms physics substeps.
        latency_jitter_ms: uniform ``±`` jitter on each decision's latency.
        decision_drop: per-decision probability the command is dropped and
            the previous one holds one more period.
        steer_asym_ratio_range: per-episode left/right steering-gain ratio
            ``(lo, hi)`` (log-uniform, ``r = g_L / g_R``), or None to disable
            steering asymmetry (2026-10-17 car-pull calibration).
        steer_asym_trim: trim magnitude; the per-episode draw is
            ``b ~ U(-trim, trim)``, added after the gain. 0 disables it.
        steer_asym_symmetric_frac: fraction of episodes forced to the
            symmetric draw ``(g_L, g_R, b) = (1, 1, 0)`` instead.
        throttle_scale: stock navigation-node throttle-curve scale, or None
            to keep the direct linear action->speed map (today's behaviour).
        throttle_deadband: static-friction threshold on the throttle
            fraction below which the car does not move (speed forced to 0);
            needs ``throttle_scale`` set.
        steer_curve: measured command-to-angle response as knots
            ``((command, degrees), ...)`` from -1 to +1, or None for the
            linear ``command * 30 deg``. It is the car, not randomisation:
            ``strip_dr`` keeps it. Features keep the nominal 30 deg bicycle.
        steer_curve_left_gain: per-episode ``(lo, hi)`` gain on left
            excursion around ``steer_curve``, or None.
        steer_curve_right_gain: per-episode ``(lo, hi)`` gain on right
            excursion around ``steer_curve``, or None.
        steer_curve_offset_deg: per-episode ``(lo, hi)`` zero-command angle
            offset in degrees around ``steer_curve``, or None.
        throttle_mps_per_unit: per-episode ``(lo, hi)`` speed in m/s per unit
            throttle (needs ``throttle_scale``), or None for the legacy map.
        throttle_deadband_range: per-episode ``(lo, hi)`` breakaway throttle
            fraction in ``[0, 1)`` (needs ``throttle_scale``), or None.
        throttle_accel_limit: per-episode ``(lo, hi)`` limit in m/s^2 on how
            fast the wheel-speed target rises (needs ``throttle_scale``), or None.
        throttle_decel_limit: per-episode ``(lo, hi)`` limit in m/s^2 on how
            fast the wheel-speed target falls (needs ``throttle_scale``), or None.
        throttle_start_delay_s: per-episode ``(lo, hi)`` seconds a car at rest
            ignores a new throttle (needs ``throttle_scale``), or None.
    """

    steer_noise: float = 0.0
    speed_noise: float = 0.0
    delay_steps: int = 0
    # Timing knobs (ADR 0005). Unset (None / 0.0) keeps them out of id(), so
    # pre-existing hashes are stable. Their draws come from the env's own
    # generator (cfg["sim"]["seed"]); the issued action stays what the
    # features and penalties see, the delayed command drives the physics.
    latency_ms: tuple[float, float] | None = None
    latency_jitter_ms: float = 0.0
    decision_drop: float = 0.0
    # Steering asymmetry + stock throttle curve (2026-10-17 calibration
    # round, ADR-less). Unset (None / 0.0) keeps them out of id(), so
    # pre-existing hashes are stable (HASH_EXEMPT_ACTION_DR_WHEN_UNSET).
    steer_asym_ratio_range: tuple[float, float] | None = None
    steer_asym_trim: float = 0.0
    steer_asym_symmetric_frac: float = 0.0
    throttle_scale: float | None = None
    throttle_deadband: float = 0.0
    steer_curve: tuple[tuple[float, float], ...] | None = None
    steer_curve_left_gain: tuple[float, float] | None = None
    steer_curve_right_gain: tuple[float, float] | None = None
    steer_curve_offset_deg: tuple[float, float] | None = None
    throttle_mps_per_unit: tuple[float, float] | None = None
    throttle_deadband_range: tuple[float, float] | None = None
    throttle_accel_limit: tuple[float, float] | None = None
    throttle_decel_limit: tuple[float, float] | None = None
    throttle_start_delay_s: tuple[float, float] | None = None

    @property
    def timing_active(self) -> bool:
        """Whether any ms-latency / jitter / drop knob is set."""
        return (self.latency_ms is not None or bool(self.latency_jitter_ms)
                or bool(self.decision_drop))

    @property
    def active(self) -> bool:
        """Whether any action-DR knob is set (noise, delay, ms-timing,
        steering asymmetry, curve DR or throttle curve) — the gate both spec
        validation and the builder's ``action_dr`` config emission key off."""
        return bool(self.steer_noise or self.speed_noise or self.delay_steps
                    or self.timing_active or self.steer_asym_ratio_range
                    or self.steer_asym_trim or self.throttle_scale
                    or bool(self.steer_curve)
                    or self.steer_curve_left_gain is not None
                    or self.steer_curve_right_gain is not None
                    or self.steer_curve_offset_deg is not None
                    or self.throttle_mps_per_unit is not None
                    or self.throttle_deadband_range is not None
                    or self.throttle_accel_limit is not None
                    or self.throttle_decel_limit is not None
                    or self.throttle_start_delay_s is not None)


@dataclass(frozen=True)
class ControlSpec:
    """Opt-in output-space controller between the policy and the actuators.

    Sits in the command seam (policy action -> shaft), ahead of the action-DR
    chain: the noise, asymmetry and timing perturbations are the hardware the
    controller drives, the loops correct for what it does. Both loops are off
    by default, and an inactive control block is absent from the content hash,
    so pre-existing run dirs stay valid.

    Attributes:
        steer: Steering-loop dict (``kp``/``ki``/``kd``/``i_clamp``/``ff_gain``
            in physical units: rad per m, rad per (m*s), rad per (m/s), rad),
            or None for no steering correction.
        speed: Speed-loop dict (``kp``/``ki``/``kd`` in m/s, ``i_clamp`` m/s,
            ``rate_mps2``, ``deadband`` (None = inherit the action-DR
            deadband) plus ``deadband_margin``/``engage_frac``/``release_frac``),
            or None for no speed correction.
        observe_state: When True, append ``[i_speed, v_meas, v_ref]`` to the
            state observation vector so the policy observes the loop's state.
    """

    steer: dict | None = None
    speed: dict | None = None
    observe_state: bool = False

    @property
    def active(self) -> bool:
        """Whether either loop is configured (an empty dict = on, defaults)."""
        return self.steer is not None or self.speed is not None

    def to_cfg(self) -> dict:
        """The ``control`` dict the env reads (only the loops that are set).

        An empty per-loop dict is kept as ``{}``: it means "this loop on, at its
        documented defaults", which is distinct from the loop being absent.

        Returns:
            ``{"steer": {...}}``, ``{"speed": {...}}``, both, or ``{}`` (plus
            ``"observe_state": True`` when enabled).
        """
        out: dict = {}
        if self.steer is not None:
            out["steer"] = dict(self.steer)
        if self.speed is not None:
            out["speed"] = dict(self.speed)
        if self.observe_state:
            out["observe_state"] = True
        return out


@dataclass(frozen=True)
class AlgorithmSpec:
    """Training-algorithm slice; `cls` is a custom algorithm class or None.

    Attributes:
        cls: a custom algorithm class, or None for the built-in rsl-rl PPO.
        ppo: PPO hyperparameters.
        lagrangian: Lagrangian settings (budget, PID gains, ...).
        params: free-form parameters for custom algorithm classes.
    """

    cls: type | None = None   # None => built-in rsl-rl PPO
    ppo: dict = field(default_factory=dict)
    lagrangian: dict = field(default_factory=dict)  # budget, pid=(kp,ki,kd), ...
    params: dict = field(default_factory=dict)      # free-form for custom classes

    @property
    def resolved_cls(self):
        """The custom Algorithm class, or None for the default rsl-rl PPO."""
        return self.cls

    @property
    def requires_cost(self) -> bool:
        """Whether this is a cost/safe-RL algorithm (has a Lagrangian budget)."""
        return bool(self.lagrangian)


@dataclass(frozen=True)
class EvalConfig:
    """First-class evaluation config (Part N).

    Makes eval intent explicit instead of silently defaulting. The out-of-loop
    per-track holdout eval is opt-in: it runs after ``fit()`` only when
    ``real_tracks`` is non-empty.

    Attributes:
        real_tracks: out-of-loop holdout tracks evaluated INDEPENDENTLY (a fresh
            single-track sim per track); empty = no holdout eval.
        eval_num_envs: parallel envs for each eval rollout.
        eval_episodes: Reserved for compatibility. Each env scores one attempt.
        charts: whether to render eval figures — periodic/holdout trajectory
            images and the run's ``charts/`` folder (matplotlib, optional
            extra). Output only: False changes no record, metric or checkpoint.
        gui: open the interactive viewer during the out-of-loop holdout eval so
            you can watch the policy drive each real track (needs a display; use
            a small ``eval_num_envs``). Orthogonal to the obs renderer — the
            window shows the cars while the policy still runs on its own obs.
        telemetry_envs: envs recorded in PERIODIC-eval telemetry (evenly
            spaced; None = all). Final/holdout telemetry is always full.
        keep_checkpoints: ``"best_last"`` keeps only ``model.pt``,
            ``model_last.pt`` and ``model_best.pt``; ``"all"`` keeps every
            ``model_<iter>.pt``.
        best_metric: periodic-eval metric (higher is better) that picks
            ``model_best.pt``; one of :data:`BEST_METRICS`.
        keep_dr: Catalog knob names kept ACTIVE in the out-of-loop holdout
            (e.g. ``("direction",)``) while every other knob is still stripped
            to nominal; empty keeps today's all-nominal holdout, and
            ``("*",)`` keeps the whole training condition. A study whose
            condition is a randomised knob must name it here or the holdout
            scores the policy where the treatment is absent.
        eval_seed: Optional evaluation seed decoupled from training ``spec.seed``
            so multiple training seeds share one CRN bank and holdout RNG stream
            (None falls back to ``spec.seed`` and is hash-exempt).
        holdout_laps: Laps that end a holdout episode, or None to end it like a
            training episode. The time allowed then depends only on the track's
            length (``configs/lap_guard.py``), whatever the env's own limits are.
        holdout_best: Drive the holdout with ``model_best.pt`` (the best check by
            ``best_metric``) instead of the last weights.
    """

    real_tracks: tuple[str, ...] = ()
    eval_num_envs: int = 64
    eval_episodes: int | None = None
    charts: bool = True
    gui: bool = False
    telemetry_envs: int | None = 64
    keep_checkpoints: str = "best_last"
    best_metric: str = "mean_progress_m"
    # condition-aware holdout: knob names kept active in the single-track eval
    # sim ("" = nominal, today's behaviour). Excluded from id() at the default
    # so pre-existing content hashes and run dirs stay valid.
    keep_dr: tuple[str, ...] = ()
    eval_seed: int | None = None
    holdout_laps: int | None = None    # excluded from id() when None
    holdout_best: bool = False         # excluded from id() when False

    def __post_init__(self) -> None:
        if self.eval_seed is not None and (
                isinstance(self.eval_seed, bool)
                or not isinstance(self.eval_seed, int)):
            raise TypeError(
                f"eval_seed must be an int or None, got {self.eval_seed!r}")
        if not isinstance(self.keep_dr, tuple):
            raise ValueError(
                "keep_dr must be a tuple of catalog knob names (e.g. "
                f"(\"direction\",)); got {self.keep_dr!r}")
        for name in self.keep_dr:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "keep_dr entries must be non-empty catalog knob names; "
                    f"got {name!r}")
        if "*" in self.keep_dr and len(self.keep_dr) > 1:
            raise ValueError(
                "keep_dr '*' means the whole training condition and cannot be "
                f"combined with other names; got {self.keep_dr!r}")

        if self.telemetry_envs is not None and (
                isinstance(self.telemetry_envs, bool)
                or not isinstance(self.telemetry_envs, int)
                or self.telemetry_envs < 1):
            raise ValueError(f"telemetry_envs must be an int >= 1 or None, "
                             f"got {self.telemetry_envs!r}")
        if self.keep_checkpoints not in KEEP_CHECKPOINTS:
            raise ValueError(f"keep_checkpoints must be one of {KEEP_CHECKPOINTS}, "
                             f"got {self.keep_checkpoints!r}")
        if self.best_metric not in BEST_METRICS:
            raise ValueError(f"best_metric must be one of {BEST_METRICS}, "
                             f"got {self.best_metric!r}")


@dataclass(frozen=True)
class ExperimentSpec:
    """Frozen, content-hashed experiment config assembled by the `>>` DSL.

    Attributes:
        env: the environment/simulator slice.
        obs_dr: observation-side domain randomization.
        encoder: optional feature-encoder stage.
        policy: the policy/network slice.
        action_dr: action-side domain randomization.
        algorithm: the training-algorithm slice.
        eval: evaluation config (periodic + out-of-loop holdout + charts).
        resume: checkpoint the policy starts from, or None for random weights.
        total_env_steps: total environment steps to train for.
        eval_every_steps: eval interval in env-steps (0 = final eval only).
        seed: random seed.
        group: run-grouping tag — names the runs/<group>/ folder.
        variant: bookkeeping tag naming this run within its group.
        objective: versioned name of the CV/HPO objective this spec was built
            to optimise (e.g. ``"clean_completion_rate.v1"``); recorded so a
            run states what it was scored on, and hashed so an objective
            revision makes a new identity.
        crn: common random numbers — replay a persisted scenario bank
            (``crn.ScenarioBank``) for spawn/DR draws instead of the shared
            global RNG. Off by default, which leaves existing runs bit-identical.
        crn_episodes: length of that bank (entries wrap by episode ordinal).
    """

    env: EnvSpec | None = None
    obs_dr: ObsDRSpec = field(default_factory=ObsDRSpec)
    encoder: EncoderSpec = field(default_factory=EncoderSpec)
    policy: PolicySpec | None = None
    action_dr: ActionDRSpec = field(default_factory=ActionDRSpec)
    control: ControlSpec = field(default_factory=ControlSpec)
    algorithm: AlgorithmSpec | None = None
    eval: EvalConfig = field(default_factory=EvalConfig)
    resume: str | None = None         # checkpoint to start from (fine-tuning)
    total_env_steps: int = 5_000_000
    eval_every_steps: int = 0        # 0 = final eval only; N = also every N env-steps
    seed: int = 0
    group: str | None = None
    variant: str | None = None
    objective: str | None = None     # versioned CV/HPO objective (never searched)
    crn: bool = False
    crn_episodes: int = 64

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """One-way dump (tuples -> lists, callables -> their name) for the
        hashing + run records.

        Returns:
            The spec as a JSON-shaped dict (lists, scalars, names).
        """
        return json.loads(json.dumps(asdict(self), default=_json_default))

    def id(self) -> str:
        """Content-hash identity (sha1 of the config JSON, excluding the
        group/variant tags) so equal configs share a run dir.

        Returns:
            The 12-hex-char content hash of the spec.
        """
        # sha1, NOT built-in hash(): identity must be stable across processes.
        # group/variant are bookkeeping tags, not configuration —
        # the same training config keeps one id however it is tagged.
        payload = {k: v for k, v in self.to_dict().items()
                   if k not in ("group", "variant")}
        env_p = payload.get("env")
        if env_p:
            # fields added after launch are hash-exempt at their unset default
            # (absent == default), keeping pre-existing hashes/run dirs valid
            if not env_p.get("reward_params"):
                env_p.pop("reward_params", None)
            for late in HASH_EXEMPT_ENV_WHEN_NONE:
                if env_p.get(late) is None:
                    env_p.pop(late, None)
            if env_p.get("wheel_speeds") == "equal":   # absent == equal (ADR 0015)
                env_p.pop("wheel_speeds")
        action_p = payload.get("action_dr")
        if action_p:
            for late in HASH_EXEMPT_ACTION_DR_WHEN_UNSET:
                if not action_p.get(late):
                    action_p.pop(late, None)
        obs_p = payload.get("obs_dr")
        if obs_p:
            for late in HASH_EXEMPT_OBS_DR_WHEN_NONE:
                if obs_p.get(late) is None:
                    obs_p.pop(late, None)
        control_p = payload.get("control")
        if control_p is not None:
            if not control_p.get("observe_state"):
                control_p.pop("observe_state", None)
            if control_p.get("steer") is None and control_p.get("speed") is None:
                # inactive controller: absent from identity, so every pre-existing
                # spec keeps its hash and run dir
                payload.pop("control", None)
        for key in _OUTPUT_ONLY_EVAL:        # retention knobs: never identity
            payload.get("eval", {}).pop(key, None)
        if payload.get("eval") is not None:
            # condition-aware holdout: absent from identity at the nominal
            # default, so every pre-existing spec keeps its hash and run dir;
            # a spec that KEEPS knobs is a different evaluation contract and
            # must not collide with the nominal one.
            if not payload["eval"].get("keep_dr"):
                payload["eval"].pop("keep_dr", None)
            if payload["eval"].get("eval_seed") is None:
                payload["eval"].pop("eval_seed", None)
            if payload["eval"].get("holdout_laps") is None:
                payload["eval"].pop("holdout_laps", None)
            if not payload["eval"].get("holdout_best"):
                payload["eval"].pop("holdout_best", None)
        if payload.get("eval") is not None:
            # charts shape run output only, never training. Canonicalise the
            # switch to its historical default (True) instead of popping it:
            # pre-existing specs hashed WITH ``"charts": true``, so removing
            # the key would change every old run-dir hash. Writing the default
            # back keeps those hashes valid while making charts=False share
            # its spec's identity -- a picture toggle must not retrain a cell.
            payload["eval"]["charts"] = True
        if not payload.get("objective"):
            # unset = every pre-existing spec: absent from identity so those
            # configs keep their hashes and run directories
            payload.pop("objective", None)
        if not payload.get("crn"):
            # CRN is off in every pre-existing spec: absent from identity so
            # those configs keep their hashes and run directories
            payload.pop("crn", None)
            payload.pop("crn_episodes", None)
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def run_dir(self, root: str = "runs") -> str:
        """Return the run directory for this spec under ``root``.

        Args:
            root: Runs directory root.

        Returns:
            ``<root>/<group|default>/<variant|run>-<seed>-<id()>``.
        """
        group = self.group or "default"
        variant = self.variant or "run"
        return f"{root}/{group}/{variant}-{self.seed}-{self.id()}"

    # ------------------------------------------------------------------
    def available_keys(self) -> tuple[str, ...]:
        """Observation keys the env (+ encoder) makes visible to policies.

        Returns:
            The keys a PolicySpec may route to actor/critic.
        """
        # Part K.3: routed envs emit two vectors instead of "state" (camera
        # envs keep their "camera" key beside them).
        if self.env is not None and self.env.obs_routing is not None:
            keys = ["obs_actor", "obs_critic"]
        else:
            keys = ["state"]
        if self.env is not None and self.env.modality == "camera":
            keys.append("camera")
        if self.encoder.kind != "none":
            keys.append(self.encoder.out_key)
        return tuple(keys)

    def validate(self) -> ExperimentSpec:
        """Check the spec is structurally and semantically coherent.

        Returns:
            The spec itself, so ``validate()`` can be chained.

        Raises:
            SpecError: If the env, policy, encoder, obs/action DR, or algorithm
                slice is missing or incoherent.
        """
        if self.env is None:
            raise SpecError("pipeline must start with an Environment stage")
        if self.policy is None:
            raise SpecError("pipeline must include exactly one Policy stage")
        if self.objective is not None and (not isinstance(self.objective, str)
                                           or not self.objective.strip()):
            raise SpecError(
                "objective is a versioned non-empty name (e.g. "
                f"'clean_completion_rate.v1') or None; got {self.objective!r}")
        self._validate_environment()
        self._validate_obs_routing()
        self._validate_key_routing()
        self._validate_policy_arch()
        self._validate_encoder()
        self._validate_obs_dr()
        self._validate_action_dr()
        self._validate_control()
        self._validate_knob_compat()
        self._validate_eval_dr()
        self._validate_algorithm()
        self._validate_learnability()
        if self.crn_episodes < 1:
            raise SpecError(f"crn_episodes must be >= 1; got {self.crn_episodes}")
        return self

    def _validate_environment(self) -> None:
        """Check env modality/render coherence and the cost signal.

        Raises:
            SpecError: On a modality/render mismatch or a bad
                cost_fn/cost_budget.
        """
        env = self.env
        from ..tracks import exists, names
        for t in env.tracks:
            if not exists(t):
                raise SpecError("unknown track %r; available: %s" % (t, names()))
        match env.modality:
            case "feature" if env.render != "none":
                raise SpecError("feature envs do not render; got render=%r" % env.render)
            case "camera" if env.render not in ("madrona", "nyx"):
                raise SpecError("camera envs need render='madrona'|'nyx'; got %r" % env.render)
        # multi-track camera envs use Part O spatial tiling on Madrona AND Nyx
        # (verified by scripts/verify_nyx_tiling.py: tiled variants are plain
        # meshes on separate world tiles — no per-env visibility needed); the
        # old blanket nyx refusal only ever applied to the heterogeneous
        # (superimposed) path, which envs/scene.py still rejects.
        # Part M Tier 2: Madrona/Nyx are GPU-only, so camera obs on the CPU
        # backend goes through the RasterizerObsRenderer, which the builder
        # selects by setting vision_renderer='rasterizer'. It is ONE batched
        # camera over all envs, and spatial tiling is renderer-agnostic, so
        # multi-track works there too (verified on a 2-track render): each track
        # sits on its own tile and a car only ever frames its own. It stays a
        # debug / small-num_envs / no-GPU path, because the rasterizer walks
        # every tile's geometry per frame, so its cost grows with track count.
        if env.max_laps is not None and (not isinstance(env.max_laps, int)
                                         or env.max_laps < 1):
            raise SpecError(
                "max_laps must be an int >= 1 (or None for endless episodes); "
                "got %r" % (env.max_laps,))
        laps_target = getattr(env, "laps_target", None)
        if laps_target is not None and (
                not isinstance(laps_target, int)
                or isinstance(laps_target, bool) or laps_target < 1):
            raise SpecError(
                "laps_target must be an int >= 1 (or None for no lap target); "
                "got %r" % (laps_target,))
        if env.wheel_speeds not in ("rolling", "equal"):
            raise SpecError("wheel_speeds must be 'rolling' or 'equal'; "
                            f"got {env.wheel_speeds!r}")
        v_floor = getattr(env, "v_floor", None)
        if v_floor is not None and (
                isinstance(v_floor, bool)
                or not isinstance(v_floor, (int, float))
                or not math.isfinite(v_floor) or v_floor <= 0.0):
            raise SpecError(
                "v_floor must be a finite number > 0 m/s (or None for the "
                "1.2 default); got %r" % (v_floor,))
        # an inverted or empty action range: the stock navigation node rejects
        # the exported metadata at load ("Incorrect action space values") and
        # training would see a degenerate (reversed/zero-width) speed command.
        if env.max_speed is not None and env.max_speed <= MIN_SPEED:
            raise SpecError(
                "max_speed must exceed the physics floor MIN_SPEED=%r m/s "
                "(else the action range is inverted or empty); got %r"
                % (MIN_SPEED, env.max_speed))
        if env.control_dt_s is not None:
            control_decimation(env.control_dt_s)
        if env.camera_tilt_deg is not None:
            tilt = env.camera_tilt_deg
            if env.modality != "camera":
                raise SpecError("camera_tilt_deg tilts the onboard camera; it "
                                "needs a camera env")
            if (isinstance(tilt, bool) or not isinstance(tilt, (int, float))
                    or not math.isfinite(tilt) or not -90.0 < tilt < 90.0):
                raise SpecError("camera_tilt_deg must be a finite number of "
                                f"degrees in (-90, 90); got {tilt!r}")
        if env.look is not None:
            from ..envs.look import LOOKS
            if env.look not in LOOKS:
                raise SpecError(f"unknown look {env.look!r}; available: {sorted(LOOKS)}")
            # a look is fitted to Madrona's shading: it acts there or refuses
            if env.modality != "camera" or env.render != "madrona" or env.backend != "gpu":
                raise SpecError("look applies to the Madrona camera renderer only "
                                "(camera env, render='madrona', backend='gpu'); got "
                                f"modality={env.modality!r} render={env.render!r} "
                                f"backend={env.backend!r}")
        if env.obs_noise is not None:
            value = env.obs_noise
            if isinstance(value, (list, tuple)):
                if len(value) != 2:
                    raise SpecError(
                        "obs_noise range must be a (lo, hi) pair of finite "
                        f"numbers with 0 <= lo <= hi; got {value!r}")
                lo, hi = value
                if (isinstance(lo, bool) or isinstance(hi, bool)
                        or not isinstance(lo, (int, float))
                        or not isinstance(hi, (int, float))
                        or not math.isfinite(lo) or not math.isfinite(hi)
                        or lo < 0.0 or hi < lo):
                    raise SpecError(
                        "obs_noise range must be a (lo, hi) pair of finite "
                        f"numbers with 0 <= lo <= hi; got {value!r}")
            elif (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0.0):
                raise SpecError(
                    "obs_noise must be a finite Gaussian std >= 0, a (lo, hi) "
                    f"range, or None; got {value!r}")
        rd = env.random_direction
        if not isinstance(rd, bool):
            if (not isinstance(rd, (int, float))
                    or not math.isfinite(rd) or not 0.0 <= float(rd) <= 1.0):
                raise SpecError(
                    "random_direction must be a bool or a flip probability in "
                    f"[0, 1]; got {rd!r}")
        if env.frame_interval_s is not None:
            # a knob either acts or refuses to build: the interval only shapes
            # a camera stack of >= 2 frames
            if env.modality != "camera":
                raise SpecError("frame_interval_s spaces the stacked camera "
                                "frames; it needs a camera env")
            if env.frame_stack < 2:
                raise SpecError("frame_interval_s needs frame_stack >= 2 "
                                "(a single frame has no spacing)")
            frame_stride(env.frame_interval_s, control_period_s(env))
        if env.modality == "camera" and env.backend == "cpu":
            warnings.warn(
                "camera obs on backend='cpu' uses the RasterizerObsRenderer: one "
                "batched camera, but it walks every tile's geometry per frame, so "
                "far slower than Madrona — a debug / small-num_envs / no-GPU path, "
                "not a training-throughput path", stacklevel=2)
        if env.emits_cost:
            if env.cost_fn not in VALID_COST_FNS:
                raise SpecError("cost_fn must be one of %s; got %r" % (VALID_COST_FNS, env.cost_fn))
            if env.cost_budget is None or env.cost_budget <= 0:
                raise SpecError("cost-emitting env needs a positive cost_budget")
        # Part M: the interactive viewer is a debug/watch path (needs a display,
        # small batch), not a throughput path — warn, don't hard-fail.
        if env.view == "gui" and env.num_envs > 64:
            warnings.warn(
                "view='gui' opens an interactive window and is a debug/watch path; "
                "num_envs=%d is large for it — consider a small batch" % env.num_envs,
                stacklevel=2)

    def _validate_obs_routing(self) -> None:
        """Check per-signal actor/critic obs routing (Part K.3), if declared.

        On a camera env, routing gives a camera actor a few proprioceptive
        vectors (e.g. last action + speed) beside its frames while the critic
        keeps the full state; it needs a camera policy whose actor reads the
        frames. Training only: the ONNX exporter and the car node take a
        camera-only actor, so such an actor cannot be exported yet.

        Raises:
            SpecError: If routing is set on a camera env whose policy is not a
                camera policy, or its base/actor/critic block selections are
                empty or name unknown blocks.
        """
        routing = self.env.obs_routing
        if routing is None:
            return
        from ..envs.features import FEATURE_BLOCKS
        if self.env.modality == "camera" and (
                self.policy.cnn is None or "camera" not in self.policy.actor_keys):
            raise SpecError(
                "obs_routing on a camera env adds vectors beside the frames of "
                "a camera policy (CNN, actor reads 'camera'); a vector policy "
                "routes per-signal features from a feature env")
        base = tuple(routing.get("base", ()))
        if not base:
            raise SpecError("obs_routing needs a non-empty 'base' block list")
        unknown = [n for n in base if n not in FEATURE_BLOCKS]
        if unknown:
            raise SpecError("obs_routing base has unknown block(s) %s; available: %s"
                            % (unknown, sorted(FEATURE_BLOCKS)))
        resolved = {}
        for role in ("actor", "critic"):
            sel = tuple(routing.get(role, ("*",)))
            if not sel:
                raise SpecError("obs_routing '%s' selection may not be empty" % role)
            if sel == ("*",):
                resolved[role] = set(base)
                continue
            bad = [n for n in sel if n not in base]
            if bad:
                raise SpecError("obs_routing '%s' selects block(s) %s not in base %s"
                                % (role, bad, base))
            resolved[role] = set(sel)
        # privileged-critic invariant: the critic must see at least what the
        # actor sees (obs_critic supersets obs_actor block-wise).
        actor_only = resolved["actor"] - resolved["critic"]
        if actor_only:
            raise SpecError(
                "obs_routing critic must see >= the actor's blocks (privileged "
                "critic); actor-only blocks %s" % sorted(actor_only))

    def _validate_policy_arch(self) -> None:
        """Check the policy's mlp dict (recurrence support, rnn shape).

        Raises:
            SpecError: If a camera (CNN) policy requests recurrence —
                rsl-rl's ``RNNModel`` has no CNN trunk — or the rnn config
                names an unsupported cell type.
        """
        rnn = (self.policy.mlp or {}).get("rnn")
        if rnn is None:
            return
        if self.policy.cnn is not None:
            raise SpecError(
                "mlp={'rnn': ...} needs a vector policy: rsl-rl's RNNModel "
                "has no CNN trunk, so camera policies cannot be recurrent "
                "(drop the rnn config or switch to a feature environment)")
        cell = rnn.get("type", "lstm")
        if cell not in ("lstm", "gru"):
            raise SpecError(f"rnn type must be 'lstm' or 'gru', got {cell!r}")

    def _validate_key_routing(self) -> None:
        """Check actor/critic obs keys, discrete actions, and camera routing.

        Raises:
            SpecError: On empty/undefined keys, an asymmetric critic missing
                actor keys, a malformed discrete action space, or a
                camera-key/policy mismatch.
        """
        policy = self.policy
        avail = set(self.available_keys())
        a_keys, c_keys = set(policy.actor_keys), set(policy.critic_keys)
        if not policy.actor_keys:
            raise SpecError("policy actor_keys may not be empty")
        if not a_keys <= avail:
            raise SpecError("actor_keys %s not produced by env/encoder (available: %s)"
                            % (sorted(a_keys - avail), sorted(avail)))
        if not c_keys <= avail:
            raise SpecError("critic_keys %s not produced by env/encoder (available: %s)"
                            % (sorted(c_keys - avail), sorted(avail)))
        # Part K.3: the routed pair (obs_actor, obs_critic) satisfies the
        # asymmetry invariant by construction — obs_critic is the value-vector
        # that supersets the actor's blocks (enforced in _validate_obs_routing) —
        # even though the two KEYS differ, so map obs_actor -> obs_critic here.
        check_a = a_keys
        if self.env is not None and self.env.obs_routing is not None and "obs_actor" in a_keys:
            check_a = (a_keys - {"obs_actor"}) | {"obs_critic"}
        if not check_a <= c_keys:
            raise SpecError("asymmetric policies require critic_keys ⊇ actor_keys; "
                            "actor has %s the critic lacks" % sorted(check_a - c_keys))
        if policy.actions is not None:
            if len(policy.actions) < 2:
                raise SpecError("a discrete action space needs >= 2 actions")
            for a in policy.actions:
                if len(a) != 2 or not all(-1.0 <= float(x) <= 1.0 for x in a):
                    raise SpecError(
                        f"discrete actions are (steer, speed) pairs in [-1, 1]; got {a}")
            if self.action_dr.active:
                raise SpecError("action DR (noise/delay/timing/steer-asymmetry/"
                                "throttle-curve) operates on continuous "
                                "actions; not compatible with a discrete policy")
        if policy.cnn is None and "camera" in (a_keys | c_keys):
            raise SpecError("a vector policy cannot consume the raw 'camera' key; "
                            "add an encoder stage or use a camera policy")
        if policy.cnn is not None and "camera" not in a_keys:
            raise SpecError("a camera policy's actor must read the 'camera' key")

    def _validate_encoder(self) -> None:
        """Check the frozen-CNN encoder's env/checkpoint/policy requirements.

        Raises:
            SpecError: If a frozen_cnn encoder lacks a camera env, a checkpoint,
                or a downstream vector policy.
        """
        match self.encoder.kind:
            case "frozen_cnn":
                if self.env.modality != "camera":
                    raise SpecError("FrozenCNNToFeatureVector requires an upstream camera env")
                if self.encoder.checkpoint is None:
                    raise SpecError("FrozenCNNToFeatureVector requires a checkpoint path")
                if self.policy.cnn is not None:
                    raise SpecError("FrozenCNNToFeatureVector requires a downstream vector "
                                    "policy (VectorPolicy/AsymmetricVectorPolicy)")

    def _validate_obs_dr(self) -> None:
        """Check observation-DR stages are paired with a camera env.

        Raises:
            SpecError: If appearance/image-aug/camera-jitter DR is used without a
                camera env.
        """
        env, obs_dr = self.env, self.obs_dr
        if obs_dr.appearance and env.modality != "camera":
            raise SpecError("appearance DR recolors the rendered observation; "
                            "it needs a camera env")
        if obs_dr.env_map and env.modality != "camera":
            raise SpecError("env_map DR randomizes the rendered sky; "
                            "it needs a camera env")
        if env.modality == "camera" and len(env.tracks) > 1 \
                and env.render in ("madrona", "nyx"):
            # Part O: sound via spatial tiling (each variant on its own world
            # tile), NOT the broken heterogeneous-morph path. It costs K× track
            # geometry per env (render + memory ~linear in K) — run the Part O
            # benchmark gate before scaling K.
            warnings.warn(
                "multi-track camera training uses Part O spatial tiling: all %d "
                "track meshes load into every env (render + memory scale ~K); "
                "benchmark aggregate steps/sec before scaling the track count"
                % len(env.tracks), stacklevel=2)
        if (obs_dr.image_aug or obs_dr.camera_jitter or obs_dr.pixel_noise
                or obs_dr.car_lens is not None
                or obs_dr.car_lens_f_range is not None
                or obs_dr.car_lens_k1_range is not None) \
                and env.modality != "camera":
            raise SpecError("DomainRandomizationCamera requires a camera env")
        self._validate_car_lens()
        fov_range = obs_dr.camera_jitter.get("fov_deg")
        if fov_range is not None:
            lo, hi = _range_pair(
                fov_range, "camera_jitter['fov_deg'] must be a (lo, hi) "
                "vertical-FOV range in degrees")
            # the per-env view is a centre crop of the frame rendered at fov
            if not 0.0 < lo <= hi <= env.fov:
                raise SpecError(
                    "camera_jitter['fov_deg'] must satisfy 0 < lo <= hi <= fov "
                    f"(each env's view is a crop of the {env.fov} deg render; it "
                    f"cannot widen it); got {fov_range!r}")
        height_range = obs_dr.camera_jitter.get("height_m")
        if height_range is not None:
            h_lo, h_hi = _range_pair(
                height_range, "camera_jitter['height_m'] must be a (lo, hi) "
                "additive mount-height range in metres")
            if h_hi < h_lo:
                raise SpecError(
                    "camera_jitter['height_m'] must satisfy lo <= hi; "
                    f"got {height_range!r}")

    def _validate_car_lens(self) -> None:
        """Check the car-lens remap, mutual exclusions, and render FOV coverage.

        Raises:
            SpecError: If ranges lack ``car_lens``, parameters are invalid or
                pincushion (``k1 > 0``), crop zoom or zero-mean distortion is
                also set, or ``env.fov`` is too narrow to cover the frame.
        """
        env, obs_dr = self.env, self.obs_dr
        lens = obs_dr.car_lens
        has_lens_dr = (
            obs_dr.car_lens_f_range is not None
            or obs_dr.car_lens_k1_range is not None
        )
        if has_lens_dr and lens is None:
            raise SpecError(
                "car_lens_f_range / car_lens_k1_range need car_lens set"
            )
        if lens is None:
            return
        if not isinstance(lens, dict):
            raise SpecError(f"car_lens must be a dict or None; got {lens!r}")
        unknown = sorted(set(lens) - {"f", "k1", "render_scale"})
        if unknown:
            raise SpecError(
                f"car_lens has unknown key(s) {unknown}; "
                "allowed: ['f', 'k1', 'render_scale']"
            )
        if "f" not in lens or "k1" not in lens:
            raise SpecError(f"car_lens must specify 'f' and 'k1'; got {lens!r}")
        f_nom, k1_nom = lens["f"], lens["k1"]
        scale = lens.get("render_scale", 1.0)
        if (isinstance(f_nom, bool) or not isinstance(f_nom, (int, float))
                or not math.isfinite(f_nom) or f_nom <= 0.0):
            raise SpecError(f"car_lens['f'] must be finite and > 0; got {f_nom!r}")
        if (isinstance(k1_nom, bool) or not isinstance(k1_nom, (int, float))
                or not math.isfinite(k1_nom) or k1_nom > 0.0):
            raise SpecError(
                f"car_lens['k1'] must be finite and <= 0 (always barrel); got {k1_nom!r}"
            )
        if (isinstance(scale, bool) or not isinstance(scale, (int, float))
                or not math.isfinite(scale) or scale < 1.0):
            raise SpecError(
                f"car_lens['render_scale'] must be finite and >= 1.0; got {scale!r}"
            )
        # Mutual exclusions: car_lens replaces crop zoom and old zero-mean distortion
        if obs_dr.camera_jitter.get("fov_deg") is not None:
            raise SpecError(
                "car_lens replaces camera_jitter['fov_deg'] (crop zoom); "
                "set one or the other, not both"
            )
        if obs_dr.image_aug.get("crop"):
            raise SpecError(
                "car_lens replaces image_aug['crop'] (crop zoom); "
                "set one or the other, not both"
            )
        if obs_dr.image_aug.get("distortion"):
            raise SpecError(
                "car_lens replaces image_aug['distortion'] (zero-mean distortion); "
                "set one or the other, not both"
            )
        f_min = float(f_nom)
        if obs_dr.car_lens_f_range is not None:
            f_lo, f_hi = _range_pair(
                obs_dr.car_lens_f_range,
                "car_lens_f_range must be a (lo, hi) range in px at 640x480",
            )
            if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo <= 0.0 or f_hi < f_lo:
                raise SpecError(
                    "car_lens_f_range must satisfy 0 < lo <= hi; "
                    f"got {obs_dr.car_lens_f_range!r}"
                )
            f_min = min(f_min, f_lo)
        k1_min = float(k1_nom)
        if obs_dr.car_lens_k1_range is not None:
            k1_lo, k1_hi = _range_pair(
                obs_dr.car_lens_k1_range,
                "car_lens_k1_range must be a (lo, hi) barrel range (<= 0)",
            )
            if (not (math.isfinite(k1_lo) and math.isfinite(k1_hi))
                    or k1_hi < k1_lo or k1_hi > 0.0):
                raise SpecError(
                    "car_lens_k1_range must satisfy lo <= hi <= 0 (always barrel); "
                    f"got {obs_dr.car_lens_k1_range!r}"
                )
            k1_min = min(k1_min, k1_lo)

        from ..randomization.car_lens import min_render_fov_deg

        w, h = env.resolution
        try:
            req_fov = min_render_fov_deg(f_min, k1_min, aspect=float(w) / float(h))
        except ValueError as exc:
            raise SpecError(str(exc)) from None
        if float(env.fov) < req_fov:
            raise SpecError(
                f"car_lens (f_min={f_min:.1f} px, k1_min={k1_min:.3f}) needs "
                f"render fov >= {req_fov:.2f} deg at resolution {w}x{h}; "
                f"got fov={env.fov}"
            )

    def _validate_control(self) -> None:
        """Check the optional output-controller config.

        Raises:
            SpecError: On an unknown loop/key, a negative gain, a non-positive
                integral clamp, a deadband outside [0, 1), or a speed loop
                asked for on a discrete action space.
        """
        from ..control.schema import check_control_cfg

        ctl = self.control
        if not ctl.active:
            return
        if self.policy is not None and self.policy.actions is not None:
            raise SpecError("the output controller (control.pid) corrects a "
                            "continuous command; not compatible with a discrete "
                            "action table")
        cfg = ctl.to_cfg()
        try:
            check_control_cfg(cfg)
        except ValueError as exc:
            raise SpecError(str(exc)) from None
        deadband = (cfg.get("speed") or {}).get("deadband")
        ad = self.action_dr
        if deadband is not None:
            if not 0.0 <= float(deadband) < 1.0:
                raise SpecError("control.speed.deadband is a throttle fraction "
                                f"in [0, 1); got {deadband!r}")
            if ad.throttle_scale is None:
                raise SpecError(
                    "control.speed.deadband needs the stock throttle curve "
                    "(action DR throttle_scale): with the legacy linear map the "
                    "actuator has no static-friction threshold to compensate")
        elif ad.throttle_deadband and ad.throttle_scale is None:
            raise SpecError("throttle_deadband needs throttle_scale set")

    def _validate_steer_curve(self) -> None:
        """Check the measured steering curve and its per-episode DR bounds.

        Raises:
            SpecError: If the knots or bounds are malformed, ``steer_curve_*``
                lacks ``steer_curve``, or ``steer_curve`` is combined with
                ``steer_asym_*`` or a steering PID.
        """
        ad = self.action_dr
        curve = ad.steer_curve
        has_curve_dr = (
            ad.steer_curve_left_gain is not None
            or ad.steer_curve_right_gain is not None
            or ad.steer_curve_offset_deg is not None
        )
        if has_curve_dr and not curve:
            raise SpecError(
                "steer_curve_left_gain / steer_curve_right_gain / "
                "steer_curve_offset_deg need steer_curve set"
            )
        if not curve:
            return
        try:
            xs = [float(k[0]) for k in curve]
            ys = [float(k[1]) for k in curve]
        except (TypeError, IndexError, ValueError):
            raise SpecError(f"steer_curve must be ((command, deg), ...); got {curve!r}") from None
        if len(xs) < 2 or xs[0] != -1.0 or xs[-1] != 1.0:
            raise SpecError("steer_curve needs >= 2 knots from command -1 to +1")
        if any(b <= a for a, b in zip(xs, xs[1:])) or any(b < a for a, b in zip(ys, ys[1:])):
            raise SpecError("steer_curve commands must increase and angles not decrease")
        if max(abs(y) for y in ys) > 57.0:
            raise SpecError("steer_curve angles must stay within the +-57 deg hinge limit")
        if self.control is not None and self.control.steer is not None:
            raise SpecError("steer_curve is not compatible with the steering PID "
                            "(its gains are in rad at the linear 30 deg map)")
        if ad.steer_asym_ratio_range is not None or ad.steer_asym_trim:
            raise SpecError(
                "steer_curve cannot be combined with steer_asym_* (both model "
                "left/right steering gain and zero pull; use steer_curve_left_gain "
                "/ steer_curve_right_gain / steer_curve_offset_deg instead)"
            )
        for name, val in (
            ("steer_curve_left_gain", ad.steer_curve_left_gain),
            ("steer_curve_right_gain", ad.steer_curve_right_gain),
        ):
            if val is not None:
                lo, hi = _range_pair(val, f"{name} must be a (lo, hi) range")
                if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0 or hi < lo:
                    raise SpecError(f"{name} must satisfy 0 < lo <= hi; got {val!r}")
        if ad.steer_curve_offset_deg is not None:
            lo, hi = _range_pair(
                ad.steer_curve_offset_deg,
                "steer_curve_offset_deg must be a (lo, hi) range in deg",
            )
            if (not (math.isfinite(lo) and math.isfinite(hi))
                    or hi < lo or max(abs(lo), abs(hi)) > 57.0):
                raise SpecError(
                    "steer_curve_offset_deg must satisfy -57 <= lo <= hi <= 57; "
                    f"got {ad.steer_curve_offset_deg!r}"
                )

    def _validate_start_stop(self) -> None:
        """Check the start/stop ranges: finite, ``0 < lo <= hi`` (delay ``0 <= lo``).

        Raises:
            SpecError: If a range is malformed or ``throttle_scale`` is unset.
        """
        ad = self.action_dr
        for name in START_STOP_KNOBS:
            val = getattr(ad, name)
            if val is None:
                continue
            if ad.throttle_scale is None:
                raise SpecError(f"{name} needs throttle_scale set")
            lo, hi = _range_pair(val, f"{name} must be a (lo, hi) range")
            floor = 0.0 if name == "throttle_start_delay_s" else 1e-9
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo < floor or hi < lo:
                raise SpecError(
                    f"{name} must be finite with {'0 <= lo' if floor == 0.0 else '0 < lo'}"
                    f" <= hi; got {val!r}")
        if ad.throttle_decel_limit is not None and ad.throttle_accel_limit is None:
            raise SpecError(
                "throttle_decel_limit raises the motor torque cap, so it needs "
                "throttle_accel_limit set too (or the car would also start faster)")

    def _validate_action_dr(self) -> None:
        """Check action-DR magnitudes, the timing ranges, and their exclusions.

        Raises:
            SpecError: If delay_steps or a noise magnitude is negative, a
                timing knob is out of range, or the ms-timing knobs are
                combined with the legacy ``delay_steps``.
        """
        ad = self.action_dr
        if ad.delay_steps < 0:
            raise SpecError("delay_steps must be >= 0")
        if ad.steer_noise < 0 or ad.speed_noise < 0:
            raise SpecError("action noise magnitudes must be >= 0")
        if ad.steer_asym_ratio_range is not None:
            try:
                r_lo, r_hi = (float(ad.steer_asym_ratio_range[0]),
                             float(ad.steer_asym_ratio_range[1]))
            except (TypeError, IndexError, ValueError):
                raise SpecError("steer_asym_ratio_range must be a (lo, hi) "
                                f"range; got {ad.steer_asym_ratio_range!r}") from None
            if r_lo <= 0 or r_hi < r_lo:
                raise SpecError("steer_asym_ratio_range must satisfy "
                                f"0 < lo <= hi; got {ad.steer_asym_ratio_range!r}")
        self._validate_steer_curve()
        if ad.steer_asym_trim < 0:
            raise SpecError("steer_asym_trim must be >= 0")
        if not 0.0 <= ad.steer_asym_symmetric_frac <= 1.0:
            raise SpecError("steer_asym_symmetric_frac is a probability in "
                            f"[0, 1]; got {ad.steer_asym_symmetric_frac!r}")
        if ad.steer_asym_symmetric_frac and not (
                ad.steer_asym_ratio_range or ad.steer_asym_trim):
            raise SpecError(
                "steer_asym_symmetric_frac needs steer_asym_ratio_range or "
                "steer_asym_trim set (with both at their inert default, "
                "every episode is already symmetric; the knob would silently "
                "have no effect, and the builder would drop it before it "
                "reaches the env)")
        if ad.throttle_scale is not None and ad.throttle_scale <= 0:
            raise SpecError("throttle_scale must be > 0 (None disables the "
                            "stock throttle curve)")
        if not 0.0 <= ad.throttle_deadband < 1.0:
            raise SpecError("throttle_deadband is a throttle fraction in "
                            f"[0, 1); got {ad.throttle_deadband!r}")
        if ad.throttle_deadband and ad.throttle_scale is None:
            raise SpecError("throttle_deadband needs throttle_scale set (the "
                            "deadband applies to the throttle-curve fraction)")
        if ad.throttle_mps_per_unit is not None:
            if ad.throttle_scale is None:
                raise SpecError("throttle_mps_per_unit needs throttle_scale set")
            lo, hi = _range_pair(
                ad.throttle_mps_per_unit,
                "throttle_mps_per_unit must be a (lo, hi) range in m/s per throttle",
            )
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0 or hi < lo:
                raise SpecError(
                    "throttle_mps_per_unit must satisfy 0 < lo <= hi; "
                    f"got {ad.throttle_mps_per_unit!r}"
                )
        if ad.throttle_deadband_range is not None:
            if ad.throttle_scale is None:
                raise SpecError("throttle_deadband_range needs throttle_scale set")
            if ad.throttle_deadband:
                raise SpecError(
                    "set either throttle_deadband (fixed) or "
                    "throttle_deadband_range (per-episode), not both"
                )
            lo, hi = _range_pair(
                ad.throttle_deadband_range,
                "throttle_deadband_range must be a (lo, hi) range in [0, 1)",
            )
            if (not (math.isfinite(lo) and math.isfinite(hi))
                    or lo < 0.0 or hi < lo or hi >= 1.0):
                raise SpecError(
                    "throttle_deadband_range must satisfy 0 <= lo <= hi < 1; "
                    f"got {ad.throttle_deadband_range!r}"
                )
        self._validate_start_stop()
        if not ad.timing_active:
            return
        if ad.delay_steps:
            raise SpecError(
                "latency_ms / latency_jitter_ms / decision_drop replace the "
                "legacy delay_steps (which feeds the features the delayed "
                "command); set one or the other, not both")
        if ad.latency_ms is not None:
            try:
                lo, hi = (float(ad.latency_ms[0]), float(ad.latency_ms[1]))
            except (TypeError, IndexError, ValueError):
                raise SpecError("latency_ms must be a (lo, hi) range in ms; "
                                f"got {ad.latency_ms!r}") from None
            if lo < 0 or hi < lo:
                raise SpecError("latency_ms must satisfy 0 <= lo <= hi; "
                                f"got {ad.latency_ms!r}")
        if ad.latency_jitter_ms < 0:
            raise SpecError("latency_jitter_ms must be >= 0")
        if not 0.0 <= ad.decision_drop < 1.0:
            raise SpecError("decision_drop is a probability in [0, 1); "
                            f"got {ad.decision_drop!r}")

    def _validate_knob_compat(self) -> None:
        """Check every activated DR knob acts under this modality/renderer.

        The compatibility matrix lives on the catalog knobs themselves
        (``Knob.modalities`` / ``Knob.renderers``); this loop only enforces
        it, so a renderer limitation is a one-line catalog edit, not a code
        branch. Principle: a knob either acts or refuses to build — never a
        silent no-op (e.g. ``track_width`` under camera, camera-mount jitter
        under Nyx, ``env_map`` under Madrona).

        Raises:
            SpecError: If an activated knob has no effect in this env's
                modality, is inert under the renderer that will actually run,
                or a DR dict carries a key no catalog knob claims.
        """
        env = self.env
        renderer = env.effective_renderer
        for knob, _value in _active_knobs(self):
            hint = " (%s)" % knob.note if knob.note else ""
            if env.modality not in knob.modalities:
                raise SpecError(
                    "DR knob '%s' has no effect in %s mode%s"
                    % (knob.name, env.modality, hint))
            if renderer is not None and renderer not in knob.renderers:
                raise SpecError(
                    "DR knob '%s' is inert under render=%r; supported "
                    "renderer(s): %s%s"
                    % (knob.name, renderer, sorted(knob.renderers), hint))

    def _validate_eval_dr(self) -> None:
        """Check ``eval.keep_dr`` names real, keepable catalogue knobs.

        Fails at build time, never at holdout time: a typo would otherwise cost
        a full training run and surface only as an all-nominal holdout — the
        defect this setting exists to prevent. A known knob the spec does not
        activate is NOT an error: an arm-wise keep list legitimately names a
        knob another arm activates, and it keeps nothing where it is inert.

        Raises:
            SpecError: If a name is not a catalog knob, or names a knob with no
                spec route (so it could never be kept active).
        """
        if not self.eval.keep_dr or self.env is None:
            return
        from ..randomization.catalog import BY_NAME

        unknown = [name for name in self.eval.keep_dr
                   if name != "*" and name not in BY_NAME]
        if unknown:
            raise SpecError(
                "eval.keep_dr names unknown DR knob(s) %s; known knobs: %s"
                % (unknown, sorted(BY_NAME)))
        routeless = [name for name in self.eval.keep_dr
                     if name != "*" and BY_NAME[name].target is None]
        if routeless:
            raise SpecError(
                "eval.keep_dr names knob(s) %s with no spec route, so they can "
                "never be kept active; drop them" % routeless)

    def _validate_algorithm(self) -> None:
        """Check the algorithm matches the env's cost signal and budget.

        Raises:
            SpecError: If the algorithm is missing, PPO-Lagrangian lacks a cost
                env/budget, or the env and algorithm budgets conflict.
        """
        env, algo = self.env, self.algorithm
        if algo is None:
            raise SpecError("algorithm missing: build() must run _infer_algorithm")
        for key in ("horizon_s", "lam_horizon_s"):
            value = algo.ppo.get(key)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))
                                      or value <= 0):
                raise SpecError(f"{key} is a time horizon in seconds (> 0); "
                                f"got {value!r}")
        if algo.cls is not None:
            # a custom Algo(cls=...) must speak the rsl-rl runner interface, or it
            # would fail cryptically deep inside OnPolicyRunner — check up front.
            from ..algorithms.protocol import missing_algorithm_methods
            missing = missing_algorithm_methods(algo.cls)
            if missing:
                raise SpecError(
                    "custom algorithm %s is missing rsl-rl interface method(s) %s; "
                    "implement algorithms.protocol.RslAlgorithm (subclassing "
                    "rsl_rl.algorithms.PPO and overriding compute_returns/update is "
                    "the easy path)"
                    % (getattr(algo.cls, "__name__", algo.cls), missing))
        if algo.requires_cost:
            if not env.emits_cost:
                raise SpecError(
                    "%s requires a SafeRL* env that emits a cost signal"
                    % "PPO-Lagrangian")
            if not algo.lagrangian.get("budget"):
                raise SpecError(
                    "%s needs a budget (explicit or from the env stage)"
                    % "PPO-Lagrangian")
            if (env.cost_budget is not None
                    and algo.lagrangian.get("budget") not in (None, env.cost_budget)):
                raise SpecError(
                    "conflicting budgets: env.cost_budget=%r vs algorithm.lagrangian"
                    "['budget']=%r — sweep 'env.cost_budget' (overrides.override keeps "
                    "them in sync)" % (env.cost_budget, algo.lagrangian.get("budget")))
        elif env.emits_cost:
            warnings.warn(
                "cost-emitting env trained with a reward-only algorithm (%s): the "
                "cost stream is collected but unconstrained (was this intentional?)"
                % "PPO-Lagrangian",
                stacklevel=2)

    # ------------------------------------------------------------------
    def _routed_signals(self, role: str) -> set[str]:
        """Signals an ``obs_actor``/``obs_critic`` vector recovers (Part K.3).

        Resolves the routed block selection for ``role`` (``"actor"``/
        ``"critic"``); a ``("*",)`` selection means "all base blocks", mapped to
        ``{"*"}`` to match the coarse ``state`` behavior (so a privileged
        ``critic=["*"]`` stays warning-free), while an explicit block subset maps
        to exactly the signals those blocks carry.
        """
        from ..envs.features import blocks_signal_set
        routing = self.env.obs_routing or {}
        sel = tuple(routing.get(role, ("*",)))
        if sel == ("*",):
            return {"*"}
        base = tuple(routing.get("base", ()))
        chosen = tuple(n for n in base if n in set(sel))   # base order
        return blocks_signal_set(chosen)

    def _signals_for_keys(self, keys: set[str]) -> set[str]:
        """Map obs keys to the signal names a consumer can recover (K.5).

        A feature vector (``state``) carries every signal; a raw camera or a
        frozen-CNN encoding over it recovers only the ``pixel_observable``
        subset; the routed ``obs_actor``/``obs_critic`` vectors (Part K.3) carry
        exactly their selected blocks' signals. ``"*"`` (all signals) is passed
        through for a config that lists signals explicitly.

        Args:
            keys: the actor's or critic's obs keys (from the PolicySpec).

        Returns:
            The set of signal names that consumer can condition on, or ``{"*"}``
            when it sees the full feature vector (every signal).
        """
        if "*" in keys or "state" in keys:
            return {"*"}
        # Part K.3 routed vectors: the actor/critic each carry their own blocks
        # (plus, on a camera env, what the frames recover).
        if "obs_actor" in keys or "obs_critic" in keys:
            out: set[str] = set()
            if "obs_actor" in keys:
                out |= self._routed_signals("actor")
            if "obs_critic" in keys:
                out |= self._routed_signals("critic")
            if "*" in out:
                return {"*"}
            rest = keys - {"obs_actor", "obs_critic"}
            return out | self._signals_for_keys(rest) if rest else out
        # pixel-only consumer: raw camera or a CNN encoding over it. It can only
        # recover the pixel_observable signals.
        from ..envs.signals import SIGNALS
        pixel_keys = {"camera", self.encoder.out_key}
        if keys & pixel_keys:
            return {n for n, s in SIGNALS.items() if s.pixel_observable}
        return set()

    def _validate_learnability(self) -> None:
        """Warn (never raise) if the reward/cost read signals the CRITIC can't see (K.5).

        Because the reward and cost declare their signal ``reads`` over the
        shared signal vocabulary (Part K.4), the build statically checks
        ``reward.reads ∪ cost.reads ⊆ critic-visible signals`` and warns when a
        term is genuinely **unlearnable** — no network (not even the critic) can
        recover its inputs, so the run is wasted. Purely additive: it emits at
        most warnings, changing no run behavior. An undeclared custom reward
        (no ``reads``) is skipped — with a warning saying so.

        The softer "the actor can't directly act on this signal" advisory that
        :func:`~deepracer_genesis.envs.signals.check_learnability` also returns is
        **deliberately not emitted here**: it fires on the intended asymmetric
        privileged-critic design (a critic that sees ``state``/progress while a
        pixel-only actor does not — the very pattern the repo is built on), so a
        per-build warning about it would flag correct experiments as suspect.
        That advisory stays available in ``check_learnability`` for opt-in use.
        Coarse per-key routing applies when K.3 is not declared: ``state`` maps
        to all signals, ``camera``/encoder to the pixel-observable subset.
        """
        from ..envs.rewards import cost_reads, deepracer, reward_reads
        from ..envs.signals import check_learnability

        env, policy = self.env, self.policy
        reward_fn = env.reward or deepracer
        r_reads = reward_reads(reward_fn)
        c_reads = cost_reads(env.cost_fn) if env.emits_cost else frozenset()
        if env.reward is not None and not r_reads:
            # an opaque custom reward is exactly the case that SHOULD be
            # checked — say loudly that it cannot be, instead of waiving it
            warnings.warn(
                "custom reward fn %r declares no signal reads: the K.5 "
                "learnability check cannot verify the critic sees its inputs "
                "— decorate it with envs.rewards.reads(...)"
                % getattr(env.reward, "__qualname__", env.reward), stacklevel=2)
        if not r_reads and not c_reads:
            return   # nothing declared to verify

        actor_signals = self._signals_for_keys(set(policy.actor_keys))
        critic_signals = self._signals_for_keys(set(policy.critic_keys))
        problems = check_learnability(
            reward_reads=set(r_reads), cost_reads=set(c_reads),
            actor_signals=actor_signals, critic_signals=critic_signals)
        # only the hard "unlearnable" problems (critic can't see the signal);
        # the soft privileged-critic advisory is intentional, not a warning.
        unlearnable = [p for p in problems if p.startswith("unlearnable")]
        if unlearnable:
            warnings.warn("learnability: " + "; ".join(unlearnable), stacklevel=2)
