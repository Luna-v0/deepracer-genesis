"""The `>>` builder DSL: Stages fold into a spec, `Pipeline.build()` validates.
Build-time only — nothing here runs per-step.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..action_table import ActionTable
    from ..envs.features import FeatureSet
    from ..envs.rewards import RewardFn
    from ..randomization.spaces import Space

from .spec import (
    ActionDRSpec,
    AlgorithmSpec,
    ControlSpec,
    EncoderSpec,
    EnvSpec,
    EvalConfig,
    ExperimentSpec,
    PolicySpec,
    SpecError,
)

# ----------------------------------------------------------------------
# defaults shared by stages
DEFAULT_CNN = {
    "channels": (16, 32, 64),
    "kernels": (8, 4, 3),
    "strides": (4, 2, 1),
    "activation": "relu",
}
DEFAULT_MLP = {"hidden": (256, 128, 64), "activation": "elu"}
DEFAULT_PPO = {
    "clip": 0.2,
    "epochs": 5,
    "minibatches": 4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "lr": 3.0e-4,
    "entropy_coef": 0.01,
    "max_grad_norm": 1.0,
    "horizon": 24,           # rollout steps per env per PPO iteration
}
DEFAULT_PID = (0.05, 0.0005, 0.1)


def _dr_cfg_value(x):
    """Normalize a DR field to its ``cfg['rand']`` shape.

    Accepts a shared :class:`~deepracer_genesis.randomization.spaces.Space`
    (the same type HPO uses — Part H) and emits its ``to_cfg()`` value (a
    ``(lo, hi)`` tuple for ranges, a scalar magnitude for ``SymRange``), or a
    raw tuple/scalar unchanged. Keeps the exact shape ``domain_rand`` expects.

    Args:
        x: A ``Space`` object, a ``(lo, hi)`` tuple, or a scalar.

    Returns:
        The cfg-shaped value (tuple or scalar).
    """
    from ..randomization.spaces import Space
    if isinstance(x, Space):
        return x.to_cfg()
    return tuple(x) if isinstance(x, (list, tuple)) else x


def _action_table(actions, spec=None) -> tuple[tuple, ...] | None:
    """Normalize a policy stage's discrete ``actions`` into a tuple of pairs.

    Accepts either already-normalized ``[-1, 1]`` pairs or an
    :class:`~deepracer_genesis.action_table.ActionTable` in AWS units
    (degrees, m/s), which is validated against the spec's action caps and
    converted to the normalized pairs the env consumes.

    Args:
        actions: ``(steer, speed)`` pairs (any iterable), an ActionTable, or
            None/falsy for a continuous policy.
        spec: The spec as folded so far (its env caps are needed for the AWS
            unit conversion).

    Returns:
        The actions as a tuple of tuples, or None when unset.
    """
    from ..action_table import ActionTable

    if actions is None or (not isinstance(actions, ActionTable) and not actions):
        return None
    if isinstance(actions, ActionTable):
        from .spec import action_caps

        if spec is None or spec.env is None:
            raise ValueError(
                "an ActionTable needs the env stage first (its caps convert "
                "degrees/m/s to the normalized action space)")
        caps = action_caps(spec.env)
        dr = {"throttle_scale": spec.action_dr.throttle_scale,
              "throttle_deadband": spec.action_dr.throttle_deadband}
        actions.validate(caps, dr)
        return actions.normalized(caps, dr)
    return tuple(map(tuple, actions))


# ----------------------------------------------------------------------
class Stage:
    """One slice of the spec: subclasses implement `apply(spec) -> spec` and set
    KIND; `>>` composes stages into a Pipeline.

    Attributes:
        KIND: Category tag used by the pipeline to validate stage ordering/counts.
    """

    KIND: str = "stage"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        """Fold this stage into ``spec``; subclasses must implement this."""
        raise NotImplementedError

    def __rshift__(self, other: Stage | Pipeline) -> Pipeline:
        """Compose this stage with ``other`` into a Pipeline."""
        return Pipeline([self]) >> other


class Pipeline:
    """An ordered chain of Stages, composed with `>>`; `build()` folds and validates.
    Build-time only — nothing here runs per-step.

    Attributes:
        stages: Ordered list of Stages to fold into the spec.
    """

    def __init__(self, stages: Iterable[Stage]) -> None:
        self.stages = list(stages)

    def __rshift__(self, other: Stage | Pipeline) -> Pipeline:
        """Compose this pipeline with ``other`` (stage or pipeline)."""
        extra = other.stages if isinstance(other, Pipeline) else [other]
        return Pipeline(self.stages + extra)

    def _check_structure(self) -> None:
        """Validate stage ordering and per-KIND counts before folding.

        Raises:
            SpecError: On an empty pipeline, a non-Environment first stage,
                a Policy count != 1, or a duplicated single-instance kind.
        """
        if not self.stages:
            raise SpecError("empty pipeline")
        if self.stages[0].KIND != "environment":
            raise SpecError("the first stage must be an Environment; got %s"
                            % type(self.stages[0]).__name__)
        counts: dict[str, int] = {}
        for st in self.stages:
            counts[st.KIND] = counts.get(st.KIND, 0) + 1
        if counts.get("policy", 0) != 1:
            raise SpecError("pipeline must include exactly one Policy stage; got %d"
                            % counts.get("policy", 0))
        for kind, limit in (("environment", 1), ("encoder", 1),
                            ("action_dr", 1), ("control", 1), ("algorithm", 1),
                            ("obs_dr_camera", 1), ("obs_dr_physics", 1),
                            ("eval", 1)):
            if counts.get(kind, 0) > limit:
                raise SpecError("at most %d %s stage(s) allowed; got %d"
                                % (limit, kind, counts[kind]))

    def build(self, **overrides) -> ExperimentSpec:
        """Fold the stages into one spec, infer the algorithm, and validate.

        Args:
            **overrides (Any): ExperimentSpec fields replaced after folding (e.g.
                ``seed``, ``variant`` — the Experiment-authoring attributes).

        Returns:
            The validated, frozen ExperimentSpec.

        Raises:
            SpecError: On stage-ordering violations or any validation failure.
        """
        self._check_structure()
        spec = ExperimentSpec()
        for st in self.stages:
            spec = st.apply(spec)
        if overrides:
            spec = replace(spec, **overrides)
        spec = _infer_algorithm(spec)
        spec.validate()
        return spec


# ----------------------------------------------------------------------
# Environment stages (source; must be first)
@dataclass(frozen=True)
class FeatureEnvironment(Stage):
    """State-vector env: no rendering; the vector is picked by feature_set.

    Attributes:
        feature_set: FeatureSet subclass to assemble the state, or None for default.
        feature_params: Extra parameters for the chosen feature set.
        obs_routing: Per-signal actor/critic routing (Part K.3), or None for a
            single ``state`` vector. When set, ``{"base": (block names...),
            "actor": sel, "critic": sel}`` emits ``obs_actor``/``obs_critic``.
        lookahead_k: Number of upcoming waypoints exposed to the agent.
        tracks: Track names to train on; more than one trains heterogeneously.
        num_envs: Parallel simulation instances.
        random_start: Whether episodes begin at a random track position.
        random_direction: Per-episode CW/CCW flip probability (``False``/``0.0``
            for nominal ``+1``, ``True``/``0.5`` for 50/50, or a float in ``[0, 1]``).
        obs_noise: Per-episode Gaussian std (scalar, ``(lo, hi)`` range, or
            :class:`Space`) added to the actor's feature vector, or None for off.
        max_speed: Top of the speed action range in m/s, or None for the
            physics default.
        episode_length_s: Episode time limit in seconds, or None for the
            30 s default (long tracks need more to be completable).
        max_laps: Truncate the episode after N completed laps (bootstrapped,
            no penalty), or None for endless episodes.
        laps_target: End the episode SUCCESSFULLY once N full lap lengths have
            been driven cleanly, or None for off. An off-track exit still ends
            it early; an unset ``episode_length_s`` derives a per-track time
            guard sized to make N laps achievable.
        v_floor: Conservative pace floor (m/s) the derived guard divides by,
            or None for the 1.2 m/s default.
        control_dt_s: Policy decision period in seconds (a whole multiple of
            the 0.01 s physics step), or None for the 0.02 s / 50 Hz default.
        wheel_speeds: "rolling", or "equal" for the drive before ADR 0015.
        KIND: Stage category tag (environment).
    """

    feature_set: type[FeatureSet] | None = None   # None -> ClassicFeatures
    feature_params: dict | None = None
    obs_routing: dict | None = None              # Part K.3 per-signal routing
    lookahead_k: int = 10
    tracks: tuple[str, ...] = ("reinvent_base",)   # >1 => heterogeneous per-env
    num_envs: int = 512
    random_start: bool = True
    random_direction: bool | float = False     # per-episode CW/CCW flip prob
    obs_noise: Space | tuple[float, float] | float | None = None
    backend: str = "gpu"               # "gpu" | "cpu" (Part M)
    view: str = "none"                 # "none" | "gui" | "spectator" | "topdown"
    realtime_factor: float = 1.0       # viewer pacing (view="gui"); <=0 = uncapped

    max_speed: float | None = None     # action-cap speed in m/s
    episode_length_s: float | None = None   # None -> the 30 s config default
    max_laps: int | None = None        # truncate after N laps (None = endless)
    laps_target: int | None = None     # end SUCCESSFULLY after N clean laps
    v_floor: float | None = None       # pace floor for the derived time guard
    control_dt_s: float | None = None  # decision period (None -> 0.02 s)
    wheel_speeds: str = "rolling"      # "equal" = the drive before ADR 0015

    KIND = "environment"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        noise = (_dr_cfg_value(self.obs_noise)
                 if self.obs_noise is not None else None)
        return replace(spec, env=EnvSpec(
            modality="feature", render="none",
            feature_set=self.feature_set,
            feature_params=dict(self.feature_params or {}),
            obs_routing=dict(self.obs_routing) if self.obs_routing is not None else None,
            obs_noise=noise,
            lookahead_k=self.lookahead_k,
            tracks=tuple(self.tracks), num_envs=self.num_envs,
            random_start=self.random_start,
            random_direction=self.random_direction,
            max_speed=self.max_speed,
            episode_length_s=self.episode_length_s,
            max_laps=self.max_laps,
            laps_target=self.laps_target,
            v_floor=self.v_floor,
            control_dt_s=self.control_dt_s,
            wheel_speeds=self.wheel_speeds,
            backend=self.backend, view=self.view,
            realtime_factor=self.realtime_factor,
        ))


@dataclass(frozen=True)
class CameraEnvironment(Stage):
    """Front-RGB-camera env; >1 `tracks` trains heterogeneously (not on nyx).

    Attributes:
        render: Rendering backend used to produce the camera image.
        resolution: Camera image width and height in pixels.
        fov: Vertical field of view in degrees (Genesis cameras take the
            vertical FOV; 90 renders ~106 deg horizontally at 4:3). The real
            car measures 43.6 deg centre-equivalent (2026-10-16; see
            docs/reference/calibration.md).
        camera_tilt_deg: Downward tilt of the camera below horizontal in
            degrees, or None for the cfg default (5 deg down). The real car
            measures 12.3 deg (2026-10-16).
        look: Opt-in Madrona look, e.g. "calibrated" (envs/look.py): fixed
            exposure, sky and car-camera response applied to every frame
            before the DR chain, or None for the plain render. Madrona only.
        lookahead_k: Number of upcoming waypoints exposed to the agent.
        feature_set: FeatureSet subclass for the auxiliary state, or None for default.
        feature_params: Extra parameters for the chosen feature set.
        tracks: Track names to train on; more than one trains heterogeneously.
        num_envs: Parallel simulation instances.
        random_start: Whether episodes begin at a random track position.
        random_direction: Per-episode CW/CCW flip probability (``False``/``0.0``
            for nominal ``+1``, ``True``/``0.5`` for 50/50, or a float in ``[0, 1]``).
        max_speed: Top of the speed action range in m/s, or None for the
            physics default.
        episode_length_s: Episode time limit in seconds, or None for the
            30 s default (long tracks need more to be completable).
        max_laps: Truncate the episode after N completed laps (bootstrapped,
            no penalty), or None for endless episodes.
        laps_target: End the episode SUCCESSFULLY once N full lap lengths have
            been driven cleanly, or None for off. An off-track exit still ends
            it early; an unset ``episode_length_s`` derives a per-track time
            guard sized to make N laps achievable.
        v_floor: Conservative pace floor (m/s) the derived guard divides by,
            or None for the 1.2 m/s default.
        control_dt_s: Policy decision period in seconds (a whole multiple of
            the 0.01 s physics step), or None for the 0.02 s / 50 Hz default.
        wheel_speeds: "rolling", or "equal" for the drive before ADR 0015.
        frame_interval_s: Spacing of the stacked frames in seconds (a whole
            multiple of the control period), or None for one control period.
        obs_routing: Per-signal routing (Part K.3) of feature blocks into
            ``obs_actor``/``obs_critic`` vectors beside ``camera``, or None for
            the single ``state`` vector. Training only: the ONNX exporter and
            the car node take camera-only actors, so a routed actor cannot be
            exported yet.
        KIND: Stage category tag (environment).
    """

    render: str = "madrona"
    resolution: tuple[int, int] = (160, 120)
    fov: float = 90.0
    camera_tilt_deg: float | None = None    # deg below horizontal (None -> 5)
    look: str | None = None            # opt-in Madrona look (None = plain render)
    frame_stack: int = 4               # frames stacked along channels (contract default)
    lookahead_k: int = 10
    feature_set: type[FeatureSet] | None = None
    feature_params: dict | None = None
    tracks: tuple[str, ...] = ("reinvent_base",)
    num_envs: int = 128
    random_start: bool = True
    random_direction: bool | float = False     # per-episode CW/CCW flip prob
    backend: str = "gpu"               # "gpu" | "cpu" (Part M)
    view: str = "none"                 # "none" | "gui" | "spectator" | "topdown"
    realtime_factor: float = 1.0       # viewer pacing (view="gui"); <=0 = uncapped

    max_speed: float | None = None     # action-cap speed in m/s
    episode_length_s: float | None = None   # None -> the 30 s config default
    max_laps: int | None = None        # truncate after N laps (None = endless)
    laps_target: int | None = None     # end SUCCESSFULLY after N clean laps
    v_floor: float | None = None       # pace floor for the derived time guard
    control_dt_s: float | None = None  # decision period (None -> 0.02 s)
    wheel_speeds: str = "rolling"      # "equal" = the drive before ADR 0015
    frame_interval_s: float | None = None   # stack spacing (None -> control period)
    obs_routing: dict | None = None    # Part K.3 vectors beside the frames

    KIND = "environment"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, env=EnvSpec(
            modality="camera", render=self.render,
            resolution=tuple(self.resolution), fov=self.fov,
            camera_tilt_deg=self.camera_tilt_deg,
            look=self.look,
            frame_stack=self.frame_stack,
            lookahead_k=self.lookahead_k,
            feature_set=self.feature_set,
            feature_params=dict(self.feature_params or {}),
            tracks=tuple(self.tracks),
            num_envs=self.num_envs, random_start=self.random_start,
            random_direction=self.random_direction,
            max_speed=self.max_speed,
            episode_length_s=self.episode_length_s,
            max_laps=self.max_laps,
            laps_target=self.laps_target,
            v_floor=self.v_floor,
            control_dt_s=self.control_dt_s,
            wheel_speeds=self.wheel_speeds,
            frame_interval_s=self.frame_interval_s,
            obs_routing=dict(self.obs_routing) if self.obs_routing is not None else None,
            backend=self.backend, view=self.view,
            realtime_factor=self.realtime_factor,
        ))


@dataclass(frozen=True)
class SafeRLFeatureEnvironment(FeatureEnvironment):
    """Feature env that also emits a cost signal (=> PPO-Lagrangian inferred).

    Attributes:
        cost: Named cost function to accumulate per step.
        budget: Per-episode cost budget for the safety constraint.
    """
    cost: str = "offtrack"
    budget: float = 25.0

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        spec = super().apply(spec)
        return replace(spec, env=replace(
            spec.env, emits_cost=True, cost_fn=self.cost, cost_budget=self.budget))


@dataclass(frozen=True)
class SafeRLCameraEnvironment(CameraEnvironment):
    """Camera env that also emits a cost signal (=> PPO-Lagrangian inferred).

    Attributes:
        cost: Named cost function to accumulate per step.
        budget: Per-episode cost budget for the safety constraint.
    """
    cost: str = "offtrack"
    budget: float = 25.0

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        spec = super().apply(spec)
        return replace(spec, env=replace(
            spec.env, emits_cost=True, cost_fn=self.cost, cost_budget=self.budget))


def discrete_grid(steer_bins: int = 5, speed_bins: int = 2,
                  max_speed_frac: float = 1.0) -> tuple[tuple[float, float], ...]:
    """Build the classic DeepRacer (steer x speed) action grid in [-1, 1] units.

    Args:
        steer_bins: Number of steering values, evenly spaced over [-1, 1].
        speed_bins: Number of speed values; throttle -1 maps to min speed,
            so the bins spread over the upper speed range.
        max_speed_frac: Fraction of full speed reached by the fastest bin.

    Returns:
        Tuple of (steer, speed) pairs, rounded to 3 decimals.
    """
    import numpy as np
    steers = np.linspace(-1.0, 1.0, steer_bins)
    # throttle -1 maps to min speed; spread the bins over the upper range
    speeds = np.linspace(-0.4, -1.0 + 2.0 * max_speed_frac, speed_bins)
    return tuple((round(float(st), 3), round(float(sp), 3))
                 for sp in speeds for st in steers)


# ----------------------------------------------------------------------
# Reward stage
@dataclass(frozen=True)
class RewardShaping(Stage):
    """Set the reward callable (``None`` keeps built-in ``deepracer``) and/or
    its scales and params (contract: ``docs/concepts/rewards-actions.md``).

    Attributes:
        fn: Custom reward callable, or None to keep the built-in reward. May
            return named terms weighted by ``scales``, or the reward itself
            (a bare (N,) tensor, or a ``total`` term with no scales).
        scales: Overrides merged into the default reward-scales dict; leave
            empty for a fn that returns the reward verbatim.
        params: Constants the fn reads via ``env.reward_params`` — part of the
            spec's content hash, so searchable and recorded per run.
        crash_penalty: Terminal off-track/flip penalty override; None keeps
            the -10.0 default. Added AFTER the weighted terms (or the verbatim
            reward) and logged as ``Episode/rew_crash_penalty``.
        KIND: Stage category tag (reward).
    """

    fn: RewardFn | None = None
    scales: dict | None = None
    params: dict | None = None
    crash_penalty: float | None = None

    KIND = "reward"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        env = replace(
            spec.env, reward=self.fn, reward_scales=dict(self.scales or {}),
            reward_params=dict(self.params or {}))
        if self.crash_penalty is not None:
            env = replace(env, crash_penalty=self.crash_penalty)
        return replace(spec, env=env)


# ----------------------------------------------------------------------
# Observation DR stages
@dataclass(frozen=True)
class DomainRandomizationTrackAppearance(Stage):
    """World-appearance DR: each env draws its own per-episode color remap of the
    rendered observation; `strength` in [0, 1] scales all ranges.

    Attributes:
        strength: Magnitude in [0, 1] scaling all color-remap ranges.
        env_map_tint: Per-env Nyx sky-tint range ``(lo, hi)``, or None (Part P.1;
            baked at build -> per-env-fixed, per run).
        env_map_multiplier: Per-env Nyx sky exposure range ``(lo, hi)``, or None.
        KIND: Stage category tag (obs_dr_appearance).
    """

    strength: float = 0.6
    env_map_tint: tuple[float, float] | None = None
    env_map_multiplier: tuple[float, float] | None = None

    KIND = "obs_dr_appearance"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        env_map = {}
        if self.env_map_tint:
            env_map["tint"] = tuple(self.env_map_tint)
        if self.env_map_multiplier:
            env_map["multiplier"] = tuple(self.env_map_multiplier)
        return replace(spec, obs_dr=replace(spec.obs_dr, appearance={
            "world_color": float(self.strength),
        }, env_map=env_map))


@dataclass(frozen=True)
class DomainRandomizationCamera(Stage):
    """Image-augmentation DR applied to the rendered camera observation.

    Attributes:
        brightness: Random brightness scale range, or None to skip.
        contrast: Random contrast scale range, or None to skip.
        saturation: Random saturation scale range, or None to skip.
        hue: Maximum random hue shift.
        blur: Blur augmentation strength.
        cutout: Probability of a cutout patch per frame.
        noise: Additive Gaussian noise sigma.
        gamma: Random gamma/exposure curve range, or None to skip (models the
            render's lack of auto-exposure).
        white_balance: Per-channel gain magnitude (colour cast; also insures
            against the documented Madrona R<->G swap).
        vignette: Max radial corner-darkening strength in [0, 1].
        distortion: Max |radial| barrel/pincushion coefficient (wide-angle lens).
        crop: Max fraction croppable per frame, resized back (FOV/PP jitter).
        shot_noise: Brightness-dependent (sqrt-intensity) sensor noise scale.
        latency_steps: Camera pipeline delay in control steps (stateful; the
            policy sees the frame from this many steps ago).
        frame_drop: Per-step probability of repeating the previous frame (a
            dropped/stale sensor read; stateful).
        pixel_noise: Gaussian per-pixel noise scale added in the render path.
        camera_jitter: Per-env camera geometry DR, drawn once per run: True for
            the defaults, or a dict with ``pitch_deg`` (+/- mount pitch),
            ``pos_m`` (+/- mount position) and ``fov_deg`` (a ``(lo, hi)``
            vertical-FOV range, a crop of the frame rendered at ``fov``).
        camera_mount_height_m: Additive camera-mount z offset, drawn once per
            run: a scalar fixes it for every env, a ``(lo, hi)`` tuple draws
            per env, or None to disable it (the sim's unchanged default
            height). Rides the same ``camera_jitter`` dict as ``height_m``.
            The car's lens is 13.5 cm up, the sim's ~16 cm (-0.025 m; see
            docs/reference/calibration.md).
        camera_stall_p: Probability per second that the camera stream stalls
            (observation freezes, decisions continue on the stale frame —
            the inference-node path); 0 disables it.
        camera_stall_dur: ``(lo, hi)`` stall-duration range in seconds, or
            None for the default ``(1.0, 1.5)``; needs ``camera_stall_p`` > 0.
            The car's stalls lasted at least 1 s (the drive watchdog cut them
            there), so the upper bound is a choice (see
            docs/reference/calibration.md).
        car_lens: Nominal real-car fisheye lens remap (ADR 0013): ``True`` for
            the 2026-12-21 nominal ``(f=510, k1=-0.12, render_scale=1.0)``, a
            dict with ``f`` (px at 640x480), ``k1`` (<= 0, barrel) and optional
            ``render_scale`` (>= 1.0, e.g. 1.5), or None (off). Kept by
            ``strip_dr``.
        car_lens_f_range: Per-episode ``(lo, hi)`` focal-length range in px at
            640x480 around ``car_lens`` (e.g. ``(485, 535)``), or None.
        car_lens_k1_range: Per-episode ``(lo, hi)`` barrel distortion ``k1``
            range (always <= 0, e.g. ``(-0.15, -0.09)``), or None.
        KIND: Stage category tag (obs_dr_camera).
    """

    brightness: tuple[float, float] | None = None
    contrast: tuple[float, float] | None = None
    saturation: tuple[float, float] | None = None
    hue: float = 0.0
    blur: float = 0.0
    cutout: float = 0.0            # probability of a cutout patch per frame
    noise: float = 0.0             # additive gaussian sigma
    gamma: tuple[float, float] | None = None
    white_balance: float = 0.0     # per-channel gain magnitude
    vignette: float = 0.0          # max corner-darkening strength
    distortion: float = 0.0        # max |radial| barrel coefficient
    crop: float = 0.0              # max crop fraction, resized back (FOV jitter)
    shot_noise: float = 0.0        # sqrt-intensity sensor noise scale
    latency_steps: int = 0         # camera pipeline delay in steps (stateful)
    frame_drop: float = 0.0        # prob of repeating the previous frame (stateful)
    camera_stall_p: float = 0.0            # prob/s of a multi-second stall (stateful)
    camera_stall_dur: tuple[float, float] | None = None   # U(lo, hi) s; None -> (1.0, 1.5)
    pixel_noise: float = 0.0       # gaussian render-path noise (renderer applies)
    camera_jitter: bool | dict = False
    camera_mount_height_m: tuple[float, float] | float | None = None
    car_lens: bool | dict | None = None
    car_lens_f_range: tuple[float, float] | None = None
    car_lens_k1_range: tuple[float, float] | None = None

    KIND = "obs_dr_camera"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        aug = {}
        if self.brightness:    aug["brightness"] = tuple(self.brightness)
        if self.contrast:      aug["contrast"] = tuple(self.contrast)
        if self.saturation:    aug["saturation"] = tuple(self.saturation)
        if self.hue:           aug["hue"] = self.hue
        if self.blur:          aug["blur"] = self.blur
        if self.cutout:        aug["cutout"] = self.cutout
        if self.noise:         aug["noise"] = self.noise
        if self.gamma:         aug["gamma"] = tuple(self.gamma)
        if self.white_balance: aug["white_balance"] = self.white_balance
        if self.vignette:      aug["vignette"] = self.vignette
        if self.distortion:    aug["distortion"] = self.distortion
        if self.crop:          aug["crop"] = self.crop
        if self.shot_noise:    aug["shot_noise"] = self.shot_noise
        if self.latency_steps: aug["latency_steps"] = self.latency_steps
        if self.frame_drop:    aug["frame_drop"] = self.frame_drop
        if self.camera_stall_p:
            aug["camera_stall_p"] = self.camera_stall_p
            dur = self.camera_stall_dur or (1.0, 1.5)
            aug["camera_stall_dur"] = tuple(float(v) for v in dur)
        if self.camera_jitter is True:
            jitter = {"pitch_deg": 2.0, "pos_m": 0.005}
        elif isinstance(self.camera_jitter, dict):
            jitter = dict(self.camera_jitter)
        else:
            jitter = {}
        if self.camera_mount_height_m is not None:
            h = self.camera_mount_height_m
            jitter = dict(jitter)
            jitter["height_m"] = ((float(h), float(h))
                                  if isinstance(h, (int, float))
                                  else tuple(float(v) for v in h))
        lens = None
        if self.car_lens is True:
            from ..randomization.car_lens import NOMINAL_F_PX, NOMINAL_K1
            lens = {"f": NOMINAL_F_PX, "k1": NOMINAL_K1, "render_scale": 1.0}
        elif isinstance(self.car_lens, dict):
            from ..randomization.car_lens import NOMINAL_F_PX, NOMINAL_K1
            lens = {
                "f": NOMINAL_F_PX,
                "k1": NOMINAL_K1,
                "render_scale": 1.0,
                **self.car_lens,
            }
        elif self.car_lens not in (None, False):
            lens = self.car_lens
        f_range = (
            tuple(self.car_lens_f_range)
            if isinstance(self.car_lens_f_range, (list, tuple))
            else self.car_lens_f_range
        )
        k1_range = (
            tuple(self.car_lens_k1_range)
            if isinstance(self.car_lens_k1_range, (list, tuple))
            else self.car_lens_k1_range
        )
        return replace(spec, obs_dr=replace(
            spec.obs_dr,
            image_aug=aug,
            camera_jitter=jitter,
            pixel_noise=self.pixel_noise,
            car_lens=lens,
            car_lens_f_range=f_range,
            car_lens_k1_range=k1_range,
        ))


@dataclass(frozen=True)
class DomainRandomizationPhysics(Stage):
    """Physics DR: per-env randomization of friction, mass, and actuator gains.

    Attributes:
        friction: Friction scale range.
        mass: Per-link mass shift magnitude in kg.
        com: Per-link center-of-mass shift magnitude in meters.
        gains: Steering/wheel gain scale range.
        armature: Joint armature value range.
        track_width: Per-episode scale on the rulebook track half-width
            (feature mode only; off = (1.0, 1.0)). The rendered mesh width is
            fixed, so a camera view would desync — the env applies this only in
            feature mode (ignored for camera envs).
        KIND: Stage category tag (obs_dr_physics).
    """

    # each field accepts a shared Space (FloatRange/SymRange — Part H) or a
    # raw tuple/scalar; normalized to the cfg shape at build via _dr_cfg_value.
    friction: Space | tuple[float, float] = (0.6, 1.4)
    mass: Space | float = 0.2              # +- kg per link
    com: Space | float = 0.01              # +- m per link
    gains: Space | tuple[float, float] = (0.8, 1.2)
    armature: Space | tuple[float, float] = (0.0, 0.01)
    track_width: Space | tuple[float, float] = (1.0, 1.0)  # off by default

    KIND = "obs_dr_physics"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        physics = {
            "friction_range": _dr_cfg_value(self.friction),
            "mass_shift_kg": _dr_cfg_value(self.mass),
            "com_shift_m": _dr_cfg_value(self.com),
            "steer_kp_scale": _dr_cfg_value(self.gains),
            "wheel_kv_scale": _dr_cfg_value(self.gains),
            "armature_range": _dr_cfg_value(self.armature),
            "track_width_scale": _dr_cfg_value(self.track_width),
        }
        return replace(spec, obs_dr=replace(spec.obs_dr, physics=physics))


# ----------------------------------------------------------------------
# Encoder stage
@dataclass(frozen=True)
class FrozenCNNToFeatureVector(Stage):
    """Encoder stage: a frozen CNN checkpoint maps images to a feature vector.

    Attributes:
        checkpoint: Path to the frozen CNN weights, or empty for none.
        output_dim: Size of the produced feature vector.
        layer: Named layer to read features from, or None for the default.
        out_key: Observation key under which the encoded vector is stored.
        KIND: Stage category tag (encoder).
    """

    checkpoint: str = ""
    output_dim: int = 256
    layer: str | None = None
    out_key: str = "encoded"

    KIND = "encoder"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, encoder=EncoderSpec(
            kind="frozen_cnn", checkpoint=self.checkpoint or None,
            output_dim=self.output_dim, layer=self.layer, out_key=self.out_key,
        ))


# ----------------------------------------------------------------------
# Policy stages (exactly one)
@dataclass(frozen=True)
class AsymmetricCameraPolicy(Stage):
    """Actor-critic policy where the critic sees extra keys beyond the camera.

    Attributes:
        actor_keys: Observation keys fed to the actor network.
        critic_keys: Observation keys fed to the critic network.
        cnn: CNN configuration override, or None for the default.
        mlp: MLP configuration override, or None for the default.
        actions: Discrete (steer, speed) pairs, or None for continuous control.
        KIND: Stage category tag (policy).
    """

    actor_keys: tuple[str, ...] = ("camera",)
    critic_keys: tuple[str, ...] = ("camera", "state")
    cnn: dict | None = None
    mlp: dict | None = None
    actions: tuple | ActionTable | None = None   # (steer, speed) pairs => discrete
    distribution: dict | None = None   # rsl-rl distribution_cfg overrides

    KIND = "policy"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, policy=PolicySpec(
            actor_keys=tuple(self.actor_keys), critic_keys=tuple(self.critic_keys),
            cnn=dict(self.cnn or DEFAULT_CNN), mlp=dict(self.mlp or DEFAULT_MLP),
            actions=_action_table(self.actions, spec),
            distribution=dict(self.distribution) if self.distribution else None,
        ))


@dataclass(frozen=True)
class VectorPolicy(Stage):
    """Shared-encoder MLP policy over state vectors (actor and critic share keys).

    Attributes:
        keys: Observation keys fed to both actor and critic.
        mlp: MLP configuration override, or None for the default.
        actions: Discrete (steer, speed) pairs, or None for continuous control.
        KIND: Stage category tag (policy).
    """

    keys: tuple[str, ...] = ("state",)
    mlp: dict | None = None
    actions: tuple | ActionTable | None = None   # (steer, speed) pairs => discrete

    KIND = "policy"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, policy=PolicySpec(
            actor_keys=tuple(self.keys), critic_keys=tuple(self.keys),
            cnn=None, mlp=dict(self.mlp or DEFAULT_MLP),
            actions=_action_table(self.actions, spec),
        ))


@dataclass(frozen=True)
class AsymmetricVectorPolicy(Stage):
    """MLP policy over state vectors with distinct actor and critic key sets.

    Attributes:
        actor_keys: Observation keys fed to the actor network.
        critic_keys: Observation keys fed to the critic network.
        mlp: MLP configuration override, or None for the default.
        actions: Discrete (steer, speed) pairs, or None for continuous control.
        KIND: Stage category tag (policy).
    """

    actor_keys: tuple[str, ...] = ("state",)
    critic_keys: tuple[str, ...] = ("state",)
    mlp: dict | None = None
    actions: tuple | ActionTable | None = None   # (steer, speed) pairs => discrete

    KIND = "policy"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, policy=PolicySpec(
            actor_keys=tuple(self.actor_keys), critic_keys=tuple(self.critic_keys),
            cnn=None, mlp=dict(self.mlp or DEFAULT_MLP),
            actions=_action_table(self.actions, spec),
        ))


# ----------------------------------------------------------------------
# Action DR stage
@dataclass(frozen=True)
class DomainRandomizationActions(Stage):
    """Action DR: adds noise and latency to the agent's commanded actions.

    The noise and the steering asymmetry act on the actuated command only:
    the policy is observed and penalised on the command it chose. The
    measured car values and their sources are in
    docs/reference/calibration.md.

    Attributes:
        steer_noise: Standard deviation of steering noise.
        speed_noise: Standard deviation of speed noise.
        delay_steps: Number of steps to delay applied actions (legacy; the
            features read the delayed command — prefer ``latency_ms``).
        latency_ms: Per-episode command latency range ``(lo, hi)`` in ms, or
            None (ADR 0005; catalog placeholder 30–90 until the Evo is
            measured). Resolved to whole 10 ms physics substeps.
        latency_jitter_ms: Uniform ``±`` jitter on each decision's latency.
        decision_drop: Per-decision probability the command is dropped (the
            previous one holds one more period).
        steer_asym_ratio_range: Per-episode left/right steering-gain ratio
            ``(lo, hi)`` (log-uniform), or None to disable steering
            asymmetry (2026-10-17 car-pull calibration: the EVO pulls ~1.5x
            to one side).
        steer_asym_trim: Trim magnitude; the per-episode draw is
            ``b ~ U(-trim, trim)``, added after the gain. 0 disables it.
        steer_asym_symmetric_frac: Fraction of episodes forced to the
            symmetric draw ``(g_L, g_R, b) = (1, 1, 0)`` instead.
        throttle_scale: Stock navigation-node throttle-curve scale
            (``throttle = scale * (-1.2x^2 + 2.2x)``), or None to keep the
            direct linear action->speed map (today's behaviour).
        throttle_deadband: Static-friction threshold on the throttle
            fraction below which the car does not move (speed forced to 0);
            needs ``throttle_scale`` set.
        steer_curve: Measured steering response knots
            ``((command, degrees), ...)``, or None for the linear 30 deg map.
        steer_curve_left_gain: Per-episode ``(lo, hi)`` left-side gain around
            ``steer_curve``, or None.
        steer_curve_right_gain: Per-episode ``(lo, hi)`` right-side gain around
            ``steer_curve``, or None.
        steer_curve_offset_deg: Per-episode ``(lo, hi)`` zero-command offset
            in degrees around ``steer_curve``, or None.
        throttle_mps_per_unit: Per-episode ``(lo, hi)`` speed in m/s per unit
            throttle (needs ``throttle_scale``), or None.
        throttle_deadband_range: Per-episode ``(lo, hi)`` breakaway throttle
            threshold in ``[0, 1)`` (needs ``throttle_scale``), or None.
        throttle_accel_limit: Per-episode ``(lo, hi)`` rise limit of the
            wheel-speed target in m/s^2 (needs ``throttle_scale``), or None.
        throttle_decel_limit: Per-episode ``(lo, hi)`` fall limit of the
            wheel-speed target in m/s^2 (needs ``throttle_scale``), or None.
        throttle_start_delay_s: Per-episode ``(lo, hi)`` start delay in seconds
            (needs ``throttle_scale``), or None.
        KIND: Stage category tag (action_dr).
    """

    steer_noise: float = 0.0
    speed_noise: float = 0.0
    delay_steps: int = 0
    latency_ms: tuple[float, float] | None = None
    latency_jitter_ms: float = 0.0
    decision_drop: float = 0.0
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

    KIND = "action_dr"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        def _pair(val):
            return tuple(float(v) for v in val) if val is not None else None

        return replace(spec, action_dr=ActionDRSpec(
            steer_noise=self.steer_noise, speed_noise=self.speed_noise,
            delay_steps=self.delay_steps,
            latency_ms=_pair(self.latency_ms),
            latency_jitter_ms=float(self.latency_jitter_ms),
            decision_drop=float(self.decision_drop),
            steer_asym_ratio_range=_pair(self.steer_asym_ratio_range),
            steer_asym_trim=float(self.steer_asym_trim),
            steer_asym_symmetric_frac=float(self.steer_asym_symmetric_frac),
            throttle_scale=(float(self.throttle_scale)
                            if self.throttle_scale is not None else None),
            throttle_deadband=float(self.throttle_deadband),
            steer_curve=(tuple((float(x), float(d)) for x, d in self.steer_curve)
                         if self.steer_curve else None),
            steer_curve_left_gain=_pair(self.steer_curve_left_gain),
            steer_curve_right_gain=_pair(self.steer_curve_right_gain),
            steer_curve_offset_deg=_pair(self.steer_curve_offset_deg),
            throttle_mps_per_unit=_pair(self.throttle_mps_per_unit),
            throttle_deadband_range=_pair(self.throttle_deadband_range),
            throttle_accel_limit=_pair(self.throttle_accel_limit),
            throttle_decel_limit=_pair(self.throttle_decel_limit),
            throttle_start_delay_s=_pair(self.throttle_start_delay_s),
        ))


# ----------------------------------------------------------------------
# Control stage (optional; corrects the command between policy and actuators)
@dataclass(frozen=True)
class OutputControl(Stage):
    """Opt-in PID controller on the policy's command, before the actuator DR.

    The loops correct the command the actuator receives from the measured
    state, while the policy's own action (its features, its action-rate
    penalty) stays what it chose. Both loops are off by default; the stage
    exists so an experiment can differ from a no-controller run only in this
    one slice. Gains and their units are documented in
    :mod:`deepracer_genesis.control.schema`.

    Attributes:
        steer: Steering-loop config dict (``kp``/``ki``/``kd``/``i_clamp``/
            ``ff_gain``), or None for no steering correction.
        speed: Speed-loop config dict (``kp``/``ki``/``kd``/``i_clamp``/
            ``rate_mps2``/``deadband``/...), or None for no speed correction.
        KIND: Stage category tag (control).
    """

    steer: dict | None = None
    speed: dict | None = None
    observe_state: bool = False

    KIND = "control"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, control=ControlSpec(
            steer=(dict(self.steer) if self.steer is not None else None),
            speed=(dict(self.speed) if self.speed is not None else None),
            observe_state=bool(self.observe_state),
        ))


# ----------------------------------------------------------------------
# Algorithm stages (optional terminal; usually inferred)
@dataclass(frozen=True)
class PPO(Stage):
    """Algorithm stage configuring standard PPO hyperparameters.

    Attributes:
        clip: PPO surrogate clipping range.
        epochs: Optimization epochs per iteration.
        minibatches: Minibatches per epoch.
        gamma: Reward discount factor.
        gae_lambda: GAE smoothing coefficient.
        lr: Optimizer learning rate.
        entropy_coef: Entropy bonus coefficient.
        max_grad_norm: Gradient-norm clipping threshold.
        horizon: Rollout steps per env per iteration.
        schedule: "adaptive" retunes lr from the measured KL, "fixed" keeps it.
        desired_kl: KL target the adaptive schedule steers toward.
        horizon_s: Discount time horizon in SECONDS, or None to use ``gamma``
            per step. When set, ``gamma = exp(-control_dt / horizon_s)`` at the
            env's control period (2.0 s gives 0.99005 at 50 Hz), so HPO can
            search the horizon independently of the decision rate (ADR 0005).
        lam_horizon_s: GAE lambda time horizon in seconds, or None to use
            ``gae_lambda`` per step; same mapping as ``horizon_s``.
        KIND: Stage category tag (algorithm).
    """

    clip: float = 0.2
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 3.0e-4
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    horizon: int = 24
    schedule: str = "adaptive"
    desired_kl: float = 0.01
    horizon_s: float | None = None
    lam_horizon_s: float | None = None

    KIND = "algorithm"

    def _ppo_dict(self) -> dict:
        """Return the PPO hyperparameter dict; time horizons only when set."""
        ppo = {
            "clip": self.clip, "epochs": self.epochs,
            "minibatches": self.minibatches, "gamma": self.gamma,
            "gae_lambda": self.gae_lambda, "lr": self.lr,
            "entropy_coef": self.entropy_coef,
            "max_grad_norm": self.max_grad_norm, "horizon": self.horizon,
            "schedule": self.schedule, "desired_kl": self.desired_kl,
        }
        # time horizons enter the dict only when set (hash-stable when unset)
        if self.horizon_s is not None:
            ppo["horizon_s"] = self.horizon_s
        if self.lam_horizon_s is not None:
            ppo["lam_horizon_s"] = self.lam_horizon_s
        return ppo

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, algorithm=AlgorithmSpec(cls=None, ppo=self._ppo_dict()))


@dataclass(frozen=True)
class PPOLagrangian(PPO):
    """PPO with a Lagrangian safety constraint driven by a PID multiplier.

    Attributes:
        budget: Per-episode cost budget, or None to take from the env stage.
        pid: PID gains updating the Lagrange multiplier.
        cost_gae_lambda: GAE smoothing coefficient for the cost advantage.
        lambda_init: Initial Lagrange multiplier value.
    """

    budget: float | None = None          # None => taken from the env stage
    pid: tuple[float, float, float] = DEFAULT_PID
    cost_gae_lambda: float = 0.95
    lambda_init: float = 0.0

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        # cls left None: cost/safe-RL is gated at run() pending an rsl-rl Lagrangian
        return replace(spec, algorithm=AlgorithmSpec(
            cls=None, ppo=self._ppo_dict(),
            lagrangian={
                "budget": self.budget, "pid": tuple(self.pid),
                "cost_gae_lambda": self.cost_gae_lambda,
                "lambda_init": self.lambda_init,
            },
        ))


@dataclass(frozen=True)
class Algo(PPO):
    """Terminal stage selecting a CUSTOM Algorithm class directly; PPO fields
    are generic on-policy knobs and `params` carries algorithm-specific args.

    Attributes:
        cls: Algorithm class to instantiate, or None for the built-in PPO.
        params: Algorithm-specific arguments passed through.
    """

    cls: type | None = None
    params: dict | None = None

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, algorithm=AlgorithmSpec(
            cls=self.cls, ppo=self._ppo_dict(), params=dict(self.params or {})))


# ----------------------------------------------------------------------
# Evaluation stage (optional; sets the first-class EvalConfig — Part N)
@dataclass(frozen=True)
class Evaluation(Stage):
    """Configure evaluation: out-of-loop real-track holdout eval + charts.

    Attributes:
        real_tracks: holdout tracks evaluated independently after training
            (empty = no holdout eval). Pass e.g. ``TrackDataset().holdout``.
        eval_num_envs: parallel envs per eval rollout.
        eval_episodes: Reserved for compatibility. Each env scores one attempt.
        charts: render eval figures — periodic/holdout trajectory images and
            the run's ``charts/`` folder (matplotlib, optional extra). Output
            only: off changes no record, metric or checkpoint.
        gui: open the interactive viewer during the out-of-loop holdout eval so
            you can watch the policy drive each real track (needs a display;
            keep eval_num_envs small).
        telemetry_envs: envs recorded in periodic-eval telemetry (None = all).
        keep_checkpoints: ``"best_last"`` (model.pt + last + best) or ``"all"``.
        best_metric: higher-is-better eval metric that picks ``model_best.pt``.
        keep_dr: catalog knob names kept ACTIVE in the out-of-loop holdout
            while every other knob stays nominal (empty = today's nominal
            holdout; ``("*",)`` = the whole training condition). A study whose
            condition is a randomised knob must name it here, or the holdout
            scores the policy where the treatment is absent. None is "not said":
            nominal, but a campaign then keeps the whole training condition.
        eval_seed: optional evaluation seed shared across training seeds (None
            falls back to ``spec.seed``).
        KIND: Stage category tag (eval).
    """

    real_tracks: tuple[str, ...] = ()
    eval_num_envs: int = 64
    eval_episodes: int | None = None
    charts: bool = True
    gui: bool = False
    telemetry_envs: int | None = 64
    keep_checkpoints: str = "best_last"
    best_metric: str = "mean_progress_m"
    keep_dr: tuple[str, ...] | None = None    # None -> nothing is kept
    eval_seed: int | None = None

    KIND = "eval"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        return replace(spec, eval=EvalConfig(
            real_tracks=tuple(self.real_tracks),
            eval_num_envs=self.eval_num_envs,
            eval_episodes=self.eval_episodes,
            charts=self.charts,
            gui=self.gui,
            telemetry_envs=self.telemetry_envs,
            keep_checkpoints=self.keep_checkpoints,
            best_metric=self.best_metric,
            keep_dr=tuple(self.keep_dr or ()),
            eval_seed=self.eval_seed))


# ----------------------------------------------------------------------
def _infer_algorithm(spec: ExperimentSpec) -> ExperimentSpec:
    """Cost-emitting env => PPO-Lagrangian; else PPO. Fill missing budgets."""
    env = spec.env
    if spec.algorithm is None:
        if env is not None and env.emits_cost:
            # cls None: cost/safe-RL is gated at run() pending an rsl-rl Lagrangian
            algo = AlgorithmSpec(cls=None, ppo=dict(DEFAULT_PPO),
                                 lagrangian={
                                     "budget": env.cost_budget,
                                     "pid": DEFAULT_PID,
                                     "cost_gae_lambda": 0.95,
                                     "lambda_init": 0.0,
                                 })
        else:
            algo = AlgorithmSpec(cls=None, ppo=dict(DEFAULT_PPO))
        return replace(spec, algorithm=algo)
    algo = spec.algorithm
    if (algo.requires_cost and algo.lagrangian.get("budget") is None
            and env is not None and env.cost_budget is not None):
        lag = dict(algo.lagrangian, budget=env.cost_budget)
        return replace(spec, algorithm=replace(algo, lagrangian=lag))
    return spec
