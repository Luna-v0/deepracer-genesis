"""The single declarative catalog of every domain-randomization knob (Part L).

Each knob maps to its :class:`~deepracer_genesis.randomization.spaces.Space`
(suggested default range), the layer it is *applied* at (definitions live in
this folder; application stays where it must — physics before stepping, visual
in the renderer, action/image DR env-side in the sim step), the ``cfg`` key it
lands in, and the signal(s) it perturbs (the Part K vocabulary). DR, HPO, and
the build-time observability check can all read this one table.

The table also carries the **compatibility matrix**: which env modalities a
knob has any effect in (``modalities``) and, for camera envs, which renderers
actually apply it (``renderers``). ``ExperimentSpec.validate()`` enforces the
matrix so an unsupported knob refuses to build instead of silently sampling
nothing — a renderer limitation is a one-line edit here, not a code branch.

Each knob additionally declares its **one-knob ablation arm**: the explicit
``wide`` value a study widens it to, the spec ``target`` that value lands in,
and the ``requires`` knobs that must accompany it (``arm_for`` turns one knob
into that arm; which arms a study actually runs is the notebook's choice, so
no default grid lives here). Nothing is inferred from ``cfg_key`` strings or
type hints.

This is documentation-as-data: importing it has no effect on a run. The
suggested ``Space`` defaults are starting points, not the live config values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .spaces import Choice, FloatRange, IntRange, Space, SymRange

Layer = Literal["physics", "visual", "actuation", "image", "geometry"]
#: the thesis grouping of the sim2real gap a knob closes (DISSERTATION.md):
#: what the policy SEES (observation), how the car RESPONDS (dynamics), or
#: what it is asked to DO (task). Data only — nothing dispatches on it.
Group = Literal["observation", "dynamics", "task"]

# compatibility-matrix shorthands (see Knob.modalities / Knob.renderers)
_BOTH = frozenset({"camera", "feature"})
_CAMERA = frozenset({"camera"})
_FEATURE = frozenset({"feature"})
_ALL_RENDERERS = frozenset({"madrona", "nyx", "rasterizer"})
# per-env mount jitter writes the camera attach offset: batched on Madrona,
# per-camera on the rasterizer; Nyx has ONE shared sensor offset (unsupported)
_MOUNT_RENDERERS = frozenset({"madrona", "rasterizer"})
# per-env sky env maps exist only as Nyx EnvironmentMapAssets baked at build;
# Madrona replicates its lights identically into every world (no per-env light)
_NYX_ONLY = frozenset({"nyx"})


@dataclass(frozen=True)
class Knob:
    """One randomizable quantity.

    Attributes:
        name: Human-readable knob name.
        space: Suggested search/sample range (a ``Space``).
        layer: Where the knob is applied (physics/visual/actuation/image).
        cfg_key: Dotted config location the knob's value lands in.
        signals: Names of the signals this knob perturbs (Part K vocabulary).
        note: Optional clarification.
        modalities: Env modalities where the knob has any effect at all.
        renderers: Camera renderers under which the knob acts; consulted only
            when the effective modality is camera (feature envs render
            nothing, so the axis is meaningless there).
        group: Thesis grouping (observation / dynamics / task) for ablations.
        wide: Explicit value a one-knob ablation arm widens this knob to, in
            the shape the target field expects (a ``(lo, hi)`` range, a scalar
            magnitude, an int, a probability); required on every arm knob.
        target: Explicit spec route ``(container, field)`` the wide value is
            written to — e.g. ``("obs_dr.physics", "friction_range")``,
            ``("action_dr", "latency_ms")``, ``("env", "obs_noise")``.
        requires: Knob names that must be active for this knob to act; a knob
            with any requirement cannot be a one-knob arm.
        arm: Whether the knob is offered as a standalone one-knob ablation arm
            (``False`` for settings that are not a per-env DR draw).
    """

    name: str
    space: Space
    layer: Layer
    cfg_key: str
    signals: tuple[str, ...] = ()
    note: str = ""
    modalities: frozenset[str] = _BOTH
    renderers: frozenset[str] = _ALL_RENDERERS
    group: Group = field(kw_only=True)
    wide: Any = None
    target: tuple[str, str] | None = None
    requires: tuple[str, ...] = ()
    arm: bool = True

    def applies_in(self, modality: str) -> bool:
        """Whether this knob has any effect in ``modality``.

        Args:
            modality: Env modality to test (``"feature"`` or ``"camera"``).

        Returns:
            True if the knob's compatibility matrix lists the modality.
        """
        return modality in self.modalities

    def arm_reason(self, modality: str | None = None) -> str | None:
        """Why this knob cannot be a standalone one-knob arm, if it cannot.

        Args:
            modality: Optional env modality to check alongside the arm flags;
                when omitted only ``requires``/``arm`` are considered.

        Returns:
            None for a valid arm, else a short human-readable reason
            mentioning the modality, the missing companion, or the flag.
        """
        if modality is not None and not self.applies_in(modality):
            return f"does not apply in {modality!r} mode"
        if self.requires:
            return "needs " + ", ".join(self.requires) + " set"
        if not self.arm:
            return "not a per-env DR draw (not a one-knob arm)"
        return None


CATALOG: list[Knob] = [
    # ---- physics (applied ONCE per run, before stepping) ----
    Knob("friction", FloatRange(0.6, 1.4), "physics", "rand.friction_range",
         ("v_forward", "lateral"), "per-link friction ratio",
         wide=(0.6, 1.4), target=("obs_dr.physics", "friction_range"),
         group="dynamics"),
    Knob("mass_shift", SymRange(0.05), "physics", "rand.mass_shift_kg",
         ("v_forward",), "+/- kg per link",
         wide=0.2, target=("obs_dr.physics", "mass_shift_kg"),
         group="dynamics"),
    Knob("com_shift", SymRange(0.01), "physics", "rand.com_shift_m",
         ("lateral", "yaw_rate"), "+/- m per link, 3 axes",
         wide=0.01, target=("obs_dr.physics", "com_shift_m"),
         group="dynamics"),
    Knob("steer_kp_scale", FloatRange(0.8, 1.2), "physics", "rand.steer_kp_scale",
         ("heading_err",), "scales steering kp and kv",
         wide=(0.8, 1.2), target=("obs_dr.physics", "steer_kp_scale"),
         group="dynamics"),
    Knob("wheel_kv_scale", FloatRange(0.8, 1.2), "physics", "rand.wheel_kv_scale",
         ("v_forward",),
         wide=(0.8, 1.2), target=("obs_dr.physics", "wheel_kv_scale"),
         group="dynamics"),
    Knob("armature", FloatRange(0.0, 0.01), "physics", "rand.armature_range",
         ("v_forward", "yaw_rate"),
         wide=(0.0, 0.01), target=("obs_dr.physics", "armature_range"),
         group="dynamics"),
    # ---- geometry (applied in the rulebook / spawn per episode) ----
    Knob("track_width_scale", FloatRange(0.9, 1.15), "geometry", "rand.track_width_scale",
         ("off_track", "lateral", "half_width"),
         "per-episode scale on rulebook half-width; feature mode only (the "
         "mesh is fixed at build, so a camera env would see a road that "
         "contradicts the rules). Visible width under camera = width-variant "
         "tracks: tools.track_builder.width_variants()",
         wide=(0.85, 1.15), target=("obs_dr.physics", "track_width_scale"),
         modalities=_FEATURE, group="task"),
    Knob("direction", FloatRange(0.0, 0.5), "geometry", "spawn.random_direction",
         ("heading_err", "lateral", "d_progress", "camera"),
         "per-episode probability of reversing driving direction (CW vs CCW); "
         "0.0 / False = nominal (+1 only), 0.5 / True = 50/50 coin flip; "
         "stripped to nominal (+1) during holdout/nominal evaluation",
         wide=0.5, target=("env", "random_direction"),
         modalities=_BOTH, group="task"),
    # ---- observation noise (feature mode only, resampled per episode) ----
    # The feature-vector analogue of pixel noise: a per-episode Gaussian std
    # drawn on reset_idx and added to the actor's state vector at obs assembly
    # (base_env._post_physics). Listed under the actuation layer because Layer
    # has no separate feature-observation bucket; group="observation" is the
    # real thesis grouping.
    Knob("obs_noise", FloatRange(0.0, 0.05), "actuation", "obs.obs_noise",
         ("v_forward", "v_lateral", "yaw_rate", "lateral", "half_width",
          "heading_err", "actions"),
         "per-episode gaussian std (scalar or (lo, hi) range) added to the "
         "actor's feature vector (feature mode only; the critic keeps the "
         "clean vector), 0 / (0, 0) = off",
         wide=0.02, target=("env", "obs_noise"),
         modalities=_FEATURE, group="observation"),
    # ---- visual (applied in the renderer) ----
    Knob("world_color", FloatRange(0.0, 0.6), "visual", "vision.appearance.world_color",
         ("camera",), "per-episode YIQ remap strength",
         wide=0.6, target=("obs_dr.appearance", "world_color"),
         modalities=_CAMERA, group="observation"),
    Knob("camera_pitch_jitter", SymRange(2.0), "visual", "rand.camera_pitch_jitter_deg",
         ("camera",), "+/- deg mount pitch (per env, once per run)",
         wide=2.0, target=("obs_dr.camera_jitter", "pitch_deg"),
         modalities=_CAMERA, renderers=_MOUNT_RENDERERS, group="observation"),
    Knob("camera_pos_jitter", SymRange(0.01), "visual", "rand.camera_pos_jitter_m",
         ("camera",), "+/- m mount position (per env, once per run)",
         wide=0.01, target=("obs_dr.camera_jitter", "pos_m"),
         modalities=_CAMERA, renderers=_MOUNT_RENDERERS, group="observation"),
    # Provenance: car lens 13.5 cm above the floor (hand-measured 2026-10-16,
    # an input to the camera FOV fit); sim camera_link ~0.16 m at spawn (read
    # off the built scene 2026-10-17) -> the calibrated example's -0.025.
    # docs/reference/calibration.md#camera-mount-height
    Knob("camera_mount_height", FloatRange(-0.05, 0.05), "visual",
         "rand.camera_mount_height_m", ("camera",),
         "additive z offset on the camera mount, drawn once per run (same "
         "mechanism as camera_pos_jitter, applied along the camera_link's own "
         "axis — tilted ~15 deg from vertical by the URDF mount angle, so a "
         "pure-vertical delta needs a small compensation); (0, 0) = off, the "
         "sim's unchanged default (~16 cm); the measured car value is 13.5 cm "
         "(car-session-2026-10-16: lens height, hand-measured)",
         wide=(-0.03, -0.02), target=("obs_dr.camera_jitter", "height_m"),
         modalities=_CAMERA, renderers=_MOUNT_RENDERERS, group="observation"),
    # every renderer takes one fov per camera, so the per-env FOV is a centre
    # crop-zoom of the frame rendered at EnvSpec.fov (renderers._CameraRenderer)
    # Provenance: the car's vertical FOV is 43.6 +/-1 deg centre-equivalent,
    # 47.2 +/-2 edge to edge (2026-10-16, one taped-grid frame, pinhole and
    # fisheye fits). The suggested 50-90 below does NOT contain it; the
    # calibrated example uses 38-52. docs/reference/calibration.md#vertical-fov
    Knob("camera_fov_range", FloatRange(50.0, 90.0), "visual",
         "vision.camera_fov_range", ("camera",),
         "per-env vertical FOV range in deg (once per run), a centre crop-zoom "
         "of the frame rendered at EnvSpec.fov, so hi must not exceed fov",
         wide=(38.0, 52.0), target=("obs_dr.camera_jitter", "fov_deg"),
         modalities=_CAMERA, group="observation"),
    Knob("car_lens_f_range", FloatRange(485.0, 535.0), "visual",
         "vision.car_lens_f_range", ("camera",),
         "per-episode car-lens focal-length range in px at 640x480 (nominal "
         "510); needs car_lens set; None = off",
         wide=(485.0, 535.0), target=("obs_dr", "car_lens_f_range"),
         requires=("car_lens",), modalities=_CAMERA, group="observation"),
    Knob("car_lens_k1_range", FloatRange(-0.15, -0.09), "visual",
         "vision.car_lens_k1_range", ("camera",),
         "per-episode car-lens barrel distortion k1 range (always <= 0, "
         "nominal -0.12); needs car_lens set; None = off",
         wide=(-0.15, -0.09), target=("obs_dr", "car_lens_k1_range"),
         requires=("car_lens",), modalities=_CAMERA, group="observation"),
    Knob("pixel_noise", FloatRange(0.0, 0.05), "visual", "vision.pixel_noise",
         ("camera",), "gaussian pixel noise scale",
         wide=0.02, target=("obs_dr", "pixel_noise"),
         modalities=_CAMERA, group="observation"),
    Knob("env_map_tint", FloatRange(0.35, 0.75), "visual", "vision.env_map.tint",
         ("camera",), "per-env HDRI sky tint (Nyx; baked at build -> per-env-fixed)",
         wide=(0.35, 0.75), target=("obs_dr.env_map", "tint"),
         modalities=_CAMERA, renderers=_NYX_ONLY, group="observation"),
    Knob("env_map_multiplier", FloatRange(0.5, 2.0), "visual", "vision.env_map.multiplier",
         ("camera",), "per-env sky exposure multiplier (Nyx; per-run)",
         wide=(0.5, 2.0), target=("obs_dr.env_map", "multiplier"),
         modalities=_CAMERA, renderers=_NYX_ONLY, group="observation"),
    # Background DR route A (2026-11-16): a textured sky env-map per env, drawn
    # from a directory of background photos (BG-20k, MIT). Scene-level, baked at
    # build like tint/multiplier; Nyx-only (Madrona has no per-env env map), and
    # wired by the scene build, not by an ExperimentSpec field -> never an arm.
    Knob("env_map_texture", FloatRange(0.0, 1.0), "visual", "vision.env_map.texture",
         ("camera",), "per-env probability of a textured sky env-map drawn from "
         "vision.env_map.background_dir (a random BG-20k photo as a LongLat map; "
         "Nyx, baked at build -> per-env-fixed). 0 = off (uniform-radiance sky)",
         modalities=_CAMERA, renderers=_NYX_ONLY, group="observation",
         arm=False),
    # ---- actuation (env-side action DR in the sim step) ----
    # The noise and the steering asymmetry act on the actuated command only
    # (env.applied_actions); env.actions keeps the policy's chosen command,
    # which the features and the penalties read (QUESTIONS 8d, 2026-10-20).
    Knob("steer_noise", FloatRange(0.0, 0.05), "actuation", "action_dr.steer_noise",
         ("actions",), "gaussian steering-command noise scale",
         wide=0.05, target=("action_dr", "steer_noise"), group="dynamics"),
    Knob("speed_noise", FloatRange(0.0, 0.05), "actuation", "action_dr.speed_noise",
         ("actions",), "gaussian speed-command noise scale",
         wide=0.05, target=("action_dr", "speed_noise"), group="dynamics"),
    Knob("delay_steps", IntRange(0, 3), "actuation", "action_dr.delay_steps",
         ("actions",), "command latency in steps (legacy: features read the "
         "delayed command; prefer latency_ms)",
         wide=3, target=("action_dr", "delay_steps"), group="dynamics"),
    # ---- actuation: timing in ms (per-env queue inside the substep loop) ----
    # Provenance: still placeholders. On the car (2026-10-16) the node callback
    # took 65 ms median (inference 7-11 ms) and frames reached the node every
    # 92-124 ms (median) while driving; the camera-to-publish delay is logged
    # but not analysed. docs/reference/calibration.md#timing
    Knob("latency_ms", FloatRange(30.0, 90.0), "actuation", "action_dr.latency_ms",
         ("actions",), "per-episode command latency range in ms, resolved to "
         "whole physics substeps (10 ms); placeholder until the Evo is measured",
         wide=(30.0, 90.0), target=("action_dr", "latency_ms"), group="dynamics"),
    Knob("latency_jitter_ms", SymRange(10.0), "actuation",
         "action_dr.latency_jitter_ms", ("actions",),
         "+/- ms uniform per-decision jitter on the episode's latency",
         wide=10.0, target=("action_dr", "latency_jitter_ms"), group="dynamics"),
    Knob("decision_drop", FloatRange(0.0, 0.1), "actuation",
         "action_dr.decision_drop", ("actions",),
         "per-decision probability the command is dropped (the previous one "
         "holds one more period)",
         wide=0.05, target=("action_dr", "decision_drop"), group="dynamics"),
    # ---- actuation: steering asymmetry (sim2real car-pull calibration) ----
    # Provenance: the user reported the car pulls ~1.5x to one side
    # (2026-10-17; method not recorded, side not stated). The trim is NOT
    # measured (car-straight runs pending); 0.12 is the scratch wrapper's
    # value. docs/reference/calibration.md#steering-asymmetry
    # per episode: r = g_L/g_R log-uniform; g_L=sqrt(r), g_R=1/sqrt(r); applied
    # to the commanded steering AFTER steer_noise/speed_noise/latency:
    #   s' = clip(s * (g_L if s > 0 else g_R) + b, -1, 1)
    Knob("steer_asym_ratio", FloatRange(1.0 / 1.7, 1.7, log=True), "actuation",
         "action_dr.steer_asym_ratio_range", ("heading_err",),
         "per-episode left/right steering-gain ratio r=g_L/g_R, log-uniform "
         "(a measured ~1.5x car pull needs lo<=1/1.5 and hi>=1.5); None = off "
         "(today's symmetric steering, unchanged)",
         wide=(1.0 / 1.7, 1.7), target=("action_dr", "steer_asym_ratio_range"),
         group="dynamics"),
    Knob("steer_asym_trim", SymRange(0.12), "actuation",
         "action_dr.steer_asym_trim", ("heading_err",),
         "per-episode steering trim b ~ U(-trim, trim), added after the gain; "
         "0 = off", wide=0.12, target=("action_dr", "steer_asym_trim"),
         group="dynamics"),
    # the spec also accepts steer_asym_trim as the prerequisite; the ratio is
    # the primary one, and either keeps this knob out of the one-knob set.
    Knob("steer_asym_symmetric_frac", FloatRange(0.0, 1.0), "actuation",
         "action_dr.steer_asym_symmetric_frac", ("heading_err",),
         "probability an episode draws symmetric gains (r=1, b=0) instead of "
         "the asymmetric draw; 0 = every episode (with the knob on) is "
         "asymmetric", wide=0.2, target=("action_dr", "steer_asym_symmetric_frac"),
         requires=("steer_asym_ratio",), group="dynamics"),
    # ---- actuation: stock throttle curve + static-friction deadband ----
    # Provenance: the law matched the car node's logged throttle exactly (run
    # R05, 2026-10-16); on the track mat 0.35 sent stalls the car, 0.45 drives
    # it (measured before that session). The m/s per throttle is not measured.
    # docs/reference/calibration.md#throttle-curve
    # replaces the direct linear speed map with the car's nav-node law:
    #   x = (speed_action + 1) / 2; throttle = scale * (-1.2x^2 + 2.2x)
    #   speed = 0 if throttle < deadband else min_speed + throttle*(max_speed-min_speed)
    Knob("throttle_scale", FloatRange(0.3, 1.0), "actuation",
         "action_dr.throttle_scale", ("v_forward",),
         "stock navigation-node throttle law throttle = scale * f(x), "
         "f(x) = -1.2x^2 + 2.2x, x = (speed_action+1)/2, replacing the "
         "direct linear action->speed map; None = off (today's behaviour)",
         wide=0.45, target=("action_dr", "throttle_scale"), group="dynamics"),
    Knob("throttle_deadband", FloatRange(0.0, 0.5), "actuation",
         "action_dr.throttle_deadband", ("v_forward",),
         "static-friction threshold on the throttle fraction below which the "
         "car does not move (speed forced to 0); needs throttle_scale set; "
         "0 = off", wide=0.35, target=("action_dr", "throttle_deadband"),
         requires=("throttle_scale",), group="dynamics"),
    Knob("steer_curve_left_gain", FloatRange(0.8, 1.2), "actuation",
         "action_dr.steer_curve_left_gain", ("heading_err",),
         "per-episode left-side gain range around steer_curve (command > 0); "
         "needs steer_curve set; None = off",
         wide=(0.8, 1.2), target=("action_dr", "steer_curve_left_gain"),
         requires=("steer_curve",), group="dynamics"),
    Knob("steer_curve_right_gain", FloatRange(0.8, 1.2), "actuation",
         "action_dr.steer_curve_right_gain", ("heading_err",),
         "per-episode right-side gain range around steer_curve (command <= 0); "
         "needs steer_curve set; None = off",
         wide=(0.8, 1.2), target=("action_dr", "steer_curve_right_gain"),
         requires=("steer_curve",), group="dynamics"),
    Knob("steer_curve_offset_deg", FloatRange(-3.0, 6.0), "actuation",
         "action_dr.steer_curve_offset_deg", ("heading_err",),
         "per-episode zero-command angle offset range in deg around "
         "steer_curve; needs steer_curve set; None = off",
         wide=(-3.0, 6.0), target=("action_dr", "steer_curve_offset_deg"),
         requires=("steer_curve",), group="dynamics"),
    Knob("throttle_mps_per_unit", FloatRange(1.7, 2.7), "actuation",
         "action_dr.throttle_mps_per_unit", ("v_forward",),
         "per-episode speed-per-throttle range in (m/s)/throttle replacing "
         "the linear [min_speed, max_speed] map; needs throttle_scale set; "
         "None = off",
         wide=(1.7, 2.7), target=("action_dr", "throttle_mps_per_unit"),
         requires=("throttle_scale",), group="dynamics"),
    Knob("throttle_deadband_range", FloatRange(0.28, 0.40), "actuation",
         "action_dr.throttle_deadband_range", ("v_forward",),
         "per-episode breakaway throttle deadband range in [0, 1); needs "
         "throttle_scale set; None = off",
         wide=(0.28, 0.40), target=("action_dr", "throttle_deadband_range"),
         requires=("throttle_scale",), group="dynamics"),
    Knob("throttle_accel_limit", FloatRange(0.3, 0.5), "actuation",
         "action_dr.throttle_accel_limit", ("v_forward",),
         "per-episode limit in m/s^2 on how fast the wheel-speed target rises "
         "(slow start); needs throttle_scale set; None = off",
         wide=(0.3, 0.5), target=("action_dr", "throttle_accel_limit"),
         requires=("throttle_scale",), group="dynamics"),
    Knob("throttle_decel_limit", FloatRange(0.8, 1.4), "actuation",
         "action_dr.throttle_decel_limit", ("v_forward",),
         "per-episode limit in m/s^2 on how fast the wheel-speed target falls "
         "(rolling stop); needs throttle_scale set; None = off",
         wide=(0.8, 1.4), target=("action_dr", "throttle_decel_limit"),
         requires=("throttle_scale",), group="dynamics"),
    Knob("throttle_start_delay_s", FloatRange(0.5, 0.7), "actuation",
         "action_dr.throttle_start_delay_s", ("v_forward",),
         "per-episode seconds a car at rest ignores a new throttle; needs "
         "throttle_scale set; None = off",
         wide=(0.5, 0.7), target=("action_dr", "throttle_start_delay_s"),
         requires=("throttle_scale",), group="dynamics"),
    # ---- image (env-side image DR on the camera obs) ----
    Knob("brightness", FloatRange(0.7, 1.3), "image", "obs_dr.image_aug.brightness",
         ("camera",), wide=(0.7, 1.3),
         target=("obs_dr.image_aug", "brightness"),
         modalities=_CAMERA, group="observation"),
    Knob("contrast", FloatRange(0.7, 1.3), "image", "obs_dr.image_aug.contrast",
         ("camera",), wide=(0.8, 1.2),
         target=("obs_dr.image_aug", "contrast"),
         modalities=_CAMERA, group="observation"),
    Knob("saturation", FloatRange(0.7, 1.3), "image", "obs_dr.image_aug.saturation",
         ("camera",), wide=(0.8, 1.2),
         target=("obs_dr.image_aug", "saturation"),
         modalities=_CAMERA, group="observation"),
    Knob("hue", FloatRange(0.0, 0.1), "image", "obs_dr.image_aug.hue",
         ("camera",), "IQ-plane rotation fraction", wide=0.05,
         target=("obs_dr.image_aug", "hue"), modalities=_CAMERA, group="observation"),
    Knob("blur", FloatRange(0.0, 0.5), "image", "obs_dr.image_aug.blur",
         ("camera",), "max gaussian sigma (one sigma per batch draw; a per-env "
         "coin picks which envs get the blurred frame)", wide=0.3,
         target=("obs_dr.image_aug", "blur"), modalities=_CAMERA, group="observation"),
    Knob("cutout", FloatRange(0.0, 0.5), "image", "obs_dr.image_aug.cutout",
         ("camera",), "per-env probability of one random occlusion patch",
         wide=0.05, target=("obs_dr.image_aug", "cutout"),
         modalities=_CAMERA, group="observation"),
    # Background DR route B (2026-11-16): replace the sky with a random background
    # photo (BG-20k, MIT) post-render. Renderer-agnostic (works on Madrona, the
    # training path), unlike route A. The sky region is detected from the top-edge
    # colour, so it adapts to world_color DR; needs obs_dr.image_aug.background_dir.
    Knob("background", FloatRange(0.0, 1.0), "image", "obs_dr.image_aug.background",
         ("camera",), "per-env probability of replacing the sky with a random "
         "background photo from obs_dr.image_aug.background_dir (post-render "
         "composite, renderer-agnostic; BG-20k). 0 = off", wide=0.5,
         target=("obs_dr.image_aug", "background"),
         modalities=_CAMERA, group="observation"),
    # The bank path the background knob composites from. A per-run setting,
    # not a per-env draw: Choice is HPO-only by design (a path cannot be a
    # batched DR tensor). Declared so the spec validator accepts the key the
    # runtime already reads (image_aug.apply_image_aug); never a one-knob arm.
    Knob("background_dir", Choice(("",)), "image", "obs_dr.image_aug.background_dir",
         ("camera",), "directory of background photos for the background knob "
         "(BG-20k bank); empty = off",
         modalities=_CAMERA, group="observation", arm=False),
    Knob("noise", FloatRange(0.0, 0.05), "image", "obs_dr.image_aug.noise",
         ("camera",), "additive gaussian pixel sigma (intensity-independent; "
         "see shot_noise for the intensity-dependent one)", wide=0.02,
         target=("obs_dr.image_aug", "noise"), modalities=_CAMERA, group="observation"),
    # ---- image: photometric / geometric sensor block (Part P.2) ----
    Knob("gamma", FloatRange(0.7, 1.5), "image", "obs_dr.image_aug.gamma",
         ("camera",), "exposure/tone curve (render has no auto-exposure)",
         wide=(0.85, 1.15), target=("obs_dr.image_aug", "gamma"),
         modalities=_CAMERA, group="observation"),
    Knob("white_balance", SymRange(0.1), "image", "obs_dr.image_aug.white_balance",
         ("camera",), "per-channel gain magnitude; colour cast + R<->G insurance",
         wide=0.10, target=("obs_dr.image_aug", "white_balance"),
         modalities=_CAMERA, group="observation"),
    Knob("vignette", FloatRange(0.0, 0.4), "image", "obs_dr.image_aug.vignette",
         ("camera",), "max radial corner darkening", wide=0.15,
         target=("obs_dr.image_aug", "vignette"),
         modalities=_CAMERA, group="observation"),
    # Provenance: the car's lens is strongly barrel (fisheye fit k1 -0.157,
    # k2 -0.058, 2026-10-16), k ~ 0.29 in _barrel_distort's model (k > 0 =
    # barrel). This knob is zero-mean, so it cannot express that bias.
    # docs/reference/calibration.md#lens-distortion
    Knob("distortion", SymRange(0.15), "image", "obs_dr.image_aug.distortion",
         ("camera",), "wide-angle barrel/pincushion coefficient", wide=0.15,
         target=("obs_dr.image_aug", "distortion"),
         modalities=_CAMERA, group="observation"),
    Knob("crop", FloatRange(0.0, 0.2), "image", "obs_dr.image_aug.crop",
         ("camera",), "max crop fraction, resized back (FOV / principal-point jitter)",
         wide=0.2, target=("obs_dr.image_aug", "crop"),
         modalities=_CAMERA, group="observation"),
    Knob("shot_noise", FloatRange(0.0, 0.05), "image", "obs_dr.image_aug.shot_noise",
         ("camera",), "brightness-dependent (sqrt-intensity) sensor noise",
         wide=0.02, target=("obs_dr.image_aug", "shot_noise"),
         modalities=_CAMERA, group="observation"),
    # ---- image: temporal (stateful, applied env-side once per step) ----
    Knob("latency_steps", IntRange(0, 2), "image", "obs_dr.image_aug.latency_steps",
         ("camera",), "camera pipeline delay in control steps (likely the "
         "largest untreated sim2real gap for a 4 m/s car)", wide=1,
         target=("obs_dr.image_aug", "latency_steps"),
         modalities=_CAMERA, group="observation"),
    Knob("frame_drop", FloatRange(0.0, 0.1), "image", "obs_dr.image_aug.frame_drop",
         ("camera",), "per-step probability of repeating the previous frame",
         wide=0.05, target=("obs_dr.image_aug", "frame_drop"),
         modalities=_CAMERA, group="observation"),
    # ---- image: camera stall events (multi-second stream freeze) ----
    # Provenance: >= 1 s pauses in 8 of 10 car runs on 2026-10-16 (stock node,
    # ~0.06/s by a rough count), 1 of 26 fast-node runs on 10-17. The drive
    # watchdog cut every stall at 1.0 s, so the length beyond 1 s is unknown.
    # docs/reference/calibration.md#camera-stalls
    Knob("camera_stall_p", FloatRange(0.0, 0.3), "image",
         "obs_dr.image_aug.camera_stall_p", ("camera",),
         "probability per second that the camera stream stalls (as measured "
         "on the car under CPU load); 0 = off. Models the inference-NODE path: "
         "the observation freezes (repeats the last frame stack) but decisions "
         "keep being made on the stale frames — unlike the car's e2e_drive "
         "fallback, which holds then zeroes the command after 0.5 s (not "
         "modelled here)", wide=0.3, target=("obs_dr.image_aug", "camera_stall_p"),
         modalities=_CAMERA, group="observation"),
    Knob("camera_stall_dur", FloatRange(1.0, 1.5), "image",
         "obs_dr.image_aug.camera_stall_dur", ("camera",),
         "(lo, hi) stall duration range in seconds, drawn per stall event; "
         "needs camera_stall_p > 0", wide=(1.0, 1.5),
         target=("obs_dr.image_aug", "camera_stall_dur"),
         modalities=_CAMERA, group="observation"),
]

# convenience index by name
BY_NAME: dict[str, Knob] = {k.name: k for k in CATALOG}

#: spec paths a one-knob arm may write a ``{field: value}`` dict into (they are
#: the stringly-keyed DR containers the spec resolves through ``active_knobs``)
_DICT_CONTAINERS = frozenset({
    "obs_dr.physics",
    "obs_dr.image_aug",
    "obs_dr.camera_jitter",
    "obs_dr.appearance",
    "obs_dr.env_map",
})
#: spec paths a one-knob arm may assign a bare value to (a dataclass field)
_VALUE_CONTAINERS = frozenset({"env", "spawn", "obs_dr", "action_dr"})


@dataclass(frozen=True)
class KnobCondition:
    """One ablation arm: the ``none`` baseline or exactly one catalogue knob.

    Attributes:
        name: Condition label, also the spec variant and study name.
        knob: Catalogue knob this arm widens, or None for the baseline.
        path: Dotted spec path the widened value lands in, or None.
        patch: Value written at ``path`` (a dict for a DR container).
        value: The knob's own widened value, compared against active knobs.
    """

    name: str
    knob: str | None = None
    path: str | None = None
    patch: Any = None
    value: Any = None


def arm_for(knob: Knob) -> KnobCondition:
    """Turn one catalogue knob into its standalone one-knob ablation arm.

    Args:
        knob: The catalogue knob to widen in isolation.

    Returns:
        The condition carrying the knob's explicit target path and wide value.

    Raises:
        ValueError: If the knob declares no wide value or no routable target.
    """
    if knob.wide is None:
        raise ValueError(
            f"catalogue knob {knob.name!r} declares no wide value, so it "
            "cannot be a one-knob arm")
    target = knob.target
    if not (isinstance(target, tuple) and len(target) == 2
            and all(isinstance(part, str) and part for part in target)):
        raise ValueError(
            f"catalogue knob {knob.name!r} has no routable target "
            f"(got {target!r}); declare a (container, field) pair")
    container, leaf = target
    if container in _DICT_CONTAINERS:
        return KnobCondition(name=knob.name, knob=knob.name,
                             path=container, patch={leaf: knob.wide},
                             value=knob.wide)
    if container in _VALUE_CONTAINERS:
        return KnobCondition(name=knob.name, knob=knob.name,
                             path=f"{container}.{leaf}", patch=knob.wide,
                             value=knob.wide)
    raise ValueError(
        f"catalogue knob {knob.name!r} targets {container!r}, which no "
        f"one-knob arm can reach; known containers: "
        f"{sorted(_DICT_CONTAINERS | _VALUE_CONTAINERS)}")


def by_layer(layer: Layer) -> list[Knob]:
    """Return every catalog knob applied at ``layer``."""
    return [k for k in CATALOG if k.layer == layer]


def by_group(group: Group) -> list[Knob]:
    """Return every catalog knob in the thesis ``group``."""
    return [k for k in CATALOG if k.group == group]
