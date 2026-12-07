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

This is documentation-as-data: importing it has no effect on a run. The
suggested ``Space`` defaults are starting points, not the live config values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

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


CATALOG: list[Knob] = [
    # ---- physics (applied ONCE per run, before stepping) ----
    Knob("friction", FloatRange(0.6, 1.4), "physics", "rand.friction_range",
         ("v_forward", "lateral"), "per-link friction ratio", group="dynamics"),
    Knob("mass_shift", SymRange(0.05), "physics", "rand.mass_shift_kg",
         ("v_forward",), "+/- kg per link", group="dynamics"),
    Knob("com_shift", SymRange(0.01), "physics", "rand.com_shift_m",
         ("lateral", "yaw_rate"), "+/- m per link, 3 axes", group="dynamics"),
    Knob("steer_kp_scale", FloatRange(0.8, 1.2), "physics", "rand.steer_kp_scale",
         ("heading_err",), "scales steering kp and kv", group="dynamics"),
    Knob("wheel_kv_scale", FloatRange(0.8, 1.2), "physics", "rand.wheel_kv_scale",
         ("v_forward",), group="dynamics"),
    Knob("armature", FloatRange(0.0, 0.01), "physics", "rand.armature_range",
         ("v_forward", "yaw_rate"), group="dynamics"),
    # ---- geometry (applied in the rulebook / spawn per episode) ----
    Knob("track_width_scale", FloatRange(0.9, 1.15), "geometry", "rand.track_width_scale",
         ("off_track", "lateral", "half_width"),
         "per-episode scale on rulebook half-width; feature mode only (the "
         "mesh is fixed at build, so a camera env would see a road that "
         "contradicts the rules). Visible width under camera = width-variant "
         "tracks: tools.track_builder.width_variants()",
         modalities=_FEATURE, group="task"),
    Knob("direction", FloatRange(0.0, 0.5), "geometry", "spawn.random_direction",
         ("heading_err", "lateral", "d_progress", "camera"),
         "per-episode probability of reversing driving direction (CW vs CCW); "
         "0.0 / False = nominal (+1 only), 0.5 / True = 50/50 coin flip; "
         "stripped to nominal (+1) during holdout/nominal evaluation",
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
         modalities=_FEATURE, group="observation"),
    # ---- visual (applied in the renderer) ----
    Knob("world_color", FloatRange(0.0, 0.6), "visual", "vision.appearance.world_color",
         ("camera",), "per-episode YIQ remap strength",
         modalities=_CAMERA, group="observation"),
    Knob("camera_pitch_jitter", SymRange(2.0), "visual", "rand.camera_pitch_jitter_deg",
         ("camera",), "+/- deg mount pitch (per env, once per run)",
         modalities=_CAMERA, renderers=_MOUNT_RENDERERS, group="observation"),
    Knob("camera_pos_jitter", SymRange(0.01), "visual", "rand.camera_pos_jitter_m",
         ("camera",), "+/- m mount position (per env, once per run)",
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
         modalities=_CAMERA, group="observation"),
    Knob("pixel_noise", FloatRange(0.0, 0.05), "visual", "vision.pixel_noise",
         ("camera",), "gaussian pixel noise scale",
         modalities=_CAMERA, group="observation"),
    Knob("env_map_tint", FloatRange(0.35, 0.75), "visual", "vision.env_map.tint",
         ("camera",), "per-env HDRI sky tint (Nyx; baked at build -> per-env-fixed)",
         modalities=_CAMERA, renderers=_NYX_ONLY, group="observation"),
    Knob("env_map_multiplier", FloatRange(0.5, 2.0), "visual", "vision.env_map.multiplier",
         ("camera",), "per-env sky exposure multiplier (Nyx; per-run)",
         modalities=_CAMERA, renderers=_NYX_ONLY, group="observation"),
    # Background DR route A (2026-11-16): a textured sky env-map per env, drawn
    # from a directory of background photos (BG-20k, MIT). Scene-level, baked at
    # build like tint/multiplier; Nyx-only (Madrona has no per-env env map).
    Knob("env_map_texture", FloatRange(0.0, 1.0), "visual", "vision.env_map.texture",
         ("camera",), "per-env probability of a textured sky env-map drawn from "
         "vision.env_map.background_dir (a random BG-20k photo as a LongLat map; "
         "Nyx, baked at build -> per-env-fixed). 0 = off (uniform-radiance sky)",
         modalities=_CAMERA, renderers=_NYX_ONLY, group="observation"),
    # ---- actuation (env-side action DR in the sim step) ----
    # The noise and the steering asymmetry act on the actuated command only
    # (env.applied_actions); env.actions keeps the policy's chosen command,
    # which the features and the penalties read (QUESTIONS 8d, 2026-10-20).
    Knob("steer_noise", FloatRange(0.0, 0.05), "actuation", "action_dr.steer_noise",
         ("actions",), "gaussian steering-command noise scale", group="dynamics"),
    Knob("speed_noise", FloatRange(0.0, 0.05), "actuation", "action_dr.speed_noise",
         ("actions",), "gaussian speed-command noise scale", group="dynamics"),
    Knob("delay_steps", IntRange(0, 3), "actuation", "action_dr.delay_steps",
         ("actions",), "command latency in steps (legacy: features read the "
         "delayed command; prefer latency_ms)", group="dynamics"),
    # ---- actuation: timing in ms (per-env queue inside the substep loop) ----
    # Provenance: still placeholders. On the car (2026-10-16) the node callback
    # took 65 ms median (inference 7-11 ms) and frames reached the node every
    # 92-124 ms (median) while driving; the camera-to-publish delay is logged
    # but not analysed. docs/reference/calibration.md#timing
    Knob("latency_ms", FloatRange(30.0, 90.0), "actuation", "action_dr.latency_ms",
         ("actions",), "per-episode command latency range in ms, resolved to "
         "whole physics substeps (10 ms); placeholder until the Evo is measured",
         group="dynamics"),
    Knob("latency_jitter_ms", SymRange(10.0), "actuation",
         "action_dr.latency_jitter_ms", ("actions",),
         "+/- ms uniform per-decision jitter on the episode's latency",
         group="dynamics"),
    Knob("decision_drop", FloatRange(0.0, 0.1), "actuation",
         "action_dr.decision_drop", ("actions",),
         "per-decision probability the command is dropped (the previous one "
         "holds one more period)", group="dynamics"),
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
         "(today's symmetric steering, unchanged)", group="dynamics"),
    Knob("steer_asym_trim", SymRange(0.12), "actuation",
         "action_dr.steer_asym_trim", ("heading_err",),
         "per-episode steering trim b ~ U(-trim, trim), added after the gain; "
         "0 = off", group="dynamics"),
    Knob("steer_asym_symmetric_frac", FloatRange(0.0, 1.0), "actuation",
         "action_dr.steer_asym_symmetric_frac", ("heading_err",),
         "probability an episode draws symmetric gains (r=1, b=0) instead of "
         "the asymmetric draw; 0 = every episode (with the knob on) is "
         "asymmetric", group="dynamics"),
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
         group="dynamics"),
    Knob("throttle_deadband", FloatRange(0.0, 0.5), "actuation",
         "action_dr.throttle_deadband", ("v_forward",),
         "static-friction threshold on the throttle fraction below which the "
         "car does not move (speed forced to 0); needs throttle_scale set; "
         "0 = off", group="dynamics"),
    # ---- image (env-side image DR on the camera obs) ----
    Knob("brightness", FloatRange(0.7, 1.3), "image", "obs_dr.image_aug.brightness",
         ("camera",), modalities=_CAMERA, group="observation"),
    Knob("contrast", FloatRange(0.7, 1.3), "image", "obs_dr.image_aug.contrast",
         ("camera",), modalities=_CAMERA, group="observation"),
    Knob("saturation", FloatRange(0.7, 1.3), "image", "obs_dr.image_aug.saturation",
         ("camera",), modalities=_CAMERA, group="observation"),
    Knob("hue", FloatRange(0.0, 0.1), "image", "obs_dr.image_aug.hue",
         ("camera",), "IQ-plane rotation fraction", modalities=_CAMERA, group="observation"),
    Knob("blur", FloatRange(0.0, 0.5), "image", "obs_dr.image_aug.blur",
         ("camera",), "max gaussian sigma (one sigma per batch draw; a per-env "
         "coin picks which envs get the blurred frame)", modalities=_CAMERA, group="observation"),
    Knob("cutout", FloatRange(0.0, 0.5), "image", "obs_dr.image_aug.cutout",
         ("camera",), "per-env probability of one random occlusion patch",
         modalities=_CAMERA, group="observation"),
    # Background DR route B (2026-11-16): replace the sky with a random background
    # photo (BG-20k, MIT) post-render. Renderer-agnostic (works on Madrona, the
    # training path), unlike route A. The sky region is detected from the top-edge
    # colour, so it adapts to world_color DR; needs obs_dr.image_aug.background_dir.
    Knob("background", FloatRange(0.0, 1.0), "image", "obs_dr.image_aug.background",
         ("camera",), "per-env probability of replacing the sky with a random "
         "background photo from obs_dr.image_aug.background_dir (post-render "
         "composite, renderer-agnostic; BG-20k). 0 = off",
         modalities=_CAMERA, group="observation"),
    # The bank path the background knob composites from. A per-run setting,
    # not a per-env draw: Choice is HPO-only by design (a path cannot be a
    # batched DR tensor). Declared so the spec validator accepts the key the
    # runtime already reads (image_aug.apply_image_aug).
    Knob("background_dir", Choice(("",)), "image", "obs_dr.image_aug.background_dir",
         ("camera",), "directory of background photos for the background knob "
         "(BG-20k bank); empty = off",
         modalities=_CAMERA, group="observation"),
    Knob("noise", FloatRange(0.0, 0.05), "image", "obs_dr.image_aug.noise",
         ("camera",), "additive gaussian pixel sigma (intensity-independent; "
         "see shot_noise for the intensity-dependent one)",
         modalities=_CAMERA, group="observation"),
    # ---- image: photometric / geometric sensor block (Part P.2) ----
    Knob("gamma", FloatRange(0.7, 1.5), "image", "obs_dr.image_aug.gamma",
         ("camera",), "exposure/tone curve (render has no auto-exposure)",
         modalities=_CAMERA, group="observation"),
    Knob("white_balance", SymRange(0.1), "image", "obs_dr.image_aug.white_balance",
         ("camera",), "per-channel gain magnitude; colour cast + R<->G insurance",
         modalities=_CAMERA, group="observation"),
    Knob("vignette", FloatRange(0.0, 0.4), "image", "obs_dr.image_aug.vignette",
         ("camera",), "max radial corner darkening", modalities=_CAMERA, group="observation"),
    # Provenance: the car's lens is strongly barrel (fisheye fit k1 -0.157,
    # k2 -0.058, 2026-10-16), k ~ 0.29 in _barrel_distort's model (k > 0 =
    # barrel). This knob is zero-mean, so it cannot express that bias.
    # docs/reference/calibration.md#lens-distortion
    Knob("distortion", SymRange(0.15), "image", "obs_dr.image_aug.distortion",
         ("camera",), "wide-angle barrel/pincushion coefficient",
         modalities=_CAMERA, group="observation"),
    Knob("crop", FloatRange(0.0, 0.2), "image", "obs_dr.image_aug.crop",
         ("camera",), "max crop fraction, resized back (FOV / principal-point jitter)",
         modalities=_CAMERA, group="observation"),
    Knob("shot_noise", FloatRange(0.0, 0.05), "image", "obs_dr.image_aug.shot_noise",
         ("camera",), "brightness-dependent (sqrt-intensity) sensor noise",
         modalities=_CAMERA, group="observation"),
    # ---- image: temporal (stateful, applied env-side once per step) ----
    Knob("latency_steps", IntRange(0, 2), "image", "obs_dr.image_aug.latency_steps",
         ("camera",), "camera pipeline delay in control steps (likely the "
         "largest untreated sim2real gap for a 4 m/s car)",
         modalities=_CAMERA, group="observation"),
    Knob("frame_drop", FloatRange(0.0, 0.1), "image", "obs_dr.image_aug.frame_drop",
         ("camera",), "per-step probability of repeating the previous frame",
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
         "modelled here)", modalities=_CAMERA, group="observation"),
    Knob("camera_stall_dur", FloatRange(1.0, 1.5), "image",
         "obs_dr.image_aug.camera_stall_dur", ("camera",),
         "(lo, hi) stall duration range in seconds, drawn per stall event; "
         "needs camera_stall_p > 0", modalities=_CAMERA, group="observation"),
]

# convenience index by name
BY_NAME: dict[str, Knob] = {k.name: k for k in CATALOG}


def by_layer(layer: Layer) -> list[Knob]:
    """Return every catalog knob applied at ``layer``."""
    return [k for k in CATALOG if k.layer == layer]


def by_group(group: Group) -> list[Knob]:
    """Return every catalog knob in the thesis ``group``."""
    return [k for k in CATALOG if k.group == group]
