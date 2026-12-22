"""Builder: turn a validated ExperimentSpec into the live Genesis sim.

The only layer that imports the heavy sim dependency.
"""

from __future__ import annotations

from ..configs.cfgs import CAMERA_LINK_TILT_DEG, DEFAULT_CONTROL_DT_S, get_env_cfg
from ..crn import START_STOP_KNOBS
from ..envs import DeepRacerEnv
from .spec import (
    NEUTRAL_PHYSICS,
    ExperimentSpec,
    action_caps,
    control_decimation,
    control_period_s,
    frame_stride,
)


def _ensure_genesis(backend: str = "gpu"):
    """Initialize Genesis on the given backend (SSOT gs.init, Part M)."""
    from .._gs import ensure_init
    ensure_init(backend)


class Builder:
    """Turn a validated ExperimentSpec into the live Genesis sim (built once).

    Attributes:
        spec: The validated experiment spec driving the sim build.
    """

    def __init__(self, spec: ExperimentSpec) -> None:
        spec.validate()
        self.spec: ExperimentSpec = spec
        self._sim: DeepRacerEnv | None = None

    def sim_cfg(self) -> dict:
        """Translate the EnvSpec (+DR spec) into the sim's config dict.

        Returns:
            The nested env config the sim is constructed from.
        """
        env = self.spec.env
        obs_dr = self.spec.obs_dr
        randomize = bool(obs_dr.physics or obs_dr.camera_jitter)
        track = list(env.tracks) if len(env.tracks) > 1 else env.tracks[0]
        cfg = get_env_cfg(vision=(env.modality == "camera"), track=track,
                          randomize=randomize, backend=env.backend, view=env.view)
        cfg["vision"]["camera_res"] = tuple(env.resolution)
        cfg["vision"]["camera_fov"] = env.fov
        if env.camera_tilt_deg is not None:
            # the cfg pitch rotates the view UP from the 15 deg-down link
            cfg["vision"]["camera_pitch_deg"] = (CAMERA_LINK_TILT_DEG
                                                 - float(env.camera_tilt_deg))
        if env.look is not None:
            cfg["vision"]["look"] = env.look
        fov_range = obs_dr.camera_jitter.get("fov_deg")
        if fov_range:
            # per-env FOV DR: each env's view is a crop of the fov render
            cfg["vision"]["camera_fov_range"] = (float(fov_range[0]),
                                                 float(fov_range[1]))
        if obs_dr.car_lens is not None:
            scale = float(obs_dr.car_lens.get("render_scale", 1.0))
            if scale != 1.0:
                w, h = env.resolution
                cfg["vision"]["camera_res"] = (round(w * scale), round(h * scale))
                cfg["vision"]["policy_res"] = (w, h)
            cfg["vision"]["car_lens"] = {
                "f": float(obs_dr.car_lens["f"]),
                "k1": float(obs_dr.car_lens["k1"]),
            }
            if obs_dr.car_lens_f_range is not None:
                cfg["vision"]["car_lens_f_range"] = tuple(
                    map(float, obs_dr.car_lens_f_range)
                )
            if obs_dr.car_lens_k1_range is not None:
                cfg["vision"]["car_lens_k1_range"] = tuple(
                    map(float, obs_dr.car_lens_k1_range)
                )
        cfg["vision"]["frame_stack"] = env.frame_stack
        # the exporter writes these same caps into model_card/model_metadata
        cfg["action"].update(action_caps(env))
        cfg["car"]["wheel_speeds"] = env.wheel_speeds
        cfg["obs"]["lookahead_k"] = env.lookahead_k
        cfg["obs"]["feature_set"] = env.feature_set
        cfg["obs"]["feature_params"] = dict(env.feature_params)
        if env.obs_noise is not None:
            # base_env resamples per-episode std from this (scalar or (lo, hi));
            # unset keeps the cfg default (0.0), so pre-existing specs match.
            if isinstance(env.obs_noise, (list, tuple)):
                cfg["obs"]["obs_noise"] = (float(env.obs_noise[0]),
                                           float(env.obs_noise[1]))
            else:
                cfg["obs"]["obs_noise"] = float(env.obs_noise)
        cfg["obs"]["obs_routing"] = (dict(env.obs_routing)
                                     if env.obs_routing is not None else None)
        cfg["spawn"]["random_start"] = env.random_start
        cfg["spawn"]["random_direction"] = (
            env.random_direction
            if isinstance(env.random_direction, bool)
            else float(env.random_direction)
        )
        cfg["sim"]["realtime_factor"] = env.realtime_factor
        cfg["reward"]["reward"] = env.reward   # a callable (or None -> deepracer default)
        cfg["reward"]["reward_scale_overrides"] = dict(env.reward_scales)
        cfg["reward"]["reward_params"] = dict(env.reward_params)
        if env.crash_penalty is not None:
            cfg["termination"]["crash_penalty"] = env.crash_penalty
        if env.episode_length_s is not None:
            cfg["sim"]["episode_length_s"] = env.episode_length_s
        elif env.laps_target is not None:
            # No explicit cap: derive one per track from the lap target (the
            # env resolves it per env; None here is the "derive" sentinel).
            cfg["sim"]["episode_length_s"] = None
        if env.max_laps is not None:
            cfg["termination"]["max_laps"] = env.max_laps
        if env.laps_target is not None:
            cfg["termination"]["laps_target"] = env.laps_target
        if env.v_floor is not None:
            cfg["termination"]["v_floor"] = float(env.v_floor)
        # Control timing (ADR 0005): the decision period is dt * decimation,
        # so the spec's period becomes an integer decimation; the frame
        # interval becomes an integer stride over control steps. Rewards
        # keyed per second are already dt-scaled; action_rate is not, so the
        # env rescales it to the 50 Hz reference when a period is set.
        if env.control_dt_s is not None:
            cfg["sim"]["decimation"] = control_decimation(env.control_dt_s,
                                                          cfg["sim"]["dt"])
            cfg["reward"]["action_rate_dt_ref"] = DEFAULT_CONTROL_DT_S
        if env.frame_interval_s is not None:
            cfg["vision"]["frame_stride"] = frame_stride(env.frame_interval_s,
                                                         control_period_s(env))
        cfg["sim"]["seed"] = self.spec.seed      # env-owned generators (timing DR)
        # Renderer resolution has ONE source of truth (EnvSpec.effective_renderer;
        # Part M.2 rule folded in: cpu wins over nyx). "madrona" keeps the cfg
        # default vision_renderer='batch'.
        renderer = env.effective_renderer
        if renderer in ("nyx", "rasterizer"):
            cfg["vision"]["vision_renderer"] = renderer
        if randomize:
            rand = dict(NEUTRAL_PHYSICS)
            rand.update(obs_dr.physics)
            rand["camera_pitch_jitter_deg"] = obs_dr.camera_jitter.get("pitch_deg", 0.0)
            rand["camera_pos_jitter_m"] = obs_dr.camera_jitter.get("pos_m", 0.0)
            height = obs_dr.camera_jitter.get("height_m")
            rand["camera_mount_height_m"] = (
                (float(height[0]), float(height[1])) if height else (0.0, 0.0))
            rand["randomize"] = True
            cfg["rand"] = rand
        if obs_dr.appearance:
            cfg["vision"]["appearance"] = dict(obs_dr.appearance)
        if obs_dr.pixel_noise:
            cfg["vision"]["pixel_noise"] = obs_dr.pixel_noise
        if obs_dr.env_map:
            cfg["vision"]["env_map"] = dict(obs_dr.env_map)
        if self.spec.policy is not None and self.spec.policy.actions:
            cfg["action"]["action_table"] = [list(a) for a in self.spec.policy.actions]
        if env.emits_cost:
            cfg["reward"]["emit_cost"] = True
            cfg["reward"]["cost_fn"] = env.cost_fn
        # Env-side action/image DR ride the spec path as the TOP-LEVEL keys the
        # env reads via env_cfg.get(...). Formerly injected only by the rsl
        # backend's extra_cfg, which silently dropped them on every other build
        # path (eval, preview, datasets, plain Builder.sim()).
        extra_dr: dict = {}
        ad = self.spec.action_dr
        if ad.active:
            extra_dr["action_dr"] = {"steer_noise": ad.steer_noise,
                                     "speed_noise": ad.speed_noise,
                                     "delay_steps": ad.delay_steps}
            if ad.timing_active:
                # the timing keys ride along only when set, so the legacy
                # action_dr dict (and anything comparing it) is unchanged
                extra_dr["action_dr"].update({
                    "latency_ms": (tuple(ad.latency_ms)
                                   if ad.latency_ms is not None else None),
                    "latency_jitter_ms": ad.latency_jitter_ms,
                    "decision_drop": ad.decision_drop})
            if ad.steer_asym_ratio_range or ad.steer_asym_trim:
                # steering asymmetry rides along only when set, same reasoning
                extra_dr["action_dr"].update({
                    "steer_asym_ratio_range": (tuple(ad.steer_asym_ratio_range)
                                               if ad.steer_asym_ratio_range is not None
                                               else None),
                    "steer_asym_trim": ad.steer_asym_trim,
                    "steer_asym_symmetric_frac": ad.steer_asym_symmetric_frac})
            if ad.throttle_scale:
                # the stock throttle curve rides along only when its scale is set
                extra_dr["action_dr"].update({
                    "throttle_scale": ad.throttle_scale,
                    "throttle_deadband": ad.throttle_deadband})
                if ad.throttle_mps_per_unit is not None:
                    extra_dr["action_dr"]["throttle_mps_per_unit"] = tuple(
                        ad.throttle_mps_per_unit)
                if ad.throttle_deadband_range is not None:
                    extra_dr["action_dr"]["throttle_deadband_range"] = tuple(
                        ad.throttle_deadband_range)
                for key in START_STOP_KNOBS:
                    if getattr(ad, key) is not None:
                        extra_dr["action_dr"][key] = tuple(getattr(ad, key))
            if ad.steer_curve:
                extra_dr["action_dr"]["steer_curve"] = tuple(map(tuple, ad.steer_curve))
                for key in (
                    "steer_curve_left_gain",
                    "steer_curve_right_gain",
                    "steer_curve_offset_deg",
                ):
                    val = getattr(ad, key)
                    if val is not None:
                        extra_dr["action_dr"][key] = tuple(val)
        if obs_dr.image_aug:
            extra_dr["image_aug"] = dict(obs_dr.image_aug)
        # Opt-in output controller: emitted as the top-level ``control`` key the
        # env reads (same shape as action_dr), absent when no loop is set so
        # every existing spec builds byte-identically.
        if self.spec.control.active:
            extra_dr["control"] = self.spec.control.to_cfg()
        return {**cfg, **extra_dr}

    def sim(self, extra_cfg: dict | None = None) -> DeepRacerEnv:
        """Build (once) and return the Genesis sim.

        Args:
            extra_cfg: Merged into the spec-derived config on FIRST construction
                only (e.g. spectator camera, env-side DR); ignored afterwards.

        Returns:
            The cached DeepRacerEnv.
        """
        if self._sim is None:
            _ensure_genesis(self.spec.env.backend)
            cfg = self.sim_cfg()
            if extra_cfg:
                # Deep-merge one level: {"vision": {"spectator": True}} must
                # update INSIDE the section, not replace the whole section
                # (a flat update() silently dropped nested overrides).
                for k, v in extra_cfg.items():
                    if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                        cfg[k] = {**cfg[k], **v}
                    else:
                        cfg[k] = v
            self._sim = DeepRacerEnv(num_envs=self.spec.env.num_envs, env_cfg=cfg)
        return self._sim
