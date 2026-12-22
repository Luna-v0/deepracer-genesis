"""Typed sections for the runtime env config: one ``TypedDict`` per subsystem
so each gets only its slice, not one blob that does everything.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict

if TYPE_CHECKING:
    from ..envs.rewards import RewardFn


class SimConfig(TypedDict):
    """Simulator + episode timing, consumed by the env/scene build."""

    dt: float
    decimation: int
    episode_length_s: float | None   # None = derive a per-track guard from laps_target
    seed: int       # seeds the env-owned generators (actuation timing DR)
    track: str | list[str] | tuple[str, ...]   # name(s); list/tuple = multi-track
    backend: Literal["gpu", "cpu"]   # Genesis compute backend (Part M)
    view: Literal["none", "gui", "spectator", "topdown"]   # ViewRenderer (Part M)
    realtime_factor: float   # gui pacing: Nx real time; <=0 = uncapped
    track_grid_spacing: float   # metres between tiles in camera multi-track mode (Part O)


class ActionConfig(TypedDict):
    """Action-space mapping from normalized actions to physical commands."""

    max_steering_deg: float
    min_speed: float
    max_speed: float
    action_table: list | None   # discrete (steer, speed) pairs, or None


class CarConfig(TypedDict):
    """Car actuation gains + steering geometry, consumed by ``Car.configure``."""

    steer_kp: float
    steer_kv: float
    wheel_kv: float
    wheel_max_torque: float
    steering_model: Literal["ackermann", "parallel"]
    wheel_speeds: Literal["rolling", "equal"]


class SpawnConfig(TypedDict):
    """Per-episode spawn placement + direction, consumed by ``reset_idx``."""

    random_start: bool
    random_direction: bool | float
    spawn_lateral_noise: float
    spawn_yaw_noise: float
    spawn_height: float


class TerminationConfig(TypedDict):
    """Off-track / crash termination thresholds, consumed by ``mdp``/``rules``."""

    off_track_margin: float
    wheel_margin: float
    crash_penalty: float
    overspeed_limit: float
    max_laps: int | None   # truncate the episode after N laps (None = endless)
    laps_target: int | None   # SUCCESS terminal after N clean laps (None = off)
    v_floor: float   # conservative pace floor (m/s) for the derived time guard


class ObsConfig(TypedDict):
    """State-vector / feature-set observation settings."""

    lookahead_k: int
    lookahead_spacing_m: float   # meters between arclength lookahead samples (P1)
    lookahead_scale: float
    obs_noise: float | tuple[float, float]
    feature_set: type | None   # a FeatureSet subclass, or None -> ClassicFeatures
    feature_params: dict
    obs_routing: dict | None   # Part K.3 actor/critic routing (None = single "state")


class VisionConfig(TypedDict):
    """Camera + renderer settings, consumed by the ``Renderer`` strategy."""

    vision: bool
    camera_res: tuple
    camera_fov: float
    camera_pitch_deg: float
    camera_fov_range: tuple | None   # per-env vertical FOV DR (lo, hi) deg, or None
    car_lens: dict | None            # nominal car lens {"f": px, "k1": <=0}, or None
    car_lens_f_range: tuple | None   # per-episode focal-length range (lo, hi) px
    car_lens_k1_range: tuple | None  # per-episode barrel k1 range (lo, hi) <= 0
    policy_res: tuple | None
    frame_stack: int
    frame_stride: int      # control steps between stacked frames (1 = consecutive)
    topdown_camera: bool
    spectator: bool
    spectator_res: tuple
    madrona_rg_swap: bool
    vision_renderer: Literal["batch", "nyx", "rasterizer"]
    nyx_mode: str
    nyx_spp: int
    nyx_light_intensity: float
    light_intensity: float
    pixel_noise: float
    background_color: tuple
    field_color: tuple
    look: str | None       # opt-in Madrona look (envs/look.py), None = plain render
    appearance: dict
    env_map: dict          # Part P.1 Nyx per-env sky DR ({"tint": (lo,hi), "multiplier": (lo,hi)})


class RewardConfig(TypedDict):
    """Reward callable + term scales and the (optional) cost stream."""

    reward: RewardFn | None   # None -> the built-in `deepracer` default
    reward_scales: dict
    reward_scale_overrides: dict
    reward_params: dict            # constants exposed as env.reward_params
    action_rate_dt_ref: float | None   # scale action_rate by (ref/control_dt)^2
    emit_cost: bool
    cost_fn: str | None


class RandConfig(TypedDict):
    """Domain-randomization ranges + the master ``randomize`` switch."""

    randomize: bool
    friction_range: tuple
    mass_shift_kg: float
    com_shift_m: float
    steer_kp_scale: tuple
    wheel_kv_scale: tuple
    armature_range: tuple
    camera_pitch_jitter_deg: float
    camera_pos_jitter_m: float
    camera_mount_height_m: tuple   # (lo, hi) additive z offset, once per run; (0, 0) = off
    track_width_scale: tuple   # per-episode scale on the rulebook track half-width; (1, 1) = off


class EnvConfig(TypedDict):
    """The full env config: one typed section per subsystem."""

    sim: SimConfig
    action: ActionConfig
    car: CarConfig
    spawn: SpawnConfig
    termination: TerminationConfig
    obs: ObsConfig
    vision: VisionConfig
    reward: RewardConfig
    rand: RandConfig
