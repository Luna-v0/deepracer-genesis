"""Define the batched DeepRacer environment on Genesis (shared base).

``DeepRacerEnv`` is both base class and factory, dispatching by ``env_cfg["vision"]``.
"""

from __future__ import annotations

import math
import os

import genesis as gs
import torch
from tensordict import TensorDict

from ..crn import START_STOP_KNOBS
from ..randomization.physics import randomize_armature, randomize_physics
from . import mdp, rules
from .scene import build_scene
from .track import MultiTrack


#: Wheel torque cap in N*m used when ``throttle_decel_limit`` is set (ADR 0012).
BRAKE_TORQUE_NM = 8.0


def _col(t: torch.Tensor | None) -> torch.Tensor | None:
    """Make a per-env ``(N,)`` tensor broadcast against ``(N, 1)`` speeds."""
    return None if t is None else t.unsqueeze(-1)


def _scenario_slots_for(variant_idx: torch.Tensor) -> list[int]:
    """Return each env's 0-based index among envs pinned to the same track."""
    used: dict[int, int] = {}
    slots: list[int] = []
    for track_idx in variant_idx.tolist():
        slot = used.get(track_idx, 0)
        slots.append(slot)
        used[track_idx] = slot + 1
    return slots


def _rewind_env_crn_rng(env: DeepRacerEnv, seed: int | None) -> None:
    """Rewind (or detach) env-side CRN RNG streams from ``seed``."""
    if seed is None:
        env._action_noise_gen = None
        env._obs_noise_gen = None
        rewind_obs = getattr(env, "_rewind_obs_rng", None)
        if rewind_obs is not None:
            rewind_obs(None)
        return
    from ..crn import eval_stream_seed

    dev = torch.device(env.device)
    env._action_noise_gen = torch.Generator(device=dev).manual_seed(
        eval_stream_seed(seed, "action_noise")
    )
    env._obs_noise_gen = torch.Generator(device=dev).manual_seed(
        eval_stream_seed(seed, "obs_noise")
    )
    timing = getattr(env, "_timing", None)
    if timing is not None:
        timing.rewind(eval_stream_seed(seed, "actuation_timing"))
    rewind_obs = getattr(env, "_rewind_obs_rng", None)
    if rewind_obs is not None:
        rewind_obs(seed)


def _asym_gains(dr: dict) -> tuple[float, float]:
    """``(g_L, g_R)`` from a scenario entry's steering-asymmetry ratio.

    Args:
        dr: A bank entry's DR vector; ``steer_ratio`` is ``g_L / g_R``.

    Returns:
        The ``(sqrt(r), 1/sqrt(r))`` pair the live sampler produces, so a
        banked episode pulls exactly like a drawn one.
    """
    r = float(dr.get("steer_ratio") or 1.0)
    g_l = math.sqrt(r)
    return g_l, 1.0 / g_l


def _obs_noise_range(raw) -> tuple[float, float]:
    """Resolve ``cfg['obs']['obs_noise']`` (scalar or range) to ``(lo, hi)``.

    Args:
        raw: Scalar Gaussian std, ``(lo, hi)`` range, or ``None``.

    Returns:
        Validated ``(lo, hi)`` std bounds with ``0 <= lo <= hi``.

    Raises:
        ValueError: On a negative, non-finite, or inverted value/range.
    """
    if raw is None:
        return (0.0, 0.0)
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2:
            raise ValueError(f"obs_noise range must have 2 elements; got {raw!r}")
        lo, hi = float(raw[0]), float(raw[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < lo:
            raise ValueError(
                f"obs_noise range must satisfy 0 <= lo <= hi; got {raw!r}"
            )
        return (lo, hi)
    if isinstance(raw, bool):
        raise ValueError(  # noqa: TRY004
            f"obs_noise must be a float or (lo, hi) range; got {raw!r}"
        )
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"obs_noise must be finite and >= 0; got {raw!r}")
    return (val, val)


def _direction_flip_prob(raw) -> float:
    """Resolve ``cfg['spawn']['random_direction']`` to a flip probability.

    Args:
        raw: ``bool`` (``True`` -> ``0.5``, ``False`` -> ``0.0``) or a float
            in ``[0, 1]``.

    Returns:
        Per-episode probability of reversing driving direction (``dir_sign=-1``).

    Raises:
        ValueError: If ``raw`` is outside ``[0, 1]`` or non-finite.
    """
    if isinstance(raw, bool):
        return 0.5 if raw else 0.0
    p = float(raw)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(
            f"random_direction must be a bool or probability in [0, 1]; got {raw!r}"
        )
    return p


class DeepRacerEnv:
    """Batched DeepRacer sim owning the control/observation loop, and factory
    returning a vision or vector subclass per ``env_cfg["vision"]``.

    Attributes:
        device: Torch device the sim and all buffers live on.
        cfg: Environment config dict driving every subsystem.
        num_envs: Count of parallel environments.
        num_actions: Dimensionality of the continuous action space.
        vision: Whether this env emits camera observations.
        action_table: Discrete steer/speed lookup table, or None for continuous.
        dt: Control timestep (physics dt times decimation).
        max_episode_length: Step budget before a truncation timeout.
        track: Multi-track geometry and localization helper.
        renderer: Injected renderer owning cameras and appearance state.
        scene: Genesis scene handle.
        car: The car entity wrapper.
        steer_dofs: Steering degree-of-freedom handles mirrored from the car.
        wheel_dofs: Wheel degree-of-freedom handles mirrored from the car.
        wheel_radius: Wheel radius mirrored from the car.
        steering_model: Steering kinematics model mirrored from the car.
        episode_length_buf: Per-env step counter within the current episode.
        reset_buf: Per-env done flags for the current step.
        rew_buf: Per-env reward for the current step.
        time_out_buf: Per-env truncation flags.
        actions: The command the policy chose this step, clipped to
            [-1, 1]: what the ``last_action`` feature and the reward penalties
            (``action_rate``, ``steering``) read, as on the car, whose node
            only knows what it chose. Action DR (noise, steering asymmetry)
            never writes it; only the legacy ``delay_steps`` does (ADR 0005).
        applied_actions: The command the physics currently follows: ``actions``
            after the actuation DR (noise, steering asymmetry) and, with the
            timing knobs, after their latency queue (ADR 0005). The same tensor
            as ``actions`` while no action DR is set.
        last_actions: ``actions`` of the previous step.
        progress_m: Per-env arc-length progress along the track.
        laps: Per-env completed-lap count.
        dir_sign: Per-env driving direction (+1 forward, -1 reversed).
        offtrack_buf: Per-env off-track flags.
        flipped_buf: Per-env flipped-over flags.
        emit_cost: Whether a separate cost stream is produced.
        cost_fn: Name of the cost term when costs are emitted.
        cost_buf: Per-env cost for the current step (when emitting cost).
        cost_episode_sum: Accumulated per-episode cost (when emitting cost).
        extras: Auxiliary step outputs including per-episode logs.
        lookahead_k: Number of lookahead waypoints in the state vector.
        num_state_obs: Length of the state observation vector.
        state_buf: Current per-env state observation.
        reward_terms: Reward function producing the shaping terms.
        reward_scales: Weights applied to each reward term.
        reward_params: Spec-recorded constants the reward fn may read.
        episode_sums: Running per-episode sums of each reward term.
        base_pos: Cached car position each step.
        base_quat: Cached base-link orientation quaternion each step (wxyz,
            world frame; the source of ``yaw`` and, in telemetry, roll/pitch).
        ang_vel: Cached base-link angular velocity each step, ``(N, 3)``, in
            the frame the simulator reports it (its z component is what the env
            already exposes as ``yaw_rate``; for a nearly level car that is the
            world yaw rate).
        action_latency_steps: Per-env actuation latency in control steps
            (read-only; zero while no actuation-timing DR is set).
        yaw: Cached car heading each step.
        v_forward: Forward speed in the car frame.
        v_lateral: Lateral speed in the car frame.
        yaw_rate: Yaw angular velocity.
        up_z: Body up-axis z component used for flip detection.
        wp_idx: Nearest-waypoint index from localization.
        lateral: Signed lateral offset from the track centerline.
        half_width: Local track half-width.
        heading_err: Heading error relative to the track tangent.
        d_progress: Signed progress delta this step.
        step_info: Pre-reset snapshot of terminal per-step quantities, plus (once
            ``enable_step_snapshot`` is called) the step's own pose, speeds,
            body rates and applied command — the state that ended the episode
            for a done row, not the respawn ``reset_idx`` writes after it.
    """

    def __new__(cls, num_envs: int, env_cfg: dict, show_viewer: bool = False,
                device=None):
        """Dispatch construction to the vision or vector subclass.

        Args:
            num_envs: Number of parallel environments to allocate.
            env_cfg: Environment config dict; ``env_cfg["vision"]`` selects the
                concrete subclass.
            show_viewer: Whether to open the interactive Genesis viewer.
            device (str | torch.device | None): Torch device for the sim; defaults to the Genesis device.

        Returns:
            An uninitialized instance of the vision or vector subclass when
            called on the base class, or of ``cls`` itself when called on a
            subclass.
        """
        # constructing the base dispatches to the vision/vector subclass
        if cls is DeepRacerEnv:
            from .vector_env import VectorDeepRacerEnv
            from .vision_env import VisionDeepRacerEnv
            cls = VisionDeepRacerEnv if env_cfg["vision"]["vision"] else VectorDeepRacerEnv
        return object.__new__(cls)

    def __init__(self, num_envs: int, env_cfg: dict, show_viewer: bool = False,
                 device=None) -> None:
        """Build the scene, car, track, renderer, and per-env buffers.

        Resolves timestep/episode length and allocates state via :meth:`_init_buffers`.

        Args:
            num_envs: Number of parallel environments.
            env_cfg: Environment config dict (timestep, decimation, track name(s),
                camera/lookahead/reward settings, optional ``action_table``,
                domain-randomization flags, and so on).
            show_viewer: Whether to open the interactive Genesis viewer.
            device (str | torch.device | None): Torch device for the sim; defaults to the Genesis device.
        """
        self.device = torch.device(device) if device is not None else gs.device
        self.cfg = env_cfg
        self.num_envs = num_envs
        self.num_actions = 2
        self.vision = env_cfg["vision"]["vision"]
        # Opt-in coarse fence (DRG_STEP_SYNC=1): one device sync per control step
        # after the physics kernels, before torch (PPO) proceeds. Drains in-flight
        # quadrants kernels so its async free never overlaps them — mitigates the
        # sporadic CUDA_ERROR_ILLEGAL_ADDRESS in cuMemFreeAsync (a timing race in
        # quadrants' async allocator; lever-confirmed that synchronization fixes
        # it). Far cheaper than PYTORCH_NO_CUDA_MEMORY_CACHING (per-free sync).
        self._step_sync = (os.environ.get("DRG_STEP_SYNC") == "1"
                           and torch.cuda.is_available())
        # action-space DR (env-side; the rsl-rl backend has no transform pipeline):
        # k-step command latency then per-channel gaussian noise. Off by default.
        self.action_dr = dict(env_cfg.get("action_dr", {}))
        self._act_delay = int(self.action_dr.get("delay_steps", 0))
        # Camera-only curvature speed governor (envs/governor.py). A feature
        # set attaches it together with the curvature estimate it reads, so a
        # front that has no estimate leaves this None and the step below stays
        # bit-identical to the ungoverned path.
        self.speed_governor = None
        self.perception_curvature = None
        # steering asymmetry (sim2real car-pull calibration): None while the
        # ratio range and the trim are both unset, so the legacy path (no
        # gain/trim applied) stays bit-identical.
        asym_ratio = self.action_dr.get("steer_asym_ratio_range")
        asym_trim = float(self.action_dr.get("steer_asym_trim") or 0.0)
        self._steer_asym_active = bool(asym_ratio) or asym_trim > 0
        if self._steer_asym_active:
            lo, hi = asym_ratio if asym_ratio is not None else (1.0, 1.0)
            self._asym_ratio_lo = float(lo)
            self._asym_ratio_hi = float(hi)
            self._asym_trim = asym_trim
            self._asym_symmetric_frac = float(
                self.action_dr.get("steer_asym_symmetric_frac") or 0.0)
        # per-episode randomisation around steer_curve and throttle map
        curve_l = self.action_dr.get("steer_curve_left_gain")
        curve_r = self.action_dr.get("steer_curve_right_gain")
        curve_o = self.action_dr.get("steer_curve_offset_deg")
        self._steer_curve_dr_active = bool(self.action_dr.get("steer_curve")) and (
            curve_l is not None or curve_r is not None or curve_o is not None
        )
        if self._steer_curve_dr_active:
            self._steer_curve_left_range = (
                (float(curve_l[0]), float(curve_l[1]))
                if curve_l is not None else (1.0, 1.0)
            )
            self._steer_curve_right_range = (
                (float(curve_r[0]), float(curve_r[1]))
                if curve_r is not None else (1.0, 1.0)
            )
            self._steer_curve_offset_range = (
                (float(curve_o[0]), float(curve_o[1]))
                if curve_o is not None else (0.0, 0.0)
            )
        has_throttle = bool(self.action_dr.get("throttle_scale"))
        raw_mps = self.action_dr.get("throttle_mps_per_unit")
        self._throttle_mps_range = (
            (float(raw_mps[0]), float(raw_mps[1]))
            if has_throttle and raw_mps is not None else None
        )
        raw_db = self.action_dr.get("throttle_deadband_range")
        self._throttle_deadband_range = (
            (float(raw_db[0]), float(raw_db[1]))
            if has_throttle and raw_db is not None else None
        )
        # start/stop shaping of the wheel-speed target (ADR 0012): per-episode
        # ranges for the acceleration limit, deceleration limit and start delay
        self._start_stop_ranges = {
            name: (float(raw[0]), float(raw[1]))
            for name in START_STOP_KNOBS
            if has_throttle and (raw := self.action_dr.get(name)) is not None
        }
        # image-space DR config (applied on the camera obs by the vision subclass)
        self.image_aug = dict(env_cfg.get("image_aug", {}))
        # discrete action support: a (K, 2) table of [steer, speed] pairs.
        # step() accepts index tensors (N,) and looks them up — every consumer
        # (training, eval, collection) stays agnostic.
        table = env_cfg["action"]["action_table"]
        self.action_table = (torch.tensor(table, dtype=torch.float32,
                                          device=self.device)
                             if table else None)
        # Discrete policies choose a table INDEX; expose K so a trainer can
        # size its categorical head from the env alone.
        self.num_actions = (int(self.action_table.shape[0])
                            if self.action_table is not None else 2)

        sim = env_cfg["sim"]
        self.dt = sim["dt"] * sim["decimation"]  # control dt
        # Episode step budget. ``None`` seconds means "derive one per track"
        # from ``termination.laps_target``: the guard is resolved AFTER the
        # track is built, because it needs each env's own lap length.
        self.laps_target = env_cfg["termination"].get("laps_target")
        episode_length_s = sim["episode_length_s"]
        self.episode_time_guard_s: torch.Tensor | None = None

        track = sim["track"]
        names = track if isinstance(track, (list, tuple)) else [track]
        # Part O: camera multi-track needs spatial tiling (each variant on its
        # own world tile) so an env's camera sees only its home track. Feature
        # and single-track envs get no offset (spacing 0), so they are unchanged.
        tiling = self.vision and len(names) > 1
        grid_spacing = sim.get("track_grid_spacing", 100.0) if tiling else 0.0
        self.track = MultiTrack(names, num_envs, self.device, grid_spacing=grid_spacing)

        if episode_length_s is None and self.laps_target is not None:
            # Per-env guard sized so ``laps_target`` laps are comfortably
            # achievable at ``v_floor`` (configs/lap_guard.py is the one source
            # of the formula, so eval and the record derive the same number).
            from ..configs.lap_guard import V_FLOOR_DEFAULT, lap_guard_s, lap_guard_steps
            v_floor = env_cfg["termination"].get("v_floor", V_FLOOR_DEFAULT)
            self.episode_time_guard_s = lap_guard_s(
                self.track.total_len_env, self.laps_target, v_floor)
            self.max_episode_length = lap_guard_steps(self.episode_time_guard_s, self.dt)
        else:
            if episode_length_s is None:       # defensive: no lap target either
                episode_length_s = 30.0
            self.max_episode_length = math.ceil(episode_length_s / self.dt)
            self.episode_time_guard_s = torch.full(
                (num_envs,), float(episode_length_s),
                device=self.device, dtype=torch.float32)

        # view="gui" opens the interactive Genesis viewer window (Part M); the
        # explicit show_viewer arg still works and either one enables it.
        self.view = sim.get("view", "none")
        show_viewer = show_viewer or self.view == "gui"
        build_scene(self, env_cfg, show_viewer)      # -> self.renderer, scene, car, track_entity
        car_cfg = dict(env_cfg["car"])
        if "throttle_decel_limit" in self._start_stop_ranges:
            # the stock cap brakes at only ~0.7 m/s^2 (the real car: ~1.1), so the
            # limit, not the motor, must set the stop; the rise is limited separately
            car_cfg["wheel_max_torque"] = max(car_cfg["wheel_max_torque"], BRAKE_TORQUE_NM)
        self.car.configure(car_cfg, self.device)
        # mirror the car's dof handles on the env (domain randomization reads them)
        self.steer_dofs = self.car.steer_dofs
        self.wheel_dofs = self.car.wheel_dofs
        self.wheel_radius = self.car.wheel_radius
        self.steering_model = self.car.steering_model
        self.renderer.finalize(self, env_cfg["vision"])   # attach cameras, appearance/obs state
        # Opt-in output-space controller (control.pid): corrects the command on
        # its way to the actuator from the measured state. Empty config -> None,
        # and the step below stays bit-identical to the no-controller path.
        # Built BEFORE _init_buffers, which respawns every env through reset_idx.
        from ..control import build_controller
        self.control = build_controller(
            env_cfg.get("control") or {},
            action_cfg=env_cfg["action"], action_dr=self.action_dr,
            num_envs=self.num_envs, dt=self.dt, device=self.device)
        self._init_buffers(env_cfg)

    # ------------------------------------------------------------------ hooks
    def _init_obs_buffers(self, env_cfg: dict) -> None:
        """Preallocate camera image buffers (subclass hook, vision only).

        No-op on the base env; vision subclasses override it to size image tensors.

        Args:
            env_cfg: Environment config dict (camera resolution, etc.).
        """

    def _observe_camera(self, env_ids: torch.Tensor | None = None) -> None:
        """Refresh the camera observation (subclass hook, vision only).

        No-op on the base env; vision subclasses render and advance their history.

        Args:
            env_ids: Envs just respawned, the only ones a re-render restarts;
                ``None`` advances every env by one control step.
        """

    def _reset_obs_dr(self, env_ids: torch.Tensor) -> None:
        """Clear stateful observation DR for respawned envs (subclass hook).

        No-op on the base env; vision subclasses reset per-env camera-latency
        history so a fresh episode does not observe a pre-reset frame.

        Args:
            env_ids: Indices of the envs that were just respawned.
        """

    def _rewind_obs_rng(self, seed: int | None) -> None:
        """Rewind or detach vision-side CRN RNG streams (subclass hook)."""

    def _obs_groups(self) -> dict:
        """Assemble the observation groups exposed by :meth:`get_observations`.

        The base emits ``state`` (or, under Part K.3 per-signal routing, the two
        vectors ``obs_actor``/``obs_critic``); vision subclasses add ``camera``.

        Returns:
            Mapping from observation-group name to its tensor.
        """
        if self._routed:
            return {"obs_actor": self.obs_actor_buf, "obs_critic": self.obs_critic_buf}
        return {"state": self.state_buf}

    @property
    def spec_cam(self):
        """Return the spectator debug camera, or ``None`` if unset.

        Forwards to the injected renderer so callers need not reach through it.

        Returns:
            The spectator camera handle, or ``None`` when no such camera was
            attached.
        """
        return self.renderer.spec_cam

    @property
    def camera_stack(self) -> torch.Tensor | None:
        """Return the stacked camera frames the policy observes, or ``None``.

        Always ``None`` here; vision envs that stack frames override it.

        Returns:
            ``None`` on an env without stacked camera observations.
        """
        return None

    @property
    def action_latency_steps(self) -> torch.Tensor:
        """Per-env actuation latency of this episode, in whole control steps.

        Read-only view of the actuation-timing DR's per-episode base latency
        (ADR 0005), so telemetry can report the delay the physics actually saw
        without reaching into ``_timing``. Zero for every env while no timing
        knob is set. Per-decision jitter and drops are not included: they are
        drawn inside the queue and are not recoverable after the fact.

        Returns:
            ``(N,)`` latency in control steps (``latency_s / dt``), float.
        """
        if self._timing is None:
            return torch.zeros(self.num_envs, device=self.device)
        return self._timing.latency_s / self.dt

    def attach_scenarios(self, bank, *, offset: int = 0) -> None:
        """Attach a CRN scenario bank, or detach with None.

        Each env starts at restart counter ``offset`` on its own track slot.

        Args:
            bank: A :class:`~deepracer_genesis.crn.ScenarioBank`, or None to
                return every env to the global-RNG draw path.
            offset: Per-env restart counter to start from (default 0).

        Raises:
            ValueError: If ``bank`` does not cover every track in this env.
        """
        if bank is not None:
            missing = [n for n in self.track.names if n not in bank.tracks]
            if missing:
                raise ValueError(
                    f"scenario bank covers tracks {list(bank.tracks)} but this env "
                    f"needs {missing}"
                )
            self.scenarios = bank
            self._scenario_slots = _scenario_slots_for(self.track.variant_idx)
            self.scenario_ordinal.fill_(int(offset))
            _rewind_env_crn_rng(self, bank.seed)
        else:
            self.scenarios = None
            self._scenario_slots = None
            self.scenario_ordinal.zero_()
            _rewind_env_crn_rng(self, None)

    def reset_scenarios(self) -> None:
        """Rewind every env's restart counter and CRN step RNGs to episode 0."""
        self.scenario_ordinal.zero_()
        bank = self.scenarios
        if bank is None:
            return
        self._scenario_slots = _scenario_slots_for(self.track.variant_idx)
        _rewind_env_crn_rng(self, bank.seed)

    def _scenario_batch(self, env_ids: torch.Tensor):
        """Return each resetting env's next scenario on its own track slot.

        Args:
            env_ids: Envs about to respawn.

        Returns:
            One :class:`~deepracer_genesis.crn.Scenario` per env id, or None
            when no bank is attached. Increments each env's restart counter.
        """
        if self.scenarios is None:
            return None
        slots = getattr(self, "_scenario_slots", None)
        if slots is None:
            slots = _scenario_slots_for(self.track.variant_idx)
            self._scenario_slots = slots
        names = self.track.names
        variants = self.track.variant_idx[env_ids].tolist()
        ordinals = self.scenario_ordinal[env_ids].tolist()
        ids = env_ids.tolist()
        batch = [
            self.scenarios.scenario(names[v], slots[j], k, track_geom=self.track)
            for j, v, k in zip(ids, variants, ordinals)
        ]
        self.scenario_ordinal[env_ids] += 1
        return batch

    def enable_step_snapshot(self) -> None:
        """Publish the step's own pose/speed/command in ``step_info`` (telemetry).

        ``step_info`` already carries the terminal flags pre-reset; this adds
        the pose, the track-frame terms, the body rates and the applied command,
        so a recorder can log the state that ENDED an episode instead of the
        respawn that ``reset_idx`` writes a moment later. Opt-in because only
        eval consumes it: training keeps paying nothing for the copies.
        """
        self._snapshot_state = True

    # ---------------------------------------------------------------- buffers
    def _init_buffers(self, env_cfg: dict) -> None:
        """Allocate per-env episode state and resolve the reward function.

        Sizes the ``(N, num_state_obs)`` state vector and reward/termination buffers.

        Args:
            env_cfg: Environment config dict (``lookahead_k``, ``reward_fn`` and
                ``reward_scales``/``reward_scale_overrides``, ``emit_cost``,
                ``cost_fn``, etc.).

        Raises:
            ValueError: If a custom reward function is supplied without explicit
                reward scales.
        """
        N = self.num_envs
        self.episode_length_buf = torch.zeros(N, device=self.device, dtype=torch.long)
        self.reset_buf = torch.ones(N, device=self.device, dtype=torch.bool)
        self.rew_buf = torch.zeros(N, device=self.device)
        self.time_out_buf = torch.zeros(N, device=self.device, dtype=torch.bool)
        # a SUCCESS terminal (laps_target reached) is its own buffer: it must
        # never be folded into time_out_buf, or the metrics cannot tell "too
        # slow to finish" from "finished the race".
        self.success_buf = torch.zeros(N, device=self.device, dtype=torch.bool)
        # metres driven since the episode's own spawn: the lap-target quantity
        # (progress/track_length), identical to the evaluator's mean_laps.
        self.episode_progress_m = torch.zeros(N, device=self.device)
        self.actions = torch.zeros(N, 2, device=self.device)
        self.last_actions = torch.zeros(N, 2, device=self.device)
        if self._act_delay > 0:      # ring buffer of the last k commands (action DR)
            self._act_buf = torch.zeros(N, self._act_delay, 2, device=self.device)
        if self._steer_asym_active:  # per-env steering gain/trim, redrawn on reset
            self._asym_g_l = torch.ones(N, device=self.device)
            self._asym_g_r = torch.ones(N, device=self.device)
            self._asym_b = torch.zeros(N, device=self.device)
        if self._steer_curve_dr_active:
            self._steer_curve_g_l = torch.ones(N, device=self.device)
            self._steer_curve_g_r = torch.ones(N, device=self.device)
            self._steer_curve_off_deg = torch.zeros(N, device=self.device)
        else:
            self._steer_curve_g_l = None
            self._steer_curve_g_r = None
            self._steer_curve_off_deg = None
        self._throttle_mps = (
            torch.zeros(N, device=self.device)
            if self._throttle_mps_range is not None else None
        )
        self._throttle_deadband = (
            torch.zeros(N, device=self.device)
            if self._throttle_deadband_range is not None else None
        )
        self._start_stop = {
            name: torch.zeros(N, device=self.device) for name in self._start_stop_ranges
        }
        # shaper state: the limited wheel-speed target and the time spent waiting to start
        self._v_cmd = torch.zeros(N, 1, device=self.device) if self._start_stop else None
        self._start_wait = torch.zeros(N, 1, device=self.device) if self._start_stop else None
        # actuation timing DR (ADR 0005): a per-env pending-command queue the
        # substep loop drains; None while every timing knob is unset, so the
        # legacy path stays bit-identical. Its draws come from its own
        # generator, so turning it on leaves spawn and image-aug streams alone.
        self._timing = self._build_timing(env_cfg)
        self.applied_actions = self.actions
        self.progress_m = torch.zeros(N, device=self.device)
        self.laps = torch.zeros(N, device=self.device)
        # per-env driving direction: +1 follows waypoint order (counter-
        # clockwise on re:Invent tracks), -1 drives the track reversed.
        self.dir_sign = torch.ones(N, device=self.device)
        # per-env track-width DR (feature mode): scales the rulebook half_width
        # (off_track / lateral norm / centered reward) without touching the mesh;
        # redrawn each reset. 1.0 = nominal. Torch-only, so no genesis-setter cost.
        self.track_width_factor = torch.ones(N, device=self.device)
        # per-env observation-noise std (feature mode): drawn per episode on
        # reset_idx from cfg["obs"]["obs_noise"] (scalar or (lo, hi) range);
        # 0.0 = clean obs. Applied to actor buffer only when routed.
        self.obs_noise_std = torch.zeros(N, device=self.device)
        self.offtrack_buf = torch.zeros(N, device=self.device, dtype=torch.bool)
        self.flipped_buf = torch.zeros(N, device=self.device, dtype=torch.bool)
        self.nonfinite_buf = torch.zeros(N, device=self.device, dtype=torch.bool)
        # telemetry-only: publish the step's own pose/speed/command in
        # step_info (see enable_step_snapshot). Off, so training pays nothing.
        self._snapshot_state = False
        self.emit_cost = bool(env_cfg["reward"]["emit_cost"])
        self.cost_fn = env_cfg["reward"]["cost_fn"] or "offtrack"
        if self.emit_cost:
            self.cost_buf = torch.zeros(N, device=self.device)
            self.cost_episode_sum = torch.zeros(N, device=self.device)
        self.extras = {"log": {}}
        # Common random numbers (crn.ScenarioBank): when attached, each reset
        # takes the env's next bank entry instead of drawing from the global
        # RNG, so every arm replays the same poses and per-episode DR. None
        # (the default) leaves the RNG path byte-identical.
        self.scenarios = None
        self.scenario_ordinal = torch.zeros(N, dtype=torch.long, device=self.device)
        self._scenario_slots: list[int] | None = None
        self._action_noise_gen: torch.Generator | None = None
        self._obs_noise_gen: torch.Generator | None = None

        from .features import resolve_feature_set
        obs_cfg = env_cfg["obs"]
        self.lookahead_k = obs_cfg["lookahead_k"]
        # Part K.3: per-signal actor/critic routing emits two vectors
        # (obs_actor/obs_critic) instead of one "state"; None keeps the single
        # vector (byte-identical default path).
        routing = obs_cfg.get("obs_routing")
        self._routed = routing is not None
        ctl_obs_dim = (self.control.obs_dim
                       if self.control is not None else 0)
        if self._routed:
            from .features import RoutedFeatures
            self.feature_set = RoutedFeatures(self, dict(routing))
            self.num_state_obs = self.feature_set.dim + ctl_obs_dim
            self.obs_actor_buf = torch.zeros(
                N, self.feature_set.actor_dim + ctl_obs_dim, device=self.device)
            self.obs_critic_buf = torch.zeros(
                N, self.feature_set.critic_dim + ctl_obs_dim, device=self.device)
            self.state_buf = self.obs_critic_buf               # NaN guard/snapshot
        else:
            self.feature_set = resolve_feature_set(obs_cfg["feature_set"])(
                self, dict(obs_cfg["feature_params"]))
            self.num_state_obs = self.feature_set.dim + ctl_obs_dim
            self.state_buf = torch.zeros(N, self.num_state_obs, device=self.device)
        self._init_obs_buffers(env_cfg)

        # Shared lazy signal bus (Part K.1): populated per step, read by any
        # consumer (feature vector / reward / cost). Invalidated in
        # _post_physics; nothing pays for a signal it never reads.
        from .signals import SignalBus
        self.signals = SignalBus(self)

        from .rewards import deepracer
        reward_cfg = env_cfg["reward"]
        reward_fn = reward_cfg["reward"] or deepracer   # None -> default
        self.reward_terms = reward_fn
        overrides = reward_cfg["reward_scale_overrides"]
        if reward_fn is deepracer:
            # tweaks merge over the tuned defaults
            self.reward_scales = dict(reward_cfg["reward_scales"])
            self.reward_scales.update(overrides)
        else:
            # custom fn: its scales stand alone (defaults reference terms the
            # custom fn does not produce). Empty scales = a verbatim reward fn
            # (bare tensor / 'total' term) — checked at the first compute_reward,
            # the earliest point the fn's return shape is known.
            self.reward_scales = dict(overrides)
        self.reward_params = dict(reward_cfg.get("reward_params") or {})
        if self.emit_cost:
            # the cost stream replaces the offtrack shaping term (plan: pull
            # offtrack/crash OUT of the reward, constrain them instead)
            self.reward_scales.pop("off_track", None)
        self.episode_sums = {k: torch.zeros(N, device=self.device) for k in self.reward_scales}

        self.reset_idx(torch.arange(N, device=self.device))
        # Physics DR applied ONCE per run (static per-env bodies), not per reset.
        # EMPIRICAL: on genesis 1.2.3 + quadrants 1.1.1, per-episode physics DR
        # still sporadically crashes with CUDA_ERROR_ILLEGAL_ADDRESS (2/3 GPU
        # runs died at iter 21 / iter 571), whereas static (build-time) DR runs
        # clean past the danger zone — so DR is applied here, once. Each env
        # keeps its own randomized friction/mass/COM/gains/armature + camera
        # mount for the run; only spawn/direction (state) randomizes per reset.
        if self.cfg["rand"]["randomize"]:
            all_ids = torch.arange(N, device=self.device)
            randomize_physics(self, all_ids)
            randomize_armature(self, all_ids)
            self.renderer.randomize_mount(self, all_ids)
        self._post_physics()

    # ------------------------------------------------------------------- step
    def _shape_speed(self, speed: torch.Tensor, dt: float) -> torch.Tensor:
        """Apply the start delay and slew limits to a wheel-speed target (ADR 0012).

        Args:
            speed: Wheel-speed target in m/s, ``(N, 1)``.
            dt: Seconds the shaped command is held for.

        Returns:
            ``speed`` itself while no start/stop knob is set, else the shaped command.
        """
        if self._v_cmd is None:
            return speed
        k = self._start_stop
        self._v_cmd, self._start_wait = mdp.shape_wheel_speed(
            speed, self._v_cmd, self._start_wait, dt,
            accel=_col(k.get("throttle_accel_limit")),
            decel=_col(k.get("throttle_decel_limit")),
            delay=_col(k.get("throttle_start_delay_s")),
        )
        return self._v_cmd

    def _build_timing(self, env_cfg: dict):
        """Build the actuation-timing queue, or None when its knobs are unset.

        Args:
            env_cfg: Environment config; reads ``action_dr.latency_ms`` /
                ``latency_jitter_ms`` / ``decision_drop`` and ``sim.seed``.

        Returns:
            An ``ActuationTiming`` instance, or ``None``.

        Raises:
            ValueError: If the timing knobs are combined with ``delay_steps``.
        """
        dr = self.action_dr
        latency = dr.get("latency_ms")
        jitter = float(dr.get("latency_jitter_ms") or 0.0)
        drop = float(dr.get("decision_drop") or 0.0)
        if latency is None and not jitter and not drop:
            return None
        if self._act_delay > 0:
            raise ValueError("actuation timing (latency_ms / latency_jitter_ms / "
                             "decision_drop) cannot be combined with delay_steps")
        from ..randomization.actuation_timing import ActuationTiming
        sim = env_cfg["sim"]
        return ActuationTiming(
            self.num_envs, latency_ms=0.0 if latency is None else latency,
            jitter_ms=jitter, drop=drop, sim_dt=sim["dt"],
            decimation=sim["decimation"], device=self.device,
            seed=int(sim.get("seed", 0)))

    def _apply_action_dr(self, a: torch.Tensor) -> torch.Tensor:
        """Env-side action DR: k-step latency, gaussian noise, steering asymmetry.

        :meth:`step` applies the two parts separately (:meth:`_delay_action`,
        then :meth:`_actuation_dr`) so the noise and the asymmetry reach only
        the actuated command, never ``self.actions``.

        Args:
            a: The clipped ``(N, 2)`` action tensor in [-1, 1].

        Returns:
            The delayed, noised (and, if set, asymmetric) command, clamped to
            [-1, 1].
        """
        if self._act_delay > 0:
            a = self._delay_action(a)
        return self._actuation_dr(a)

    def _delay_action(self, a: torch.Tensor) -> torch.Tensor:
        """Legacy ``delay_steps``: return the command chosen k steps ago.

        Args:
            a: The clipped ``(N, 2)`` action chosen this step.

        Returns:
            The ``(N, 2)`` action chosen ``delay_steps`` steps ago (zeros at
            the start of an episode).
        """
        out = self._act_buf[:, -1].clone()
        self._act_buf.copy_(
            torch.cat([a.unsqueeze(1), self._act_buf[:, :-1]], dim=1))
        return out

    def _actuation_dr(self, a: torch.Tensor) -> torch.Tensor:
        """Perturb a command on its way to the actuator: noise, then asymmetry.

        Args:
            a: The ``(N, 2)`` command in [-1, 1] (after any legacy delay).

        Returns:
            A new ``(N, 2)`` tensor: ``a`` plus per-channel gaussian noise,
            clamped to [-1, 1], then the per-episode steering asymmetry if set.
            ``a`` itself is not modified.
        """
        dr = self.action_dr
        sn, pn = dr.get("steer_noise", 0.0), dr.get("speed_noise", 0.0)
        if sn or pn:
            gen = getattr(self, "_action_noise_gen", None)
            if gen is None:
                noise = torch.stack([
                    torch.randn(a.shape[0], device=a.device) * sn,
                    torch.randn(a.shape[0], device=a.device) * pn], dim=1)
            else:
                noise = torch.stack([
                    torch.randn(a.shape[0], device=a.device, generator=gen) * sn,
                    torch.randn(a.shape[0], device=a.device, generator=gen) * pn], dim=1)
            a = a + noise
        a = a.clamp(-1.0, 1.0)
        if self._steer_asym_active:
            # AFTER noise/latency/clamp, right before the command would reach
            # the actuator: s' = clip(s * (g_L if s > 0 else g_R) + b, -1, 1)
            from ..randomization.steer_asym import apply_steer_asym
            a = apply_steer_asym(a, self._asym_g_l, self._asym_g_r, self._asym_b)
        return a

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Advance every env by one control step (``decimation`` physics steps).

        Maps actions to limits, steps physics, recomputes obs/reward/termination.

        Args:
            actions: Either ``(N, 2)`` normalized ``[steering, throttle]`` in
                ``[-1, 1]`` or ``(N,)`` action-table indices for discrete policies.

        Returns:
            A tuple ``(obs_tensordict, reward, done, extras)`` where ``reward`` and
            ``done`` are ``(N,)`` tensors. ``extras["log"]`` carries per-episode
            stats at reset boundaries and ``extras["time_outs"]`` flags
            truncations.
        """
        if self.action_table is not None and actions.dim() == 1:
            actions = self.action_table[actions.long()]
        # The policy's chosen command. The last_action feature and the
        # action_rate / steering penalties read it, as on the car, whose node
        # only knows what it chose; the action DR below perturbs only the
        # command the actuator receives (QUESTIONS 8d, 2026-10-20: the noise
        # and the steering asymmetry used to be written back into
        # self.actions, so the policy was observed and charged on them).
        self.actions = torch.clip(actions, -1.0, 1.0)
        if self.speed_governor is not None:
            # Camera-only curvature ceiling on the COMMANDED speed (never on
            # cfg["action"]["max_speed"], which would also move the 22 onboard
            # speed-error channels). Writes back into self.actions so the
            # features, the action-rate penalty and the error channels all see
            # the governed command the car would log.
            self.actions = self.speed_governor.apply(self, self.actions)
        command = self.actions
        if self.control is not None:
            # controller first, then the actuator's own imperfections: the PID
            # is part of the car's control stack, the noise/asymmetry/timing DR
            # is the hardware downstream of it. Reads the previous step's
            # (causally available) measured state.
            command = self.control(command, {
                "lateral": self.lateral,
                "v_lateral": self.v_lateral,
                "v_forward": self.v_forward,
            })
        if self.action_dr:
            if self._act_delay > 0:
                # legacy delay_steps keeps feeding the features the delayed
                # command (ADR 0005), bit-identical for existing specs; the
                # controller's command, when present, is what gets delayed
                command = self._delay_action(command)
                self.actions = command
            command = self._actuation_dr(command)
        decimation = self.cfg["sim"]["decimation"]
        if self._timing is None:
            self.applied_actions = command
            steer, speed = mdp.map_command(self, command)
            self.car.drive(steer, self._shape_speed(speed, self.dt))
            for _ in range(decimation):
                self.scene.step()
        else:
            # ADR 0005: the actuated command joins the queue now; every
            # substep lands what is due and drives the car with it, so a
            # command takes effect ceil(latency / sim dt) substeps after its
            # decision while `actions` (features, penalties) stays the chosen one.
            self._timing.issue(command)
            for _ in range(decimation):
                self.applied_actions = self._timing.advance()
                steer, speed = mdp.map_command(self, self.applied_actions)
                self.car.drive(steer, self._shape_speed(speed, self.dt / decimation))
                self.scene.step()
        if self._step_sync:
            torch.cuda.synchronize()   # coarse fence (see __init__); opt-in

        self.episode_length_buf += 1
        self._post_physics()
        mdp.compute_reward(self)
        mdp.check_termination(self)

        # pre-reset snapshot: reset_idx destroys these for done rows, but
        # wrappers/evaluators need the values of the step that just happened
        self.step_info = {
            "progress_delta": self.d_progress.clone(),
            "laps": self.laps.clone(),
            "offtrack": self.offtrack_buf.clone(),
            "flipped": self.flipped_buf.clone(),
            "time_out": self.time_out_buf.clone(),
            "success": self.success_buf.clone(),
            "laps_done": self.episode_progress_m.clone() / self.track.total_len_env.clamp(min=1e-6),
            "nonfinite": self.nonfinite_buf.clone(),
            "terminal_state": self.state_buf.clone(),
        }
        if self._snapshot_state:
            # The step's own physics/pose/command state, for telemetry only
            # (enable_step_snapshot; off in training, which reads none of it).
            # reset_idx teleports done rows and _post_physics(env_ids) re-reads
            # them, so without this a done row logs the RESPAWN state of the
            # step that ended the episode — a flipped car reads upright, a
            # moving car reads stopped, and the pose sits on the next spawn
            # point. Cloned where the reset rewrites the same tensor in place
            # (base_pos may be a zero-copy view of solver memory the reset
            # writes through, and the persistent buffers are indexed into);
            # the rest are fresh tensors _post_physics rebinds, so plain
            # references stay valid.
            self.step_info.update({
                "base_pos": self.base_pos.clone(),
                "yaw": self.yaw,
                "lateral": self.lateral,
                "half_width": self.half_width,
                "heading_err": self.heading_err,
                "progress_m": self.progress_m.clone(),
                "dir_sign": self.dir_sign.clone(),
                "v_forward": self.v_forward,
                "v_lateral": self.v_lateral,
                "yaw_rate": self.yaw_rate.clone(),
                "base_quat": self.base_quat.clone(),
                "ang_vel": self.ang_vel.clone(),
                "applied_actions": self.applied_actions.clone(),
                "chosen_actions": self.actions.clone(),
            })
            if self.control is not None:
                # policy-vs-applied divergence + the loops' internals, on the
                # same pre-reset row (telemetry only; nothing in training reads it)
                self.step_info.update(self.control.diag())
        if self.emit_cost:
            self.step_info["cost"] = self.cost_buf.clone()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self.reset_idx(env_ids)
            self._post_physics(env_ids)

        self.last_actions[:] = self.actions
        self.extras["time_outs"] = self.time_out_buf
        # No genesis<->torch stream fence needed: quadrants and torch both run on
        # the legacy NULL stream (stream 0), so allocator reuse is stream-ordered
        # by construction. The sporadic illegal-access came from quadrants 1.0.2
        # allocator bugs, fixed in >=1.2.3 — not a cross-stream race.
        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    # ---------------------------------------------------------- post-physics
    def _post_physics(self, env_ids: torch.Tensor | None = None) -> None:
        """Refresh cached kinematics, track-frame quantities, and observations.

        Reads pose/velocity, localizes the car, and rebuilds the state vector.

        Args:
            env_ids: Envs that were just reset this step; their ``d_progress`` is
                zeroed so a respawn does not register as forward progress, and
                only they restart their camera history. ``None`` updates all envs
                without that correction and advances every camera one step.
        """
        self.signals.invalidate()   # new step: drop the per-step signal cache
        pos, quat, vel, ang = self.car.kinematics()

        self.base_pos = pos
        # raw base-link orientation and angular velocity: kept as references
        # (both are rebound, never mutated in place) so the telemetry recorder
        # can derive roll/pitch and read the body rates without a second
        # kinematics read. No extra kernels, no training-path numerics change.
        self.base_quat = quat
        self.ang_vel = ang
        self.yaw = rules.yaw_from_quat(quat)
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        self.v_forward = vel[:, 0] * cy + vel[:, 1] * sy
        self.v_lateral = -vel[:, 0] * sy + vel[:, 1] * cy
        self.yaw_rate = ang[:, 2]
        self.up_z = rules.up_z_from_quat(quat)   # flip detection

        loc = self.track.localize(pos[:, :2])
        self.wp_idx = loc["wp_idx"]
        self.lateral = loc["lateral"]
        # track-width DR: one per-env scalar changes the effective road width
        # everywhere the rulebook reads it (off_track, lateral/half_width,
        # centered reward). 1.0 when the knob is off.
        self.half_width = loc["half_width"] * self.track_width_factor
        self.half_width_term = loc["half_width_term"] * self.track_width_factor
        # all track-frame quantities are expressed in the env's own driving
        # direction (dir_sign): a reversed car aligned with the reversed tangent
        # has heading_err 0 and accumulates positive progress
        rev = (self.dir_sign < 0).float()
        self.heading_err = rules.wrap(self.yaw - loc["track_yaw"] - rev * math.pi)
        new_progress = loc["progress_m"]
        # signed per-step progress: lap-wrapped, direction-oriented, and clamped
        # to the physical per-step bound (kills spurious progress from localize
        # nearest-waypoint jumps at track pinches — see rules.lap_progress).
        max_step = 1.5 * self.cfg["action"]["max_speed"] * self.dt
        self.d_progress, crossed = rules.lap_progress(
            self.progress_m, new_progress, self.track.total_len_env,
            self.dir_sign, max_step)
        if env_ids is not None and len(env_ids) > 0:
            self.d_progress[env_ids] = 0.0
        # cumulative distance from this episode's spawn (the lap-target score);
        # fresh resets contribute zero because their d_progress was just zeroed
        self.episode_progress_m += self.d_progress
        # wrap through the finish line while moving forward = one lap completed
        self.laps += (crossed & (self.d_progress > 0)).float()
        self.progress_m = new_progress

        # Camera before features (B-001): a set that reads the frame stack
        # (CNNPerceptionFeatures) must see this step's frame, as its CNN was
        # trained; latency_steps stays the only camera delay.
        self._observe_camera(env_ids)

        # ---- state obs (assembled by the selected feature set) ----
        _, obs_noise_hi = _obs_noise_range(self.cfg["obs"].get("obs_noise", 0.0))
        has_obs_noise = (obs_noise_hi > 0.0) and not self.vision
        ctl_obs = (self.control.obs_state(self.v_forward)
                   if self.control is not None and self.control.observe_state
                   else None)
        obs_gen = getattr(self, "_obs_noise_gen", None)
        if self._routed:
            # Part K.3: assemble both vectors; the critic superset backs the NaN
            # guard + terminal snapshot (state_buf), obs_noise perturbs the ACTOR
            # copy only (privileged clean critic — the value-of-asymmetry point).
            self.obs_actor_buf = self.feature_set.compute_actor()
            self.obs_critic_buf = self.feature_set.compute_critic()
            if ctl_obs is not None:
                self.obs_actor_buf = torch.cat([self.obs_actor_buf, ctl_obs], dim=1)
                self.obs_critic_buf = torch.cat([self.obs_critic_buf, ctl_obs], dim=1)
            self.state_buf = self.obs_critic_buf
            if has_obs_noise:
                eps = (torch.randn_like(self.obs_actor_buf) if obs_gen is None
                       else torch.randn(self.obs_actor_buf.shape,
                                        dtype=self.obs_actor_buf.dtype,
                                        device=self.obs_actor_buf.device,
                                        generator=obs_gen))
                self.obs_actor_buf = (
                    self.obs_actor_buf + eps * self.obs_noise_std[:, None]
                )
        else:
            self.state_buf = self.feature_set.compute()
            if ctl_obs is not None:
                self.state_buf = torch.cat([self.state_buf, ctl_obs], dim=1)
            if has_obs_noise:
                eps = (torch.randn_like(self.state_buf) if obs_gen is None
                       else torch.randn(self.state_buf.shape,
                                        dtype=self.state_buf.dtype,
                                        device=self.state_buf.device,
                                        generator=obs_gen))
                self.state_buf = (
                    self.state_buf + eps * self.obs_noise_std[:, None]
                )

    # ------------------------------------------------------------------ reset
    def reset_idx(self, env_ids: torch.Tensor) -> None:
        """Respawn the given envs and resample their per-episode DR draws.

        Spawns at random waypoints, redraws randomizations, and clears counters.

        Args:
            env_ids: Indices of the envs to respawn. An empty tensor is a no-op.
        """
        n = len(env_ids)
        if n == 0:
            return
        spawn = self.cfg["spawn"]
        # CRN: with a scenario bank attached, the episode's pose/direction and
        # per-episode DR come from its next entry (identical in every arm);
        # without one, the legacy global-RNG draws run unchanged.
        scen = self._scenario_batch(env_ids)
        if scen is None:
            pos_xy, yaw = self.track.spawn_pose(
                env_ids, spawn["random_start"],
                lateral_noise=spawn["spawn_lateral_noise"], yaw_noise=spawn["spawn_yaw_noise"])
            flip_p = _direction_flip_prob(spawn["random_direction"])
            if flip_p > 0.0:
                # draw driving direction per episode; the spawn faces the chosen
                # direction and all track-frame quantities follow it
                flip = torch.rand(n, device=self.device) < flip_p
                self.dir_sign[env_ids] = torch.where(flip, -1.0, 1.0)
                yaw = yaw + flip.float() * math.pi
            else:
                self.dir_sign[env_ids] = 1.0
        else:
            pos_xy = torch.tensor([[s.pos_x, s.pos_y] for s in scen],
                                  dtype=torch.float32, device=self.device)
            variant_offset = getattr(self.track, "variant_offset", None)
            if variant_offset is not None:
                pos_xy = pos_xy + variant_offset[self.track.variant_idx[env_ids]]
            yaw = torch.tensor([s.yaw for s in scen],
                               dtype=torch.float32, device=self.device)
            self.dir_sign[env_ids] = torch.tensor(
                [float(s.direction) for s in scen], device=self.device)

        # track-width DR (feature mode only): the rendered mesh width is fixed,
        # so scaling only the rulebook width would desync the camera view — scope
        # it to feature envs (torch-only; no crash-prone genesis setter).
        if self.cfg["rand"]["randomize"] and not self.vision:
            if scen is not None:
                self.track_width_factor[env_ids] = torch.tensor(
                    [s.dr["track_width_scale"] for s in scen],
                    dtype=torch.float32, device=self.device)
            else:
                lo, hi = self.cfg["rand"].get("track_width_scale", (1.0, 1.0))
                if (lo, hi) != (1.0, 1.0):
                    self.track_width_factor[env_ids] = (
                        lo + (hi - lo) * torch.rand(n, device=self.device))

        # per-episode observation-noise std (feature mode only): scalar fixes
        # the std, a (lo, hi) range draws U(lo, hi) per episode. Off consumes
        # no RNG draws so existing runs stay bit-identical.
        if not self.vision:
            if scen is not None and scen[0].dr.get("obs_noise") is not None:
                self.obs_noise_std[env_ids] = torch.tensor(
                    [float(s.dr["obs_noise"]) for s in scen],
                    dtype=torch.float32, device=self.device)
            else:
                n_lo, n_hi = _obs_noise_range(self.cfg["obs"].get("obs_noise", 0.0))
                if n_hi > n_lo:
                    self.obs_noise_std[env_ids] = (
                        n_lo + (n_hi - n_lo) * torch.rand(n, device=self.device))
                else:
                    self.obs_noise_std[env_ids] = n_lo

        self.renderer.resample_appearance(env_ids)   # world-color DR (vision only)
        resample_lens = getattr(self.renderer, "resample_lens", None)
        if resample_lens is not None:
            f_vals = (
                torch.tensor([float(s.dr["car_lens_f"]) for s in scen],
                             dtype=torch.float32, device=self.device)
                if scen is not None and "car_lens_f" in scen[0].dr else None
            )
            k1_vals = (
                torch.tensor([float(s.dr["car_lens_k1"]) for s in scen],
                             dtype=torch.float32, device=self.device)
                if scen is not None and "car_lens_k1" in scen[0].dr else None
            )
            resample_lens(env_ids, f_vals=f_vals, k1_vals=k1_vals)

        qpos = torch.zeros(n, 13, device=self.device)
        qpos[:, 0:2] = pos_xy
        qpos[:, 2] = spawn["spawn_height"]
        qpos[:, 3] = torch.cos(yaw / 2)
        qpos[:, 6] = torch.sin(yaw / 2)
        self.car.reset_pose(qpos, env_ids)
        # NOTE: physics DR is applied once at build (see __init__), not per reset
        # — per-episode physics setters sporadically crash even on genesis 1.2.3.
        # World-color DR above is torch-only, so it stays per reset.

        # episode logging
        self.extras["log"] = {}
        for key, sums in self.episode_sums.items():
            tag = f"diag_{key[1:]}" if key.startswith("_") else f"rew_{key}"
            self.extras["log"][f"Episode/{tag}"] = sums[env_ids].mean()
            sums[env_ids] = 0.0
        self.extras["log"]["Episode/length"] = self.episode_length_buf[env_ids].float().mean()
        self.extras["log"]["Episode/laps"] = self.laps[env_ids].mean()
        if self.emit_cost:
            self.extras["log"]["Episode/cost"] = self.cost_episode_sum[env_ids].mean()
            self.cost_episode_sum[env_ids] = 0.0

        self.episode_length_buf[env_ids] = 0
        self.laps[env_ids] = 0.0
        self.episode_progress_m[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        if self._timing is None and self.applied_actions is not self.actions:
            # with action DR the actuated command is its own tensor; zero the
            # respawned rows as the aliased tensor was (telemetry reads it)
            self.applied_actions[env_ids] = 0.0
        if self._act_delay > 0:              # clear delayed commands on reset
            self._act_buf[env_ids] = 0.0
        if self._steer_asym_active:          # resample the per-episode gain/trim
            if scen is not None:
                self._asym_g_l[env_ids] = torch.tensor(
                    [_asym_gains(s.dr)[0] for s in scen],
                    dtype=torch.float32, device=self.device)
                self._asym_g_r[env_ids] = torch.tensor(
                    [_asym_gains(s.dr)[1] for s in scen],
                    dtype=torch.float32, device=self.device)
                self._asym_b[env_ids] = torch.tensor(
                    [s.dr["steer_trim"] or 0.0 for s in scen],
                    dtype=torch.float32, device=self.device)
            else:
                from ..randomization.steer_asym import sample_steer_asym
                g_l, g_r, b = sample_steer_asym(
                    n, self.device, ratio_lo=self._asym_ratio_lo, ratio_hi=self._asym_ratio_hi,
                    trim=self._asym_trim, symmetric_frac=self._asym_symmetric_frac)
                self._asym_g_l[env_ids] = g_l
                self._asym_g_r[env_ids] = g_r
                self._asym_b[env_ids] = b
        if getattr(self, "_steer_curve_dr_active", False):
            if scen is not None:
                self._steer_curve_g_l[env_ids] = torch.tensor(
                    [s.dr["steer_curve_left_gain"] for s in scen],
                    dtype=torch.float32, device=self.device)
                self._steer_curve_g_r[env_ids] = torch.tensor(
                    [s.dr["steer_curve_right_gain"] for s in scen],
                    dtype=torch.float32, device=self.device)
                self._steer_curve_off_deg[env_ids] = torch.tensor(
                    [s.dr["steer_curve_offset_deg"] for s in scen],
                    dtype=torch.float32, device=self.device)
            else:
                l0, l1 = self._steer_curve_left_range
                r0, r1 = self._steer_curve_right_range
                o0, o1 = self._steer_curve_offset_range
                self._steer_curve_g_l[env_ids] = (
                    l0 + (l1 - l0) * torch.rand(n, device=self.device))
                self._steer_curve_g_r[env_ids] = (
                    r0 + (r1 - r0) * torch.rand(n, device=self.device))
                self._steer_curve_off_deg[env_ids] = (
                    o0 + (o1 - o0) * torch.rand(n, device=self.device))
        if getattr(self, "_throttle_mps_range", None) is not None:
            if scen is not None:
                self._throttle_mps[env_ids] = torch.tensor(
                    [s.dr["throttle_mps"] for s in scen],
                    dtype=torch.float32, device=self.device)
            else:
                m0, m1 = self._throttle_mps_range
                self._throttle_mps[env_ids] = (
                    m0 + (m1 - m0) * torch.rand(n, device=self.device))
        if getattr(self, "_throttle_deadband_range", None) is not None:
            if scen is not None:
                self._throttle_deadband[env_ids] = torch.tensor(
                    [s.dr["throttle_deadband"] for s in scen],
                    dtype=torch.float32, device=self.device)
            else:
                d0, d1 = self._throttle_deadband_range
                self._throttle_deadband[env_ids] = (
                    d0 + (d1 - d0) * torch.rand(n, device=self.device))
        for name, (lo, hi) in getattr(self, "_start_stop_ranges", {}).items():
            if scen is not None:
                self._start_stop[name][env_ids] = torch.tensor(
                    [s.dr[name] for s in scen], dtype=torch.float32, device=self.device)
            else:
                self._start_stop[name][env_ids] = lo + (hi - lo) * torch.rand(
                    n, device=self.device)
        if getattr(self, "_v_cmd", None) is not None:      # the car restarts at rest
            self._v_cmd[env_ids] = 0.0
            self._start_wait[env_ids] = 0.0
        if self._timing is not None:         # drop queued commands, redraw latency
            lat = (torch.tensor([s.dr["latency_ms"] for s in scen],
                                dtype=torch.float32, device=self.device)
                   if scen is not None and scen[0].dr.get("latency_ms") is not None
                   else None)
            self._timing.reset(env_ids, latency_ms=lat)
            self.applied_actions = self._timing.applied
        if self.control is not None:         # clear the loops' integrators/history
            self.control.reset(env_ids)
        self.feature_set.reset(env_ids)   # clear any per-env feature history
        self._reset_obs_dr(env_ids)       # clear stateful obs DR (camera latency)
        self.progress_m[env_ids] = self.track.localize(pos_xy, envs_idx=env_ids)["progress_m"]

    # ----------------------------------------------------------- observations
    def get_observations(self) -> TensorDict:
        """Assemble the current observation as a TensorDict.

        Wraps the groups from :meth:`_obs_groups` with the batch size and device.

        Returns:
            A TensorDict of batch size ``[num_envs]`` holding the ``state`` (and,
            on vision envs, ``camera``) observation groups.
        """
        return TensorDict(self._obs_groups(), batch_size=[self.num_envs], device=self.device)

    def render_topdown(self) -> torch.Tensor:
        """Render a per-env top-down view for validation.

        Delegates to the renderer's top-down pass.

        Returns:
            A ``(N, H, W, 3)`` uint8 tensor: one bird's-eye view per env.
        """
        return self.renderer.topdown(self)

    def render_spectator(self) -> torch.Tensor:
        """Render a single high-res top-down view of all envs.

        Delegates to the renderer's spectator pass.

        Returns:
            An ``(H, W, 3)`` uint8 image showing every env's car in one
            bird's-eye view.
        """
        return self.renderer.spectator(self)
