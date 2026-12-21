"""Pluggable rendering strategies for the DeepRacer env.

The env holds ONE ``Renderer``; the strategy owns every vision decision.
"""

from __future__ import annotations

import glob
import math
import os
from typing import TYPE_CHECKING

import genesis as gs
import numpy as np
import torch

# Visual DR *definitions* live in randomization/visual.py; the renderer is the
# application site that imports and calls them (Part L).
from ..randomization.car_lens import (
    apply_car_lens,
    build_lens_grid,
    min_render_fov_deg,
    work_hw_for,
)
from ..randomization.visual import (
    add_pixel_noise,
    apply_fov_zoom,
    fov_zoom,
    sample_env_map,
    sample_fov_deg,
    sample_mount_height,
    sample_mount_transforms,
    sample_world_color,
)
from .look import LIGHT_DIR, apply_look, get_look

#: offset on ``cfg["sim"]["seed"]`` for the FOV-DR generator, so its stream is
#: independent of the actuation-timing generator seeded with the seed itself
_FOV_SEED_OFFSET = 0x0F0F

if TYPE_CHECKING:
    from .base_env import DeepRacerEnv


def camera_offset_T(pitch_deg: float) -> np.ndarray:
    """Build the mount transform from the ``camera_link`` frame to the camera.

    Maps into the Genesis camera frame (looking along -z, +y up) and rotates
    it about the camera x axis by ``pitch_deg``.

    Args:
        pitch_deg: Pitch of the view relative to the ``camera_link`` frame, in
            degrees; positive values tilt the view UP (the -z view axis gains a
            +y component). The URDF already tilts the link 15 deg down, so the
            camera looks ``15 - pitch_deg`` degrees below horizontal (verified
            on rendered frames; ``EnvSpec.camera_tilt_deg`` takes that total).

    Returns:
        A (4, 4) homogeneous transform from the ``camera_link`` frame to the
        Genesis camera frame, including the pitch rotation.
    """
    base = np.array([
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    p = math.radians(pitch_deg)  # positive tilts the view up (see docstring)
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(p), -math.sin(p)],
        [0.0, math.sin(p), math.cos(p)],
    ])
    T = np.eye(4)
    T[:3, :3] = base @ rx
    return T


def _track_extent(track):
    """Compute the centroid and bounding extent of a track's centerline.

    Used to place bird's-eye cameras so a whole track variant fits in frame.

    Args:
        track: A Track whose ``center`` centerline points are inspected.

    Returns:
        A pair ``(center_xy, max_extent)`` where ``center_xy`` is the mean
        centerline position and ``max_extent`` is the larger of the two
        centerline bounding-box side lengths.
    """
    c = track.center.mean(dim=0)
    extent = (track.center.max(dim=0).values - track.center.min(dim=0).values).max()
    return c, extent


# per-pixel channel-sum departure from the background that reads as a car
_FLEET_CAR_THRESHOLD = 28


def _compose_fleet(frames: np.ndarray) -> np.ndarray:
    """Paste every env's car onto one shared empty-track background.

    The median across envs IS the empty track, since each car sits elsewhere.

    Args:
        frames: An ``(N, H, W, 3)`` uint8 batch, one env drawn per frame.

    Returns:
        An ``(H, W, 3)`` uint8 image of the track carrying every env's car.
    """
    frames = np.ascontiguousarray(frames)
    background = np.median(frames, axis=0).astype(np.uint8)
    out = background.copy()
    delta = np.abs(frames.astype(np.int16) - background).sum(-1)   # (N, H, W)
    for i in range(len(frames)):
        mask = delta[i] > _FLEET_CAR_THRESHOLD
        out[mask] = frames[i][mask]
    return out


def make_renderer(vision_cfg: dict) -> Renderer:
    """Select and instantiate the rendering strategy from the env config.

    ``vision`` off returns :class:`NullRenderer`; else Nyx or default Madrona.

    Args:
        vision_cfg: Env config; ``vision`` gates whether any camera renderer is
            built, and ``vision_renderer`` (``"batch"`` default, ``"nyx"``, or
            ``"rasterizer"`` for the CPU per-env path) picks the vision backend.

    Returns:
        The renderer strategy matching the config: :class:`NullRenderer`,
        :class:`NyxRenderer`, :class:`RasterizerObsRenderer`, or
        :class:`MadronaRenderer`.

    Raises:
        ValueError: If ``look`` is set for a renderer other than Madrona (the
            looks are fitted to Madrona's shading), or names no known look.
    """
    if not vision_cfg["vision"]:
        return NullRenderer()
    renderer = vision_cfg.get("vision_renderer", "batch")
    if vision_cfg.get("look") is not None:
        get_look(vision_cfg["look"], vision_cfg.get("background_color"))
        if renderer in ("nyx", "rasterizer"):
            raise ValueError(f"vision.look={vision_cfg['look']!r} applies to the Madrona "
                             f"renderer only; vision_renderer={renderer!r}")
    if renderer == "nyx":
        return NyxRenderer()
    if renderer == "rasterizer":
        return RasterizerObsRenderer()
    return MadronaRenderer()


class Renderer:
    """Base rendering strategy: no camera observation, optional debug view.

    Defines the strategy interface the env drives across its lifecycle.

    Attributes:
        has_camera: Whether this strategy produces camera observations.
        merge_fixed_links: Whether the scene may merge fixed links.
        env_separate_rigid: Whether the scene draws each env's rigid bodies in
            isolation, so a camera shared across envs renders one car per frame.
        spec_cam: The shared bird's-eye spectator debug camera, or None.
    """

    has_camera: bool = False
    merge_fixed_links: bool = True
    env_separate_rigid: bool = False
    _scene_batch_renderer: bool = False
    _spectator_debug: bool = False

    def scene_renderer(self):
        """Return the Genesis scene renderer this strategy requires.

        Returns:
            A Madrona ``BatchRenderer`` (rasterizer-backed) when this strategy
            needs batched camera observations, otherwise a plain
            ``Rasterizer``.
        """
        return (gs.renderers.BatchRenderer(use_rasterizer=True)
                if self._scene_batch_renderer else gs.renderers.Rasterizer())

    # ---------------------------------------------------------- build lifecycle
    def build(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Add cameras / lights / sensors to the scene before it is built.

        Sets up the shared spectator camera, then delegates to :meth:`_build`.

        Args:
            env: The env being built; its ``scene`` and ``track`` are used to
                place the spectator camera.
            vision_cfg: Env config; ``spectator`` enables the debug camera and
                ``spectator_res`` sets its resolution.
        """
        self.spec_cam = None
        if vision_cfg.get("spectator", False):
            # high-res bird's-eye view (rasterizer, true colors, all cars in one
            # image). With a BatchRenderer active it must be a debug camera to
            # stay off the batch pipeline (Madrona sets _spectator_debug=True).
            c, extent = _track_extent(env.track.tracks[0])
            c = c.cpu().numpy()
            sw, sh = vision_cfg.get("spectator_res", (1280, 960))
            self.spec_cam = env.scene.add_camera(
                res=(sw, sh),
                pos=(float(c[0]), float(c[1]), float(extent) * 1.1),
                lookat=(float(c[0]), float(c[1]), 0.0),
                up=(0.0, 1.0, 0.0), fov=60, GUI=False, debug=self._spectator_debug)
        self._build(env, vision_cfg)

    def _build(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Add the strategy's observation camera / sensors and top-down camera.

        Subclass hook run by :meth:`build`; the base adds nothing (no vision).

        Args:
            env: The env being built; its ``scene`` receives the cameras or
                sensors.
            vision_cfg: Env config supplying resolution, FOV, and top-down
                options.
        """

    def finalize(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Finish setup after the scene is built.

        Post-build hook for attaching cameras, posing, and appearance state.

        Args:
            env: The built env, providing the car links and device.
            vision_cfg: Env config supplying pose, appearance, and observation
                parameters.
        """

    # ------------------------------------------------- per-step / per-episode
    def render(self, env: DeepRacerEnv) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Produce the per-step camera images for this strategy.

        Args:
            env: The env whose current frame is rendered.

        Returns:
            A pair ``(full_image, obs_image)``, each an ``(N, 3, H, W)`` tensor
            (the full-resolution render and the policy-resolution observation),
            or ``(None, None)`` for a no-vision strategy.
        """
        return None, None

    def resample_appearance(self, env_ids: torch.Tensor) -> None:
        """Redraw the per-episode world-color remap for the given envs.

        No-op on the base strategy; only vision renderers carry a color remap.

        Args:
            env_ids: Indices of the envs whose color palettes are resampled
                (typically the envs resetting this step).
        """

    def resample_lens(
        self,
        env_ids: torch.Tensor,
        *,
        f_vals: torch.Tensor | None = None,
        k1_vals: torch.Tensor | None = None,
    ) -> None:
        """Redraw per-episode car-lens parameters for the given envs (no-op base)."""

    def randomize_mount(self, env: DeepRacerEnv, env_ids: torch.Tensor) -> None:
        """Jitter the camera mount per episode for the given envs.

        No-op except on the Madrona strategy, which owns an attached camera.

        Args:
            env: The env owning the camera being jittered.
            env_ids: Indices of the envs whose camera mounts are re-randomized.
        """

    def randomize_fov(self, env: DeepRacerEnv, env_ids: torch.Tensor,
                      generator: torch.Generator | None = None) -> None:
        """Redraw the per-env vertical FOV (no-op without a camera).

        Args:
            env: The env owning the camera.
            env_ids: Indices of the envs whose FOV is redrawn.
            generator: Optional CPU generator for the draw.
        """

    def rewind_rng(self, seed: int | None) -> None:
        """Rewind or detach renderer-owned CRN RNG streams (no-op without camera)."""

    # ------------------------------------------------------------- debug views
    def topdown(self, env: DeepRacerEnv) -> torch.Tensor:
        """Render the per-env top-down (bird's-eye) view.

        Args:
            env: The env to render from above.

        Returns:
            An ``(N, H, W, 3)`` batch of top-down RGB frames.

        Raises:
            NotImplementedError: Always, on the base strategy; the top-down
                view requires a vision renderer.
        """
        raise NotImplementedError("top-down view requires a vision renderer")

    def spectator(self, env: DeepRacerEnv) -> np.ndarray:
        """Render the single high-res spectator (bird's-eye) debug frame.

        Batched (env-isolated) frames are recomposed into one fleet image.

        Args:
            env: The env to render (unused directly; the spectator camera is
                already positioned over the track).

        Returns:
            An ``(H, W, 3)`` RGB image of the whole track with all cars.

        Raises:
            AssertionError: If the spectator camera was not enabled via
                ``cfg['spectator']`` during :meth:`build`.
        """
        assert self.spec_cam is not None, "spectator camera not enabled (cfg['spectator'])"
        rgb = np.asarray(self.spec_cam.render(rgb=True)[0])
        if rgb.ndim == 4:                      # batched camera: one car per frame
            return _compose_fleet(rgb)
        return rgb.reshape(rgb.shape[-3:])


class NullRenderer(Renderer):
    """Feature / no-vision strategy: state observations only, no camera.

    Used when ``vision`` is off; inherits the base strategy unchanged.
    """


class _CameraRenderer(Renderer):
    """Shared base for the vision strategies.

    Shares the world-color remap, pixel noise, and downscaling to policy res.

    Attributes:
        has_camera: Whether this strategy produces camera observations.
        rg_swap: Whether to swap the red/green channels of the raw frame.
        world_color_s: Strength of the per-episode world-color remap.
        policy_res: Resolution of the observation handed to the policy.
        color_mat: Per-env color-remap linear transform.
        color_bias: Per-env color-remap additive bias.
        fov_deg: Per-env vertical FOV in degrees under FOV DR, else None.
    """

    #: Nominal lens dict (ADR 0013); None = the plain pinhole path.
    _car_lens: dict | None = None

    has_camera = True

    def finalize(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Cache render parameters and initialize per-env color-remap state.

        Reads render settings and allocates the per-env color transform.

        Args:
            env: The built env, providing ``num_envs`` and ``device``.
            vision_cfg: Env config; reads ``madrona_rg_swap``, ``appearance``
                (``world_color`` strength), ``policy_res``, ``camera_res``, and
                ``pixel_noise``.
        """
        self.rg_swap = bool(vision_cfg.get("madrona_rg_swap", False))
        self._device = env.device
        appearance = vision_cfg.get("appearance") or {}
        self.world_color_s = float(appearance.get("world_color", 0.0))
        self.policy_res = vision_cfg.get("policy_res") or vision_cfg["camera_res"]
        self._camera_res = vision_cfg["camera_res"]
        self._pixel_noise = float(vision_cfg.get("pixel_noise", 0.0))
        self._world_color_gen: torch.Generator | None = None
        self._pixel_noise_gen: torch.Generator | None = None
        if self.world_color_s > 0:
            # per-env, EPISODE-static color remap (resampled each reset): each
            # agent sees the same world through its own random palette
            n = env.num_envs
            self.color_mat = torch.eye(3, device=env.device).repeat(n, 1, 1)
            self.color_bias = torch.zeros(n, 1, 3, device=env.device)
        # per-env FOV DR (catalog camera_fov_range): the batch renderer takes
        # ONE fov for every env, so each env's narrower view is emulated by a
        # centre crop-zoom of the frame rendered at camera_fov. Drawn once per
        # run, like the mount jitter; None (off) leaves render() untouched.
        self._render_fov = float(vision_cfg["camera_fov"])
        self.fov_deg = None
        self._zoom = None
        self._fov_gen = None
        if vision_cfg.get("camera_fov_range"):
            self.randomize_fov(env, torch.arange(env.num_envs, device=env.device))

        # real-car fisheye lens remap (ADR 0013): None = plain pinhole path
        self._car_lens = vision_cfg.get("car_lens")
        self._lens_f: torch.Tensor | None = None
        self._lens_k1: torch.Tensor | None = None
        self._lens_grid: torch.Tensor | None = None
        self._lens_f_range: tuple[float, float] | None = None
        self._lens_k1_range: tuple[float, float] | None = None
        self._lens_gen: torch.Generator | None = None
        if self._car_lens is not None:
            if vision_cfg.get("camera_fov_range"):
                raise ValueError(
                    "car_lens cannot be combined with camera_fov_range (crop zoom)"
                )
            aug = getattr(env, "image_aug", None) or {}
            if aug.get("crop") or aug.get("distortion"):
                raise ValueError(
                    "car_lens cannot be combined with image_aug crop or distortion"
                )
            f_nom = float(self._car_lens["f"])
            k1_nom = float(self._car_lens["k1"])
            if f_nom <= 0.0 or k1_nom > 0.0:
                raise ValueError(
                    f"car_lens requires f > 0 and k1 <= 0; got f={f_nom}, k1={k1_nom}"
                )
            self._lens_nom_f = f_nom
            self._lens_nom_k1 = k1_nom
            raw_f = vision_cfg.get("car_lens_f_range")
            raw_k1 = vision_cfg.get("car_lens_k1_range")
            self._lens_f_range = (
                (float(raw_f[0]), float(raw_f[1])) if raw_f is not None else None
            )
            self._lens_k1_range = (
                (float(raw_k1[0]), float(raw_k1[1])) if raw_k1 is not None else None
            )
            f_min = min(f_nom, self._lens_f_range[0]) if self._lens_f_range else f_nom
            k1_min = min(k1_nom, self._lens_k1_range[0]) if self._lens_k1_range else k1_nom
            cw, ch = self._camera_res
            pw, ph = self.policy_res
            req_fov = min_render_fov_deg(f_min, k1_min, aspect=float(pw) / float(ph))
            if self._render_fov < req_fov:
                raise ValueError(
                    f"car_lens (f_min={f_min:.1f}, k1_min={k1_min:.3f}) needs "
                    f"camera_fov >= {req_fov:.2f} deg; got {self._render_fov}"
                )
            n = env.num_envs
            self._lens_f = torch.full((n,), f_nom, device=env.device)
            self._lens_k1 = torch.full((n,), k1_nom, device=env.device)
            if self._lens_f_range is None and self._lens_k1_range is None:
                # fixed lens: precompute ONE shared grid for the whole run
                self._lens_grid = build_lens_grid(
                    (ch, cw), (ph, pw), self._render_fov, f_nom, k1_nom,
                    device=env.device, dtype=torch.float32,
                )
            else:
                work_h, work_w = work_hw_for((ch, cw), (ph, pw))
                nom_grid = build_lens_grid(
                    (ch, cw), (ph, pw), self._render_fov, f_nom, k1_nom,
                    device=env.device, dtype=torch.float32,
                )
                self._lens_grid = nom_grid.expand(n, work_h, work_w, 2).clone()

    def randomize_fov(self, env: DeepRacerEnv, env_ids: torch.Tensor,
                      generator: torch.Generator | None = None) -> None:
        """Redraw the per-env vertical FOV of ``env_ids`` from ``camera_fov_range``.

        Args:
            env: The env owning the camera; ``cfg['vision']['camera_fov_range']``
                is the ``(lo, hi)`` range in degrees (falsy = no-op).
            env_ids: Indices of the envs whose FOV is redrawn.
            generator: CPU generator for the draw; defaults to the renderer's
                own, seeded from ``cfg['sim']['seed']`` (never the global RNG).

        Raises:
            ValueError: If the range is not ``0 < lo <= hi <= camera_fov`` (a
                crop cannot widen the rendered view).
        """
        fov_range = env.cfg["vision"].get("camera_fov_range")
        if not fov_range:
            return
        lo, hi = float(fov_range[0]), float(fov_range[1])
        if not 0.0 < lo <= hi <= self._render_fov:
            raise ValueError(
                f"camera_fov_range {(lo, hi)} must satisfy 0 < lo <= hi <= "
                f"camera_fov={self._render_fov}: the view is a crop of the render")
        if generator is None:
            if self._fov_gen is None:
                seed = int(env.cfg["sim"].get("seed", 0)) + _FOV_SEED_OFFSET
                self._fov_gen = torch.Generator().manual_seed(seed)
            generator = self._fov_gen
        if self._zoom is None:
            n = env.num_envs
            self.fov_deg = torch.full((n,), self._render_fov, device=env.device)
            self._zoom = torch.ones(n, device=env.device)
        fov = sample_fov_deg(len(env_ids), lo, hi, generator=generator).to(env.device)
        self.fov_deg[env_ids] = fov
        self._zoom[env_ids] = fov_zoom(fov, self._render_fov).to(env.device)

    # ------------------------------------------- shared camera plumbing
    # MadronaRenderer and RasterizerObsRenderer both drive a Genesis camera
    # attached to the car's camera_link; these helpers carry the wiring they
    # share. NyxRenderer never calls them — its sensors are set up in _build.
    def _add_topdown_camera(self, env: DeepRacerEnv, res: tuple[int, int]) -> None:
        """Add the per-env bird's-eye top-down camera (``topdown_camera``).

        One batched camera over the home track of each env's variant; Part O
        tiling means each variant's mesh lives on its own world tile, so the
        bird's-eye centers follow the tile offsets (zero when tiling is off).

        Args:
            env: The env being built; its ``track`` frames the camera.
            res: Camera resolution ``(W, H)`` from ``camera_res``.
        """
        centers, heights = [], []
        for t in env.track.tracks:
            c, extent = _track_extent(t)
            centers.append(c)
            heights.append(extent * 1.2)
        ev = env.track.variant_idx
        self._top_center = (torch.stack(centers)
                            + env.track.variant_offset)[ev]  # (N, 2)
        self._top_height = torch.stack(heights)[ev]          # (N,)
        c0 = centers[0].cpu().numpy()
        self.top_cam = env.scene.add_camera(
            res=res, pos=(float(c0[0]), float(c0[1]), float(heights[0])),
            lookat=(float(c0[0]), float(c0[1]), 0.0),
            up=(0.0, 1.0, 0.0), fov=60, GUI=False)

    def _attach_car_camera(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Mount the obs camera on ``camera_link`` and pose the top-down cam.

        Args:
            env: The built env, providing the car link and ``num_envs``.
            vision_cfg: Env config; ``camera_pitch_deg`` sets the mount pitch.
        """
        self.cam_offset_T = camera_offset_T(vision_cfg.get("camera_pitch_deg", 0.0))
        self.cam.attach(env.car.get_link("camera_link"), self.cam_offset_T)
        if self.top_cam is not None:
            pos = torch.cat([self._top_center, self._top_height[:, None]], dim=1)
            lookat = torch.cat([self._top_center,
                                torch.zeros(env.num_envs, 1, device=env.device)], dim=1)
            up = torch.tensor([[0.0, 1.0, 0.0]], device=env.device).expand(env.num_envs, 3)
            self.top_cam.set_pose(pos=pos, lookat=lookat, up=up)

    def _jitter_attached_mount(self, env: DeepRacerEnv, env_ids: torch.Tensor) -> None:
        """Redraw the per-env attach offset of the car camera (mount DR).

        A batched Genesis camera carries one attach-offset matrix per env, so
        the same jitter path serves the Madrona and rasterizer strategies.

        Args:
            env: The env owning the attached camera; ``cfg['rand']`` supplies
                ``camera_pitch_jitter_deg``, ``camera_pos_jitter_m`` and
                ``camera_mount_height_m``.
            env_ids: Indices of the envs whose camera mounts are redrawn.
        """
        cfg = env.cfg["rand"]
        jitter_deg = cfg.get("camera_pitch_jitter_deg", 0.0)
        jitter_pos = cfg.get("camera_pos_jitter_m", 0.0)
        height_lo, height_hi = cfg.get("camera_mount_height_m", (0.0, 0.0))
        if jitter_deg <= 0 and jitter_pos <= 0 and height_lo == 0.0 and height_hi == 0.0:
            return
        cam = self.cam
        base = torch.as_tensor(self.cam_offset_T, dtype=torch.float32, device=env.device)
        if cam._attached_offset_T.dim() == 2:
            cam._attached_offset_T = base.expand(env.num_envs, 4, 4).clone()
        T = sample_mount_transforms(self.cam_offset_T, jitter_deg, jitter_pos,
                                    len(env_ids), env.device)
        if height_lo != 0.0 or height_hi != 0.0:
            T[:, 2, 3] += sample_mount_height(height_lo, height_hi, len(env_ids), env.device)
        cam._attached_offset_T[env_ids] = T

    def _acquire_rgb(self, env: DeepRacerEnv) -> torch.Tensor:
        """Grab the raw camera frame from the backend for this step.

        Subclass hook: Madrona renders its camera, Nyx reads its sensor.

        Args:
            env: The env whose current camera frame is captured.

        Returns:
            An ``(N, H, W, 3)`` uint8 tensor of RGB pixels on device.

        Raises:
            NotImplementedError: Always, on this shared base; subclasses must
                override.
        """
        raise NotImplementedError

    def rewind_rng(self, seed: int | None) -> None:
        """Rewind or detach renderer-side CRN RNG streams."""
        if seed is None:
            self._world_color_gen = None
            self._pixel_noise_gen = None
            self._lens_gen = None
            return
        from ..crn import eval_stream_seed

        dev = torch.device(self._device)
        self._world_color_gen = torch.Generator(device=dev).manual_seed(
            eval_stream_seed(seed, "world_color")
        )
        self._pixel_noise_gen = torch.Generator(device=dev).manual_seed(
            eval_stream_seed(seed, "pixel_noise")
        )
        self._lens_gen = torch.Generator(device=dev).manual_seed(
            eval_stream_seed(seed, "car_lens")
        )

    def render(self, env: DeepRacerEnv) -> tuple[torch.Tensor, torch.Tensor]:
        """Acquire and post-process the per-step camera images.

        Applies the color remap, the per-env FOV crop-zoom (FOV DR), optional
        pixel noise, and policy downscaling.

        Args:
            env: The env whose current frame is rendered.

        Returns:
            A pair ``(full_image, obs_image)``: the full-resolution
            ``(N, 3, H, W)`` render and the ``(N, 3, ph, pw)`` policy
            observation (identical when render and policy resolutions match).
        """
        rgb = self._acquire_rgb(env)                          # (N, H, W, 3) uint8
        imgf = rgb.float().div_(255.0)
        if self.world_color_s > 0:
            # color remap in native NHWC: (N, H*W, 3) is a free view here, and
            # the tall-skinny batched GEMM is ~10x cheaper than any NCHW form
            n, h, w, c = imgf.shape
            imgf = ((imgf.view(n, h * w, c) @ self.color_mat.transpose(1, 2)
                     + self.color_bias).clamp_(0.0, 1.0).view(n, h, w, c))
        img = imgf.permute(0, 3, 1, 2)
        if self._car_lens is not None:
            pw, ph = self.policy_res
            img = apply_car_lens(
                img,
                self._render_fov,
                self._lens_f,
                self._lens_k1,
                out_hw=(ph, pw),
                grid=self._lens_grid,
            )
            img = add_pixel_noise(
                img,
                self._pixel_noise,
                generator=getattr(self, "_pixel_noise_gen", None),
            )
            return img, img
        if self._zoom is not None:
            # per-env FOV DR: the narrower pinhole view is the centre crop
            img = apply_fov_zoom(img, self._zoom)
        img = add_pixel_noise(
            img, self._pixel_noise, generator=getattr(self, "_pixel_noise_gen", None)
        )
        if tuple(self.policy_res) != tuple(self._camera_res):
            # rendering above the policy's resolution (demo videos); the policy
            # still receives a downscaled frame
            pw, ph = self.policy_res
            obs = torch.nn.functional.interpolate(img, size=(ph, pw), mode="area")
        else:
            obs = img
        return img, obs

    def resample_appearance(self, env_ids: torch.Tensor) -> None:
        """Draw a fresh per-env world-color remap for the given envs.

        Composes hue rotation, sat/val scaling, mixing, and bias per env.

        Args:
            env_ids: Indices of the envs whose color palettes are redrawn
                (typically the envs resetting this step).
        """
        if self.world_color_s <= 0:
            return
        mat, bias = sample_world_color(
            len(env_ids),
            self.world_color_s,
            self._device,
            generator=getattr(self, "_world_color_gen", None),
        )
        self.color_mat[env_ids] = mat
        self.color_bias[env_ids] = bias

    def resample_lens(
        self,
        env_ids: torch.Tensor,
        *,
        f_vals: torch.Tensor | None = None,
        k1_vals: torch.Tensor | None = None,
    ) -> None:
        """Redraw per-episode car-lens parameters and update only ``env_ids`` rows.

        Args:
            env_ids: Indices of the envs resetting this step.
            f_vals: Optional CRN-supplied focal lengths for ``env_ids``.
            k1_vals: Optional CRN-supplied ``k1`` values for ``env_ids``.
        """
        if self._car_lens is None or (
            self._lens_f_range is None and self._lens_k1_range is None
        ):
            return
        m = len(env_ids)
        if m == 0:
            return
        dev = self._device
        gen = getattr(self, "_lens_gen", None)
        kw = {"device": dev} if gen is None else {"device": dev, "generator": gen}
        if f_vals is not None:
            f_new = f_vals.to(device=dev, dtype=torch.float32)
        elif self._lens_f_range is not None:
            lo, hi = self._lens_f_range
            f_new = lo + (hi - lo) * torch.rand(m, **kw)
        else:
            f_new = torch.full((m,), self._lens_nom_f, device=dev)
        if k1_vals is not None:
            k1_new = k1_vals.to(device=dev, dtype=torch.float32)
        elif self._lens_k1_range is not None:
            lo, hi = self._lens_k1_range
            k1_new = lo + (hi - lo) * torch.rand(m, **kw)
        else:
            k1_new = torch.full((m,), self._lens_nom_k1, device=dev)

        self._lens_f[env_ids] = f_new
        self._lens_k1[env_ids] = k1_new
        cw, ch = self._camera_res
        pw, ph = self.policy_res
        self._lens_grid[env_ids] = build_lens_grid(
            (ch, cw), (ph, pw), self._render_fov, f_new, k1_new,
            device=dev, dtype=torch.float32,
        )


class MadronaRenderer(_CameraRenderer):
    """Madrona batch-renderer camera obs with camera-mount randomization.

    Uses the ``BatchRenderer`` and jitters the attached camera's mount.

    Attributes:
        merge_fixed_links: Whether the scene may merge fixed links.
        cam: The car-attached observation camera.
        top_cam: The per-env top-down camera, or None.
        cam_offset_T: The base mount transform from camera_link to the camera.
    """

    merge_fixed_links = True
    _scene_batch_renderer = True
    _spectator_debug = True
    #: the opt-in look (envs/look.py) applied to every frame, or None
    _look: dict | None = None

    def _build(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Add the directional light, observation camera, and top-down camera.

        Adds the light, the FOV-set obs camera, and an optional top-down camera.

        Args:
            env: The env being built; its ``scene`` and ``track`` receive the
                light and cameras.
            vision_cfg: Env config; reads ``light_intensity``, ``look``,
                ``camera_res`` (W, H), ``camera_fov``, and ``topdown_camera``.
                A ``look`` sets the light intensity itself (``light_intensity``
                is then not read).
        """
        self._look = get_look(vision_cfg.get("look"), vision_cfg.get("background_color"))
        intensity = (self._look["light_intensity"] if self._look is not None
                     else float(vision_cfg.get("light_intensity", 6.0)))
        env.scene.add_light(pos=(0.0, 0.0, 10.0), dir=LIGHT_DIR,
                            directional=True, castshadow=False,
                            intensity=intensity)
        res = vision_cfg["camera_res"]  # (W, H)
        self.cam = env.scene.add_camera(res=res, fov=vision_cfg["camera_fov"], GUI=False)
        self.top_cam = None
        if vision_cfg.get("topdown_camera", False):
            self._add_topdown_camera(env, res)

    def finalize(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Attach the observation camera to the car and pose the top-down cam.

        Runs shared setup, mounts the obs camera, and poses the top-down cam.

        Args:
            env: The built env, providing the car link, ``num_envs``, and
                ``device``.
            vision_cfg: Env config; reads ``camera_pitch_deg`` (plus everything
                the base :meth:`_CameraRenderer.finalize` consumes).
        """
        super().finalize(env, vision_cfg)
        self._attach_car_camera(env, vision_cfg)

    def _acquire_rgb(self, env: DeepRacerEnv) -> torch.Tensor:
        """Move the attached camera into place and render the batched frame.

        Applies the optional ``madrona_rg_swap`` channel-order correction, then
        the opt-in look (``vision.look``), before any DR touches the frame.

        Args:
            env: The env whose current frame is captured.

        Returns:
            An ``(N, H, W, 3)`` uint8 CUDA tensor of RGB pixels.
        """
        self.cam.move_to_attach()
        # force_render: Genesis otherwise renders once per physics step, and a
        # respawn moves the car without stepping, so the new episode would open
        # on the old one's last frame. After a step the cache is empty anyway,
        # so only the re-render after a respawn costs anything.
        rgb = self.cam.render(rgb=True, force_render=True)[0]    # (N, H, W, 3) uint8 cuda
        if self.rg_swap:
            rgb = rgb[..., [1, 0, 2]]
        if self._look is not None:
            rgb = apply_look(rgb, self._look)
        return rgb

    def randomize_mount(self, env: DeepRacerEnv, env_ids: torch.Tensor) -> None:
        """Re-randomize the camera mount pitch and position for the given envs.

        Perturbs the camera-offset transform by uniform pitch/position jitter
        and the mount-height knob.

        Args:
            env: The env owning the attached camera; ``cfg['rand']`` supplies
                ``camera_pitch_jitter_deg``, ``camera_pos_jitter_m`` and
                ``camera_mount_height_m``.
            env_ids: Indices of the envs whose camera mounts are re-randomized.
        """
        self._jitter_attached_mount(env, env_ids)

    def topdown(self, env: DeepRacerEnv) -> torch.Tensor:
        """Render the per-env top-down view from the batch top-down camera.

        Applies the optional channel swap and look, as on the obs camera.

        Args:
            env: The env to render from above.

        Returns:
            An ``(N, H, W, 3)`` batch of top-down RGB frames.

        Raises:
            AssertionError: If the top-down camera was not enabled via
                ``topdown_camera``.
        """
        assert self.top_cam is not None
        rgb = self.top_cam.render(rgb=True)[0]
        rgb = rgb[..., [1, 0, 2]] if self.rg_swap else rgb
        return apply_look(rgb, self._look) if self._look is not None else rgb


class RasterizerObsRenderer(_CameraRenderer):
    """CPU rasterizer camera obs — the backend=='cpu' vision path (M.2).

    ONE batched ``Rasterizer`` camera; slower than Madrona, so a no-GPU path.

    Attributes:
        merge_fixed_links: Whether the scene may merge fixed links.
        env_separate_rigid: Whether the scene draws each env's rigid bodies in
            isolation, so a camera shared across envs renders one car per frame.
        cam: The car-attached observation camera, batched across envs.
        top_cam: The batched top-down camera, or None.
        cam_offset_T: The base mount transform from camera_link to the camera.
    """

    # Madrona and Nyx are GPU-only, so the CPU backend renders the policy camera
    # with the same Rasterizer that already backs the spectator/top-down debug
    # views, reusing _CameraRenderer's device-agnostic post-processing verbatim.
    # randomize_mount IS supported: a batched camera carries a per-env attach
    # offset, the same mechanism Madrona uses. Image-space DR applies too.
    merge_fixed_links = True
    _scene_batch_renderer = False    # plain Rasterizer, not a BatchRenderer
    _spectator_debug = False         # no batch pipeline, so no debug camera needed
    # render each env's rigid bodies in isolation: one batched camera instead of
    # one per env (a single render call), and no foreign car in frame. This is
    # the CPU-path answer to Madrona's Part O spatial tiling.
    env_separate_rigid = True

    def _build(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Add the batched observation camera and the optional top-down camera.

        Args:
            env: The env being built; its ``scene`` receives the cameras.
            vision_cfg: Env config; reads ``camera_res`` (W, H), ``camera_fov``,
                and ``topdown_camera``.
        """
        # the plain Rasterizer does not support add_light (BatchRenderer-only);
        # it lights the scene from the ambient light + background in gs.Scene's
        # VisOptions, exactly like the spectator / top-down views already do.
        res = vision_cfg["camera_res"]  # (W, H)
        fov = vision_cfg["camera_fov"]
        # no env_idx: with env_separate_rigid the camera is batched, so one
        # render() call yields every env's frame and each sees only its own car.
        self.cam = env.scene.add_camera(res=res, fov=fov, GUI=False)
        self.top_cam = None
        if vision_cfg.get("topdown_camera", False):
            self._add_topdown_camera(env, res)

    def finalize(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Attach the batched camera to the cars' ``camera_link``.

        Args:
            env: The built env, providing the car link, ``num_envs``, and
                ``device``.
            vision_cfg: Env config; reads ``camera_pitch_deg`` (plus everything
                the base :meth:`_CameraRenderer.finalize` consumes).
        """
        super().finalize(env, vision_cfg)
        self._attach_car_camera(env, vision_cfg)

    def randomize_mount(self, env: DeepRacerEnv, env_ids: torch.Tensor) -> None:
        """Re-randomize the camera mount pitch and position for the given envs.

        A batched camera still carries a per-env attach offset, so mount jitter
        works here exactly as it does on the Madrona path.

        Args:
            env: The env owning the attached camera; ``cfg['rand']`` supplies
                ``camera_pitch_jitter_deg``, ``camera_pos_jitter_m`` and
                ``camera_mount_height_m``.
            env_ids: Indices of the envs whose camera mounts are re-randomized.
        """
        self._jitter_attached_mount(env, env_ids)

    def _acquire_rgb(self, env: DeepRacerEnv) -> torch.Tensor:
        """Move the batched camera into place and render every env's frame.

        Args:
            env: The env whose current frame is captured.

        Returns:
            An ``(N, H, W, 3)`` uint8 tensor of RGB pixels on ``env.device``.
        """
        self.cam.move_to_attach()
        # force_render: see MadronaRenderer; here the camera pose is always
        # current, but the car body would still be drawn where it was.
        return self._as_batch(self.cam.render(rgb=True, force_render=True)[0], env)

    def topdown(self, env: DeepRacerEnv) -> torch.Tensor:
        """Render the per-env top-down view from the batched rasterizer camera.

        Args:
            env: The env to render from above.

        Returns:
            An ``(N, H, W, 3)`` batch of top-down RGB frames.

        Raises:
            AssertionError: If the top-down camera was not enabled via
                ``topdown_camera``.
        """
        assert self.top_cam is not None
        return self._as_batch(self.top_cam.render(rgb=True)[0], env)

    @staticmethod
    def _as_batch(rgb: np.ndarray, env: DeepRacerEnv) -> torch.Tensor:
        """Normalize a rasterizer frame to an ``(N, H, W, 3)`` device tensor.

        Args:
            rgb: The raw ``(H, W, 3)`` or ``(N, H, W, 3)`` frame off the camera.
            env: The env supplying the target ``device``.

        Returns:
            An ``(N, H, W, 3)`` uint8 tensor of RGB pixels on ``env.device``.
        """
        # the rasterizer hands back a vertically-flipped view (negative stride),
        # which torch cannot wrap, so make the array contiguous first
        rgb = np.ascontiguousarray(np.asarray(rgb))
        if rgb.ndim == 3:                      # single env: add the batch axis
            rgb = rgb[None]
        return torch.as_tensor(rgb, device=env.device)


class NyxRenderer(_CameraRenderer):
    """Nyx path-tracer sensor obs with true texture colors.

    Uses Nyx forward-path-tracer sensors instead of the batch renderer.

    Attributes:
        merge_fixed_links: Whether the scene may merge fixed links.
        nyx_cam: The car-attached Nyx observation sensor.
        nyx_top: The bird's-eye top-down Nyx sensor, or None.
    """

    merge_fixed_links = False   # the Nyx exporter refuses merged fixed links
    _scene_batch_renderer = False
    _spectator_debug = False

    def _build(self, env: DeepRacerEnv, vision_cfg: dict) -> None:
        """Add the Nyx observation sensor and optional top-down sensor.

        Adds the obs sensor and an optional bird's-eye top-down sensor.

        Args:
            env: The env being built; its ``scene``, ``car``, and ``track``
                supply the mount link and framing.
            vision_cfg: Env config; reads ``nyx_light_intensity``, ``nyx_mode``,
                ``camera_res``, ``nyx_spp``, ``camera_fov``,
                ``camera_pitch_deg``, and ``topdown_camera``.
        """
        import gs_nyx.nyx_py_renderer as npr
        import gs_nyx.nyx_py_sdk as nps
        from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions

        sun = {"type": "directional", "dir": (0.4, 0.3, -1.0), "color": (1.0, 1.0, 1.0),
               "intensity": float(vision_cfg.get("nyx_light_intensity", 3.0)), "shadow": False}
        mode = getattr(npr.ERenderMode, vision_cfg.get("nyx_mode", "Forward"))
        res = vision_cfg["camera_res"]
        # denoise/AA off: their temporal history smears moving objects across
        # frames — bad for RL observations and for validation diffs
        common = dict(spp=int(vision_cfg.get("nyx_spp", 4)), render_mode=mode, lights=[sun],
                      denoise=False, anti_aliasing=nps.EAntiAliasing.Off)
        # Part P.1: per-env HDRI sky DR. Nyx registers the sensor's env_maps
        # into the scene at build (indices 0..N-1) and selects env-map i for env
        # i via set_env_map(env_index) in its render loop — so one texture-less
        # EnvironmentMapAsset per env is a cheap per-env-fixed sky (baked at
        # build; not per-episode). Attach to the OBS sensor only so the indices
        # line up 1:1 with the Genesis env index.
        env_maps = self._build_env_maps(env, vision_cfg, nps)
        # same link->camera mount transform as the Madrona path (looks along -z
        # of offset_T; camera_pitch_deg tilts the view UP from the 15 deg-down
        # link, see camera_offset_T); sensors ignore pos/euler offset
        self.nyx_cam = env.scene.add_sensor(NyxCameraOptions(
            res=res, fov=vision_cfg["camera_fov"],
            entity_idx=env.car.idx,
            link_idx_local=env.car.get_link("camera_link").idx_local,
            offset_T=camera_offset_T(vision_cfg.get("camera_pitch_deg", 0.0)),
            env_maps=env_maps, **common))
        self.nyx_top = None
        if vision_cfg.get("topdown_camera", False):
            c, extent = _track_extent(env.track.tracks[0])
            c = c.cpu().numpy()
            self.nyx_top = env.scene.add_sensor(NyxCameraOptions(
                res=res, fov=60,
                pos=(float(c[0]), float(c[1]), float(extent) * 1.2),
                lookat=(float(c[0]), float(c[1]), 0.0), up=(0.0, 1.0, 0.0),
                **common))

    def _acquire_rgb(self, env: DeepRacerEnv) -> torch.Tensor:
        """Read the current RGB frame from the Nyx observation sensor.

        Args:
            env: The env whose current frame is captured.

        Returns:
            An ``(N, H, W, 3)`` uint8 CUDA tensor of RGB pixels (alpha dropped).
        """
        # A respawn moves the car without stepping, and sensors have no
        # force_render: expire the frame the way Genesis's own sensor reset
        # does, and refresh the mesh poses, which are cached per step too.
        env.scene.visualizer.update_visual_states(force_render=True)
        self.nyx_cam._shared_metadata.last_render_timestep = -1
        return self.nyx_cam.read().rgb[..., :3]                  # (N, H, W, 3) uint8 cuda

    def topdown(self, env: DeepRacerEnv) -> torch.Tensor:
        """Read the per-env top-down view from the Nyx top-down sensor.

        Args:
            env: The env to render from above (unused directly; the sensor is
                already positioned).

        Returns:
            An ``(N, H, W, 3)`` batch of top-down RGB frames (alpha dropped).

        Raises:
            AssertionError: If the top-down sensor was not enabled via
                ``topdown_camera``.
        """
        assert self.nyx_top is not None
        return self.nyx_top.read().rgb[..., :3]

    @staticmethod
    def _build_env_maps(env: DeepRacerEnv, vision_cfg: dict, nps):
        """Sample one per-env environment map (tint + exposure) for Nyx (P.1).

        Args:
            env: The env being built (supplies ``num_envs`` and ``device``).
            vision_cfg: Env config; ``env_map`` gives ``{"tint": (lo, hi),
                "multiplier": (lo, hi)}`` ranges (either key optional).
            nps: The ``gs_nyx.nyx_py_sdk`` module (passed in to keep the Nyx
                import at the single site in :meth:`_build`).

        Returns:
            A tuple of ``num_envs`` ``EnvironmentMapAsset`` (empty when the
            ``env_map`` knob is off), one texture-less uniform-radiance sky per
            env, indexable 1:1 by Genesis env index.
        """
        cfg = vision_cfg.get("env_map") or {}
        if not cfg:
            return ()
        kw = {}
        if cfg.get("tint"):
            kw["tint_range"] = tuple(cfg["tint"])
        if cfg.get("multiplier"):
            kw["mult_range"] = tuple(cfg["multiplier"])
        tint, mult = sample_env_map(env.num_envs, device=env.device, **kw)
        tint, mult = tint.tolist(), mult.tolist()
        # Background DR route A (2026-11-16): a fraction of envs get a textured
        # sky env-map (a random BG-20k photo as a LongLat map) instead of a
        # uniform sky. Baked at build, per-env-fixed; selection draws from the
        # global torch seed so it is reproducible under DR_DETERMINISTIC. Off
        # when texture/background_dir are absent (today's behaviour unchanged).
        # UNVERIFIED / BLOCKED: EnvironmentMapAsset.texture segfaults on a bare
        # asset in this gs_nyx build (even a nonexistent path crashes the native
        # setter); it likely needs a bound Nyx context. Validate on a clean-GPU
        # Nyx render before enabling texture>0. Default-off keeps this inert.
        tex_p = float(cfg.get("texture", 0.0) or 0.0)
        bg_dir = cfg.get("background_dir")
        bg_paths = []
        if tex_p > 0.0 and bg_dir:
            bg_paths = sorted(glob.glob(os.path.join(bg_dir, "*.jpg"))
                              + glob.glob(os.path.join(bg_dir, "*.jpeg"))
                              + glob.glob(os.path.join(bg_dir, "*.png")))
        use_tex = (torch.rand(env.num_envs, device=env.device) < tex_p
                   if bg_paths else None)
        tex_idx = (torch.randint(0, len(bg_paths), (env.num_envs,), device=env.device)
                   if bg_paths else None)
        maps = []
        for i in range(env.num_envs):
            m = nps.EnvironmentMapAsset()
            m.tint = nps.float3(*tint[i])
            m.multiplier = float(mult[i])
            if bg_paths and bool(use_tex[i]):
                m.texture = bg_paths[int(tex_idx[i])]
                m.layout = nps.EEnvMapLayout.LongLat
            maps.append(m)
        return tuple(maps)
