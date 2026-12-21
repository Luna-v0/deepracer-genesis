"""Temporal camera DR: observation latency + frame drop (Part P.2).

Unlike the per-frame effects in :mod:`~deepracer_genesis.randomization.image_aug`,
latency is *stateful* — the frame a policy sees this step depends on earlier
frames — so it lives in a small object the env advances once per step, not in the
stateless ``apply_image_aug`` pipeline.

Motivation (from the sim2real DR study): a real DeepRacer camera adds a
1-2 frame pipeline delay and occasionally repeats a stale frame, and for a 4 m/s
car that latency is likely the single largest untreated sim2real gap. The sim
renders with zero delay, so we inject it here.
"""

from __future__ import annotations

import math

import torch


class FrameLatency:
    """Per-env camera latency and frame-drop, advanced once per control step.

    Emits the frame from ``latency`` steps ago (0 = current), then with
    probability ``drop`` repeats the previously emitted frame (a dropped or
    stale sensor read). Reset-aware: :meth:`reset` clears an env's history so a
    respawned car starts from its fresh frame with no cross-episode bleed.

    The frame history is sized lazily on the first :meth:`advance` call, so the
    image resolution need not be known at construction.

    Attributes:
        latency: Number of steps a frame is delayed before the policy sees it.
        drop: Per-env probability of repeating the previous emitted frame.
    """

    def __init__(self, num_envs: int, latency: int, drop: float,
                 device: torch.device | str,
                 generator: torch.Generator | None = None) -> None:
        """Configure the buffer.

        Args:
            num_envs: Number of parallel envs (rows of the frame batch).
            latency: Delay in control steps (``0`` disables the delay).
            drop: Frame-drop probability in ``[0, 1]`` (``0`` disables drops).
            device: Torch device the frames live on.
            generator: Optional dedicated generator (None uses the global RNG).
        """
        self.num_envs = int(num_envs)
        self.latency = max(0, int(latency))
        self.drop = float(drop)
        self._device = torch.device(device)
        self._gen: torch.Generator | None = generator
        self._initialized = False
        self._hist: torch.Tensor | None = None   # (N, latency, C, H, W)
        self._last: torch.Tensor | None = None    # (N, C, H, W) last emitted
        # rows to re-seed (freshly reset envs) on the next advance
        self._reinit = torch.ones(self.num_envs, dtype=torch.bool, device=device)

    def rewind(self, seed: int | None = None) -> None:
        """Rewind or detach the frame-drop generator and clear frame history.

        Args:
            seed: Seed for a dedicated generator, or None to use the global RNG.
        """
        if seed is None:
            self._gen = None
        else:
            if self._gen is None:
                self._gen = torch.Generator(device=self._device)
            self._gen.manual_seed(int(seed))
        self._initialized = False
        self._hist = None
        self._last = None
        self._reinit.fill_(True)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Mark ``env_ids`` to be re-seeded from their next frame.

        Args:
            env_ids: Indices of envs that were just respawned.
        """
        if len(env_ids) > 0:
            self._reinit[env_ids] = True

    def advance(self, frame: torch.Tensor) -> torch.Tensor:
        """Push ``frame`` and return the (possibly delayed/dropped) obs frame.

        Args:
            frame: Current rendered frames ``(N, C, H, W)``.

        Returns:
            The frame the policy should observe this step, same shape as
            ``frame``.
        """
        if not self._initialized:
            # lazily size to the frame; seed every row with the current frame so
            # the first `latency` steps show a real image, not black
            self._initialized = True
            if self.latency > 0:
                self._hist = frame.unsqueeze(1).repeat(1, self.latency, 1, 1, 1).clone()
            self._last = frame.clone()
            self._reinit[:] = False
            return frame if self.latency == 0 else self._delay(frame)

        # re-seed freshly reset rows so no stale pre-reset frame leaks through
        if self._reinit.any():
            rows = self._reinit
            if self._hist is not None:
                self._hist[rows] = frame[rows].unsqueeze(1)
            self._last[rows] = frame[rows]
            self._reinit[:] = False

        out = self._delay(frame) if self.latency > 0 else frame
        if self.drop > 0:
            draw = (
                torch.rand(self.num_envs, device=frame.device)
                if self._gen is None
                else torch.rand(self.num_envs, device=frame.device, generator=self._gen)
            )
            keep_prev = draw < self.drop
            out = torch.where(keep_prev[:, None, None, None], self._last, out)
        self._last = out.clone()
        return out

    def reseed(self, env_ids: torch.Tensor, frame: torch.Tensor) -> None:
        """Restart ``env_ids`` from ``frame`` without advancing any other env.

        A respawned env then observes ``frame`` until ``latency`` steps pass.

        Args:
            env_ids: Indices of envs that were just respawned.
            frame: Current rendered frames ``(N, C, H, W)``.
        """
        if len(env_ids) == 0:
            return
        if not self._initialized:
            self.advance(frame)        # no history yet: seeds every row
            return
        if self._hist is not None:
            self._hist[env_ids] = frame[env_ids].unsqueeze(1)
        self._last[env_ids] = frame[env_ids]
        self._reinit[env_ids] = False

    def _delay(self, frame: torch.Tensor) -> torch.Tensor:
        """Ring-buffer step: emit the oldest frame, push the newest."""
        out = self._hist[:, -1].clone()
        self._hist = torch.cat([frame.unsqueeze(1), self._hist[:, :-1]], dim=1)
        return out


class CameraStall:
    """Per-env multi-second camera-stall events, advanced once per control step.

    Models the stream stalls measured on the car (CPU-saturated inference
    node; 2026-10-16: >= 1 s pauses in 8 of 10 runs, 3-13 s into driving.
    The drive watchdog cut every stall at 1.0 s, so lengths beyond 1 s are
    unknown and the default 1.0-1.5 s range is a choice; see
    docs/reference/calibration.md#camera-stalls): with probability
    ``p_per_s`` per second, an idle env starts a
    stall of duration ``d ~ U(dur_lo, dur_hi)`` seconds, during which the
    observation FREEZES — the exact frame at stall onset is repeated every
    step (so a frame stack fully fills with it once the stall outlasts the
    stack depth) — while the caller keeps stepping and deciding on the stale
    frame, exactly the inference-NODE behaviour. This differs from the car's
    ``e2e_drive`` fallback script, which holds the last command then zeroes
    it after 0.5 s (a watchdog on the DRIVE side, not an observation effect;
    not modelled here).

    Independent of :class:`FrameLatency`: a stall may start while a small
    per-step latency/drop is also active; apply this AFTER ``FrameLatency``
    so the frozen frame is the one the policy would otherwise have seen.

    Attributes:
        num_envs: Number of parallel envs.
        p_per_s: Probability per second that an idle env starts a stall.
        dur_lo: Lower bound of the stall-duration draw, in seconds.
        dur_hi: Upper bound of the stall-duration draw, in seconds.
        dt: Control step in seconds (the probability/duration resolution).
    """

    def __init__(self, num_envs: int, p_per_s: float, dur_lo: float,
                dur_hi: float, dt: float, device: torch.device | str,
                generator: torch.Generator | None = None) -> None:
        """Configure the buffer.

        Args:
            num_envs: Number of parallel envs (rows of the frame batch).
            p_per_s: Stall probability per second (``0`` disables it).
            dur_lo: Lower bound of the stall duration, in seconds.
            dur_hi: Upper bound of the stall duration, in seconds.
            dt: Control step in seconds.
            device: Torch device the frames and state live on.
            generator: Optional dedicated generator (None uses the global RNG).

        Raises:
            ValueError: If ``p_per_s`` is negative or ``dur_hi < dur_lo``.
        """
        if p_per_s < 0:
            raise ValueError(f"camera_stall_p must be >= 0; got {p_per_s}")
        if dur_hi < dur_lo:
            raise ValueError(
                f"camera_stall_dur must satisfy lo <= hi; got {(dur_lo, dur_hi)}")
        self.num_envs = int(num_envs)
        self.p_per_s = float(p_per_s)
        self.dur_lo = float(dur_lo)
        self.dur_hi = float(dur_hi)
        self.dt = float(dt)
        self._device = torch.device(device)
        self._gen: torch.Generator | None = generator
        # per-step probability of STARTING a stall, from the per-second rate
        self._p_step = 1.0 - math.exp(-self.p_per_s * self.dt)
        self._remaining = torch.zeros(self.num_envs, device=device)
        self._active = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self._frozen: torch.Tensor | None = None   # (N, C, H, W) frame held during a stall

    def rewind(self, seed: int | None = None) -> None:
        """Rewind or detach the stall generator and clear active stalls.

        Args:
            seed: Seed for a dedicated generator, or None to use the global RNG.
        """
        if seed is None:
            self._gen = None
        else:
            if self._gen is None:
                self._gen = torch.Generator(device=self._device)
            self._gen.manual_seed(int(seed))
        self._remaining.zero_()
        self._active.zero_()
        self._frozen = None

    def reset(self, env_ids: torch.Tensor) -> None:
        """End any in-progress stall for the given (respawned) envs.

        Args:
            env_ids: Indices of envs that were just respawned.
        """
        if len(env_ids) == 0:
            return
        self._remaining[env_ids] = 0.0
        self._active[env_ids] = False

    def reseed(self, env_ids: torch.Tensor, frame: torch.Tensor) -> None:
        """Clear any stall state for respawned envs so they see ``frame`` fresh.

        Args:
            env_ids: Indices of envs that were just respawned.
            frame: Current rendered frames ``(N, C, H, W)`` (unused beyond
                sizing the frozen-frame buffer on the very first call).
        """
        if len(env_ids) == 0:
            return
        if self._frozen is None:
            self._frozen = frame.clone()
        self.reset(env_ids)

    def advance(self, frame: torch.Tensor) -> torch.Tensor:
        """Possibly start a stall, then return the frame the policy observes.

        Args:
            frame: Current (post-latency) frames ``(N, C, H, W)``.

        Returns:
            ``frame`` for envs not stalled; the frozen onset frame, repeated,
            for envs mid-stall.
        """
        n = self.num_envs
        if self._frozen is None:
            self._frozen = frame.clone()
        pre_active = self._active.clone()   # stalled BEFORE this step's draw
        idle = ~pre_active
        if self._p_step > 0 and idle.any():
            coin = (
                torch.rand(n, device=frame.device)
                if self._gen is None
                else torch.rand(n, device=frame.device, generator=self._gen)
            )
            start = idle & (coin < self._p_step)
            if start.any():
                u = (
                    torch.rand(n, device=frame.device)
                    if self._gen is None
                    else torch.rand(n, device=frame.device, generator=self._gen)
                )
                dur = self.dur_lo + (self.dur_hi - self.dur_lo) * u
                self._remaining = torch.where(start, dur, self._remaining)
                self._frozen = torch.where(start[:, None, None, None], frame, self._frozen)
                self._active = self._active | start
        out = torch.where(self._active[:, None, None, None], self._frozen, frame)
        # count this step toward the duration only for envs ALREADY mid-stall
        # (a just-started env claims its full duration starting NOW, so the
        # onset step itself doesn't consume any of it)
        self._remaining = torch.where(pre_active, self._remaining - self.dt,
                                      self._remaining)
        ended = pre_active & (self._remaining <= 0.0)
        if ended.any():
            self._active = self._active & ~ended
            self._remaining = torch.where(ended, torch.zeros_like(self._remaining),
                                          self._remaining)
        return out
