"""Red-scan feature sets: a frozen scan CNN is the range sensor, not a raycast.

Stage C (red-only) of the pseudo-LiDAR front. ``ScanFeatures`` forwards the
frozen G_red ``PerceptionCNN`` on the env's 4-frame camera stack and consumes
its bounded nearest-edge scan — red ``r_hat[X]`` plus the hit flags ``v[X]`` —
as the camera-recoverable channels; the 22 onboard channels are built from the
CNN's own speed/yaw-rate estimates, exactly as ``CNNPerceptionFeatures`` does
for the pose channels. No ground-truth raycast runs at policy time: the CNN
IS the scan sensor, so what the policy trains on is what the car can build.

``ScanKappaFeatures`` is the census arm K1 front: the same scan plus the CNN's
next-corner ``corner_kappa`` channel (head ``shared[5] + red[X] + v[X] +
corner_kappa``). ``ScanKappaHistoryFeatures`` adds a stack of the last
``history`` camera blocks, so a plain MLP sees how the scan is changing without
the encoder having to read more than its 4-frame input.

Checkpoint contract (the Stage A ``experiments/perception_scans`` G_red arm,
and arm ``K1_red_kappa`` for the scan+corner front): head output order
``shared[5] + red[X] + v[X] (+ corner_kappa)``, where ``shared`` is
``(lateral, heading, speed, yaw_rate, beta)`` in the corpus normalization,
``red`` is the bounded range ``r/R`` in ``(0, 1]`` (no-hit rays saturate at 1,
never masked) supervised with MSE, ``v`` is the hit flag supervised with
BCE-with-logits — this front applies the sigmoid, so the actor sees a
probability in ``[0, 1]`` per ray — and ``corner_kappa`` is the next-corner
signed mean curvature divided by ``CURVATURE_NORM`` (MSE).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.envs.features import PerceptionFeatures
from deepracer_genesis.envs.features import _push
from deepracer_genesis.perception.model import load_checkpoint
from deepracer_genesis.physics.limits import CURVATURE_NORM
from deepracer_genesis.physics.limits import MAX_SPEED
from deepracer_genesis.physics.limits import YAW_RATE_NORM

if TYPE_CHECKING:
    from deepracer_genesis.envs.deepracer_env import DeepRacerEnv

__all__ = ["CORNER_KAPPA_CHANNEL", "CURV_AT_CHANNEL", "SCAN_SHARED_CHANNELS",
           "ScanCurvKappaFeatures", "ScanFeatures", "ScanKappaFeatures",
           "ScanKappaHistoryFeatures", "expected_scan_channels",
           "expected_scan_curv_kappa_channels", "expected_scan_kappa_channels",
           "red_scan_targets", "scan_curv_kappa_targets", "scan_kappa_targets"]

#: Shared pose/velocity channels every Stage A scan CNN predicts first.
SCAN_SHARED_CHANNELS: tuple[str, ...] = ("lateral", "heading", "speed",
                                         "yaw_rate", "beta")
#: The scalar channel the scan+corner head appends after ``red`` and ``v``: the
#: next-corner signed mean curvature (``corner_kappa``) the perception target
#: definition carries, normalized by ``CURVATURE_NORM`` and zero beyond 8 m.
CORNER_KAPPA_CHANNEL: str = "corner_kappa"
#: The look-ahead curvature channel name (1 m ahead), as the perception target
#: catalogue spells it. Normalized by ``CURVATURE_NORM`` like ``corner_kappa``.
CURV_AT_CHANNEL: str = "curv@1.0m"
#: Index of the shared speed channel (normalized by MAX_SPEED).
_SPEED_INDEX: int = SCAN_SHARED_CHANNELS.index("speed")
#: Index of the shared yaw-rate channel (normalized by YAW_RATE_NORM).
_YAW_RATE_INDEX: int = SCAN_SHARED_CHANNELS.index("yaw_rate")


def expected_scan_channels(x: int) -> tuple[str, ...]:
    """Return the G_red-style head channel names for ``x`` rays.

    Args:
        x: Rays per scan.

    Returns:
        Shared five, then ``red[0..x-1]``, then ``v[0..x-1]``.
    """
    return (tuple(SCAN_SHARED_CHANNELS)
            + tuple(f"red[{i}]" for i in range(x))
            + tuple(f"v[{i}]" for i in range(x)))


def red_scan_targets(y: torch.Tensor, x: int = 16) -> torch.Tensor:
    """Map a frozen scan CNN's head output to the consumed red-only block.

    Args:
        y: ``(N, 5 + 2x)`` head output: shared channels, red ``r_hat[x]``,
            then ``v[x]`` as BCE logits.
        x: Rays per scan.

    Returns:
        ``(N, 2x)``: red ``r_hat`` verbatim (the MSE-trained bounded range),
        then ``sigmoid(v)`` — the per-ray hit probability.
    """
    n_shared = len(SCAN_SHARED_CHANNELS)
    red = y[:, n_shared:n_shared + x]
    v = torch.sigmoid(y[:, n_shared + x:n_shared + 2 * x])
    return torch.cat([red, v], dim=1)


def expected_scan_kappa_channels(x: int) -> tuple[str, ...]:
    """Return the scan+corner head channel names for ``x`` rays.

    Args:
        x: Rays per scan.

    Returns:
        Shared five, ``red[0..x-1]``, ``v[0..x-1]``, then ``corner_kappa``.
    """
    return expected_scan_channels(x) + (CORNER_KAPPA_CHANNEL,)


def expected_scan_curv_kappa_channels(x: int) -> tuple[str, ...]:
    """Return the scan+curvature+corner head channel names for ``x`` rays.

    Args:
        x: Rays per scan.

    Returns:
        Shared five, ``red[0..x-1]``, ``v[0..x-1]``, ``curv@1.0m``, then
        ``corner_kappa`` — the 39-channel head of the adaptive-speed front.
    """
    return expected_scan_channels(x) + (CURV_AT_CHANNEL, CORNER_KAPPA_CHANNEL)


def scan_curv_kappa_targets(y: torch.Tensor, x: int = 16) -> torch.Tensor:
    """Map a scan+curvature+corner CNN's head output to the consumed block.

    Args:
        y: ``(N, 5 + 2x + 2)`` head output: shared channels, red ``r_hat[x]``,
            ``v[x]`` as BCE logits, ``curv@1.0m / CURVATURE_NORM``, then
            ``corner_kappa / CURVATURE_NORM``.
        x: Rays per scan.

    Returns:
        ``(N, 2x + 2)``: red ``r_hat``, ``sigmoid(v)``, then the two curvature
        channels verbatim (already normalized by ``CURVATURE_NORM``).
    """
    block = red_scan_targets(y, x)
    base = len(SCAN_SHARED_CHANNELS) + 2 * x
    curv = y[:, base:base + 1]
    kappa = y[:, base + 1:base + 2]
    return torch.cat([block, curv, kappa], dim=1)


def scan_kappa_targets(y: torch.Tensor, x: int = 16) -> torch.Tensor:
    """Map a scan+corner CNN's head output to the consumed camera block.

    Args:
        y: ``(N, 5 + 2x + 1)`` head output: shared channels, red ``r_hat[x]``,
            ``v[x]`` as BCE logits, then ``corner_kappa / CURVATURE_NORM``.
        x: Rays per scan.

    Returns:
        ``(N, 2x + 1)``: red ``r_hat``, ``sigmoid(v)``, then the next-corner
        curvature channel verbatim (already normalized by
        :data:`~deepracer_genesis.physics.limits.CURVATURE_NORM`).
    """
    block = red_scan_targets(y, x)
    kappa = y[:, len(SCAN_SHARED_CHANNELS) + 2 * x:
              len(SCAN_SHARED_CHANNELS) + 2 * x + 1]
    return torch.cat([block, kappa], dim=1)


class ScanFeatures(PerceptionFeatures):
    """PerceptionFeatures whose camera channels are a frozen CNN's red scan.

    The actor observes ``red r_hat[X] + sigmoid(v)[X]`` followed by the 22
    onboard channels (prev_actions 2x2, speed_err 2, steer_err 8, yaw_err 8),
    which follow the CNN's estimated speed and yaw rate — never the sim's true
    state. Widths: ``2X + 22`` (54 at X=16).

    Attributes:
        net: The frozen scan CNN, in eval mode with grads disabled.
        device: Device the CNN runs on.
        x: Rays per scan.
        r_max: Green radius R in metres the checkpoint recorded, or None.
    """

    def __init__(self, env: DeepRacerEnv, params: dict) -> None:
        """Load the frozen scan CNN and check it against the env's camera.

        Args:
            env: The env this feature set is attached to.
            params: Requires ``checkpoint`` (path to the G_red-style payload);
                optional ``X`` (rays per scan, default 16) and ``cnn_device``.

        Raises:
            ValueError: If the env has no camera, ``checkpoint`` is missing,
                the checkpoint's input width is not ``3 * frame_stack``, its
                frame interval disagrees with the env's, its head is not
                ``shared[5] + red[X] + v[X]``, or its recorded channel names
                disagree with that layout.
        """
        super().__init__(env, params)
        self.x = int(params.get("X", 16))
        self._attach(env, params, expected_scan_channels(self.x))

    def _attach(self, env: DeepRacerEnv, params: dict,
                channels: tuple[str, ...]) -> None:
        """Load and validate the frozen scan CNN against a channel contract.

        Args:
            env: The env this feature set is attached to.
            params: Requires ``checkpoint``; optional ``cnn_device``.
            channels: The full head channel contract (shared five first) the
                checkpoint must honour; its length is the expected width.

        Raises:
            ValueError: If the env has no camera, ``checkpoint`` is missing,
                the checkpoint's input width is not ``3 * frame_stack``, its
                frame interval disagrees with the env's, its head width or
                recorded channel names disagree with ``channels``.
        """
        if not getattr(env, "vision", False):
            raise ValueError(
                f"{type(self).__name__} needs a camera env (CameraEnvironment);"
                " got a feature-only env, which renders no frames for the CNN "
                "to read")
        checkpoint = params.get("checkpoint")
        if checkpoint is None:
            raise ValueError(
                f"{type(self).__name__} requires params['checkpoint'] — the path"
                " to the trained scan CNN. There is deliberately no default: a"
                " missing or stale checkpoint would silently change what is"
                " measured.")
        self.device = (torch.device(params["cnn_device"]) if "cnn_device" in params
                       else env.device)
        payload = torch.load(Path(checkpoint), map_location="cpu",
                             weights_only=True)
        net = load_checkpoint(payload, map_location=str(self.device))
        in_channels = net.arch["in_channels"]
        frame_stack = int(env.cfg["vision"].get("frame_stack", 1) or 1)
        expected = 3 * frame_stack
        if in_channels != expected:
            raise ValueError(
                f"checkpoint {checkpoint} reads {in_channels} channels but this "
                f"env stacks {frame_stack} frames ({expected} channels). "
                "Retrain the CNN or set frame_stack to match.")
        # A checkpoint that recorded its stack spacing must match the env's
        # (ADR 0005); one without the field predates it and cannot be checked.
        trained = getattr(net, "frame_interval_s", None)
        dt = getattr(env, "dt", None)
        stride = int(env.cfg["vision"].get("frame_stride", 1) or 1)
        if trained is not None and dt is not None \
                and abs(trained - float(dt) * stride) > 1e-6:
            raise ValueError(
                f"checkpoint {checkpoint} was trained on frames {trained:g} s "
                f"apart but this env stacks frames {float(dt) * stride:g} s "
                "apart; set frame_interval_s to match or retrain the CNN.")
        n_expected = len(channels)
        n_targets = int(net.arch["n_targets"])
        if n_targets != n_expected:
            raise ValueError(
                f"checkpoint {checkpoint} predicts {n_targets} channels but "
                f"{type(self).__name__} consumes {n_expected} "
                f"(shared[5] + {n_expected - len(SCAN_SHARED_CHANNELS)} more; "
                f"X={self.x}); point it at an arm trained for this front")
        recorded = payload.get("channels")
        if recorded is not None and tuple(recorded) != channels:
            raise ValueError(
                f"checkpoint {checkpoint} records channels {tuple(recorded)}; "
                f"expected {channels}")
        self.r_max = payload.get("r_max")
        self.net = net.to(self.device)
        for p in self.net.parameters():
            p.requires_grad_(False)

    # ---- static shape info -------------------------------------------
    @staticmethod
    def _counts(params: dict) -> tuple[int, int, int, int]:
        """Return (consumed CNN channels, k_prev, k_speed, k_steer)."""
        x = int(params.get("X", 16))
        return (2 * x, int(params.get("k_prev", 2)),
                int(params.get("k_speed", 2)), int(params.get("k_steer", 8)))

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        """Return the human-readable channel layout for the recipe ``params``."""
        x = int(params.get("X", 16))
        _, k_prev, k_speed, k_steer = cls._counts(params)
        return (f"red scan[{x}]: r_hat = nearest-edge range/R, {x} rays "
                f"body-fixed ±30°, no-hit saturated at 1 | hit flag[{x}]: "
                f"sigmoid(v logit) | policy-only: prev_action[{k_prev}x2], "
                f"speed_error[{k_speed}], steer_response_error[{k_steer}], "
                f"yaw_error[{k_steer}]")

    # ---- per-step ------------------------------------------------------
    def _scan_block(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward the frozen CNN and split its head into the consumed block.

        Returns:
            ``(targets, speed_mps, yaw_rate_radps)``: the camera-recoverable
            channels this front consumes, plus the CNN's own speed and yaw-rate
            estimates in physical units (what the error channels are built from).

        Raises:
            RuntimeError: If the env exposes no camera stack.
        """
        stack = self.env.camera_stack
        if stack is None:
            raise RuntimeError(
                "camera_stack is None: the env stopped stacking frames after "
                "this feature set was built")
        with torch.inference_mode():
            y = self.net(stack.to(self.device))
        # .float() copies out of inference mode, so the error-channel math and
        # the history buffers never see an inference tensor.
        y = y.to(self.env.device).float()
        speed = y[:, _SPEED_INDEX] * MAX_SPEED
        yaw_rate = y[:, _YAW_RATE_INDEX] * YAW_RATE_NORM
        return self._consume(y), speed, yaw_rate

    def _consume(self, y: torch.Tensor) -> torch.Tensor:
        """Return the channels this front consumes from a head output.

        Args:
            y: ``(N, 5 + 2X)`` head output.

        Returns:
            ``(N, 2X)``: red ``r_hat`` then ``sigmoid(v)``.
        """
        return red_scan_targets(y, self.x)

    def compute(self) -> torch.Tensor:
        """Forward the frozen CNN on the camera stack and assemble the vector.

        Returns:
            The ``(N, 2X + 22)`` feature tensor: red ``r_hat[X]``, hit flags
            ``sigmoid(v)[X]``, then the onboard channels built from the CNN's
            estimated speed and yaw rate.
        """
        targets, speed, yaw_rate = self._scan_block()
        return self._with_errors(targets, speed, yaw_rate)


class ScanKappaFeatures(ScanFeatures):
    """Scan front plus the CNN's next-corner curvature channel.

    The head is ``shared[5] + red[X] + v[X] + corner_kappa`` (38 channels at
    X=16, the census arm ``K1``): the red scan is the best-learned sensor block
    and ``corner_kappa`` is the only anticipatory channel that is both
    marginal-learnable and error-tolerant, so the actor sees an "upcoming
    corner" hint the pose channels structurally lack. Everything else is
    :class:`ScanFeatures`: the 22 onboard channels follow the CNN's own speed
    and yaw-rate estimates, and no privileged state is read at policy time.

    Attributes:
        net: The frozen scan+corner CNN, in eval mode with grads disabled.
        device: Device the CNN runs on.
        x: Rays per scan.
        r_max: Green radius R in metres the checkpoint recorded, or None.
    """

    def __init__(self, env: DeepRacerEnv, params: dict) -> None:
        """Load the frozen scan+corner CNN and check it against the camera.

        Args:
            env: The env this feature set is attached to.
            params: Requires ``checkpoint`` (path to a
                ``shared[5] + red[X] + v[X] + corner_kappa`` payload); optional
                ``X`` (rays per scan, default 16) and ``cnn_device``.

        Raises:
            ValueError: If the env has no camera, ``checkpoint`` is missing or
                is not a scan+corner arm, or its input geometry disagrees with
                the env's camera.
        """
        PerceptionFeatures.__init__(self, env, params)
        self.x = int(params.get("X", 16))
        self._attach(env, params, expected_scan_kappa_channels(self.x))

    # ---- static shape info -------------------------------------------
    @staticmethod
    def _counts(params: dict) -> tuple[int, int, int, int]:
        """Return (consumed CNN channels, k_prev, k_speed, k_steer)."""
        x = int(params.get("X", 16))
        return (2 * x + 1, int(params.get("k_prev", 2)),
                int(params.get("k_speed", 2)), int(params.get("k_steer", 8)))

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        """Return the human-readable channel layout for the recipe ``params``."""
        x = int(params.get("X", 16))
        _, k_prev, k_speed, k_steer = cls._counts(params)
        return (f"red scan[{x}]: r_hat = nearest-edge range/R, {x} rays "
                f"body-fixed ±30°, no-hit saturated at 1 | hit flag[{x}]: "
                f"sigmoid(v logit) | corner_kappa: next-corner signed mean "
                f"curvature/{CURVATURE_NORM} (0 beyond 8 m) | policy-only: "
                f"prev_action[{k_prev}x2], speed_error[{k_speed}], "
                f"steer_response_error[{k_steer}], yaw_error[{k_steer}]")

    def _consume(self, y: torch.Tensor) -> torch.Tensor:
        """Return red ``r_hat``, ``sigmoid(v)`` and ``corner_kappa``.

        Args:
            y: ``(N, 5 + 2X + 1)`` head output.

        Returns:
            ``(N, 2X + 1)`` camera block in that order.
        """
        return scan_kappa_targets(y, self.x)


class ScanKappaHistoryFeatures(ScanKappaFeatures):
    """The scan+corner front with a stack of the last ``history`` scan blocks.

    The frozen encoder reads a 4-frame camera stack (0.28 s), which the census
    measured as less than the 1 s of sight a hairpin needs; this set keeps the
    CNN's own camera-derived block (red, hit flags, corner_kappa) from the last
    ``history`` control steps, so the actor sees how the scan is changing
    (closing rate on the wall, corner approaching) without any new sensor and
    without reading a privileged channel. The stack is newest-first, then the
    22 onboard channels — width ``history * (2X + 1) + 22`` (286 at 8 x 33).

    Attributes:
        history: Control steps of camera-derived context the actor sees.
        _stack: ``(N, history, 2X + 1)`` buffer, newest first.
        _stack_step: Env step each row's stack last rolled at.
    """

    def __init__(self, env: DeepRacerEnv, params: dict) -> None:
        """Load the encoder and allocate the history stack.

        Args:
            env: The env this feature set is attached to.
            params: As :class:`ScanKappaFeatures`, plus ``history`` (control
                steps of context, default 8).

        Raises:
            ValueError: If ``history`` is below 1.
        """
        super().__init__(env, params)
        self.history = int(params.get("history", 8))
        if self.history < 1:
            raise ValueError(f"history must be >= 1, got {self.history}")
        targets = 2 * self.x + 1
        n, dev = env.num_envs, env.device
        self._stack = torch.zeros(n, self.history, targets, device=dev)
        self._stack_step = torch.full((n,), -1, dtype=torch.long, device=dev)

    # ---- static shape info -------------------------------------------
    @staticmethod
    def _counts(params: dict) -> tuple[int, int, int, int]:
        """Return (consumed CNN channels, k_prev, k_speed, k_steer)."""
        x = int(params.get("X", 16))
        return ((2 * x + 1) * int(params.get("history", 8)),
                int(params.get("k_prev", 2)), int(params.get("k_speed", 2)),
                int(params.get("k_steer", 8)))

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        """Return the human-readable channel layout for the recipe ``params``."""
        x = int(params.get("X", 16))
        h = int(params.get("history", 8))
        _, k_prev, k_speed, k_steer = cls._counts(params)
        return (f"camera-block stack[{h} x {2 * x + 1}]: red r_hat, "
                f"hit flags, corner_kappa, newest first "
                f"(OLDEST = {h} control steps ago) | policy-only: "
                f"prev_action[{k_prev}x2], speed_error[{k_speed}], "
                f"steer_response_error[{k_steer}], yaw_error[{k_steer}]")

    # ---- per-step ------------------------------------------------------
    def _fresh_stack_rows(self) -> torch.Tensor:
        """Return which envs have not rolled their stack at this env step."""
        step = getattr(self.env, "episode_length_buf", None)
        if step is None:            # a bare env without step bookkeeping
            return torch.ones_like(self._stack_step, dtype=torch.bool)
        fresh = step != self._stack_step
        self._stack_step = step.clone()
        return fresh

    def compute(self) -> torch.Tensor:
        """Stack the last ``history`` camera blocks and assemble the vector.

        Returns:
            The ``(N, history * (2X + 1) + 22)`` feature tensor: the camera
            block for this step, then each earlier step newest-first, then the
            22 onboard channels.
        """
        targets, speed, yaw_rate = self._scan_block()
        fresh = self._fresh_stack_rows()
        self._stack = _push(self._stack, targets, fresh)
        flat = self._stack.reshape(self.env.num_envs, -1)
        return self._with_errors(flat, speed, yaw_rate)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Clear the stack and the onboard histories for respawned envs.

        Args:
            env_ids: Env indices that were reset.
        """
        super().reset(env_ids)
        self._stack[env_ids] = 0.0


class ScanCurvKappaFeatures(ScanKappaFeatures):
    """Scan + look-ahead curvature + next-corner curvature, camera-only.

    The head is ``shared[5] + red[X] + v[X] + curv@1.0m + corner_kappa`` (39
    channels at X=16). It is the K1 front (red scan, hit flags, corner_kappa)
    plus the one channel an adaptive speed ceiling needs: the curvature 1 m
    ahead, which the deploy law ``v_cap = sqrt(a_eff / |curv|)`` reads. The
    actor sees ``red[X] + sigmoid(v)[X] + curv@1.0m + corner_kappa`` and then
    the 22 onboard channels — 56 wide at X=16, all of it camera-derived.

    One optional ``params`` entry makes the front the *governed* variant:
    ``governor`` — a ``{a_eff, kappa_floor, v_lo, v_hi}`` block — makes the env
    clamp the policy's commanded speed to
    ``clip(sqrt(a_eff / max(|curv@1.0m|, kappa_floor)), v_lo, v_hi)`` at every
    step, so the ceiling is in the training loop rather than bolted on at
    deploy. The curvature estimate is published on the env in 1/m for that
    governor (and for a reward keyed on ``v*(kappa_hat)``) on every observation.

    Attributes:
        net: The frozen scan+curvature+corner CNN, eval mode, grads disabled.
        device: Device the CNN runs on.
        x: Rays per scan.
        r_max: Green radius R in metres the checkpoint recorded, or None.
        governor: The :class:`~deepracer_genesis.envs.governor.SpeedGovernor`
            this front attached to the env, or None for the ungoverned arm.
    """

    def __init__(self, env: DeepRacerEnv, params: dict) -> None:
        """Load the frozen CNN, check the contract, and attach the governor.

        Args:
            env: The env this feature set is attached to.
            params: Requires ``checkpoint`` (a
                ``shared[5] + red[X] + v[X] + curv@1.0m + corner_kappa``
                payload); optional ``X`` (rays per scan, default 16),
                ``cnn_device`` and ``governor`` (see the class docstring).

        Raises:
            ValueError: If the env has no camera, ``checkpoint`` is missing or
                is not a scan+curvature+corner arm, or its input geometry
                disagrees with the env's camera.
        """
        PerceptionFeatures.__init__(self, env, params)
        self.x = int(params.get("X", 16))
        self._attach(env, params, expected_scan_curv_kappa_channels(self.x))
        from deepracer_genesis.envs.governor import SpeedGovernor

        self.governor = SpeedGovernor.from_params(params.get("governor"))
        env.speed_governor = self.governor
        if getattr(env, "perception_curvature", None) is None:
            env.perception_curvature = torch.zeros(
                env.num_envs, device=env.device)

    # ---- static shape info -------------------------------------------
    @staticmethod
    def _counts(params: dict) -> tuple[int, int, int, int]:
        """Return (consumed CNN channels, k_prev, k_speed, k_steer)."""
        x = int(params.get("X", 16))
        return (2 * x + 2, int(params.get("k_prev", 2)),
                int(params.get("k_speed", 2)), int(params.get("k_steer", 8)))

    @classmethod
    def layout_for(cls, *, lookahead_k: int, params: dict) -> str:
        """Return the human-readable channel layout for the recipe ``params``."""
        x = int(params.get("X", 16))
        _, k_prev, k_speed, k_steer = cls._counts(params)
        return (f"red scan[{x}]: r_hat = nearest-edge range/R, {x} rays "
                f"body-fixed ±30°, no-hit saturated at 1 | hit flag[{x}]: "
                f"sigmoid(v logit) | curv@1.0m/{CURVATURE_NORM} | "
                f"corner_kappa/{CURVATURE_NORM} | policy-only: "
                f"prev_action[{k_prev}x2], speed_error[{k_speed}], "
                f"steer_response_error[{k_steer}], yaw_error[{k_steer}]")

    # ---- per-step ------------------------------------------------------
    def _consume(self, y: torch.Tensor) -> torch.Tensor:
        """Return red ``r_hat``, ``sigmoid(v)``, ``curv@1m`` and ``corner_kappa``.

        Args:
            y: ``(N, 5 + 2X + 2)`` head output.

        Returns:
            ``(N, 2X + 2)`` camera block in that order.
        """
        return scan_curv_kappa_targets(y, self.x)

    def compute(self) -> torch.Tensor:
        """Publish the curvature estimate, then assemble the feature vector.

        The estimate is converted to physical units (1/m) and written to
        ``env.perception_curvature`` before the 22 onboard channels are built,
        so the speed governor and a curvature-targeted reward read exactly the
        number the actor sees.

        Returns:
            The ``(N, 2X + 24)`` feature tensor (56 at X=16).
        """
        targets, speed, yaw_rate = self._scan_block()
        self.env.perception_curvature = (
            targets[:, 2 * self.x].abs() * CURVATURE_NORM).clone()
        return self._with_errors(targets, speed, yaw_rate)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Clear the onboard histories and the published curvature on respawn.

        A respawned env must not be clamped by the previous episode's
        curvature, so its estimate is zeroed for the one step before the new
        observation overwrites it (zero = straight ahead = the upper bound).

        Args:
            env_ids: Env indices that were reset.
        """
        super().reset(env_ids)
        curvature = getattr(self.env, "perception_curvature", None)
        if curvature is not None:
            curvature[env_ids] = 0.0
