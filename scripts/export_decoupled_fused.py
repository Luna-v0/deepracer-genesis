"""Export the decoupled perception + policy chain as one fused ONNX graph.

One graph takes the camera frame stack plus a carried 22-float onboard buffer
and emits the action plus the buffer for the next frame, so the car runs one
session and does no feature math of its own.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
from torch import nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from deepracer_genesis.deploy.onnx import (  # noqa: E402
    action_physical,
    camera_geometry_card,
    spec_from_record,
)
from deepracer_genesis.deploy.perception_onnx import (  # noqa: E402
    ACTOR_INPUT,
    ACTOR_OUTPUT,
    DEFAULT_OPSET,
    PERCEPTION_INPUT,
    build_feature_actor,
    build_perception_cnn,
    export_feature_actor,
    export_perception_cnn,
)
from deepracer_genesis.experiment.spec import (  # noqa: E402
    control_period_s,
    frame_interval_s_of,
    frame_stride,
)
from deepracer_genesis.physics.limits import (  # noqa: E402
    A_LAT_NORM,
    MAX_SPEED,
    MAX_STEER_RAD,
    MIN_SPEED,
    WHEELBASE_M,
    YAW_RATE_NORM,
)

#: the nominal bicycle wheelbase the error channels are normalized against
#: (envs/features.py aliases physics.limits.WHEELBASE_M to this name).
NOMINAL_WHEELBASE = WHEELBASE_M

#: onboard (non-camera) channels the actor consumes after the 7 the perception
#: CNN supplies: prev_action[2 x 2], speed_err[2], steer_err[8], yaw_err[8].
ONBOARD_FEATURES = 22

#: the deployed actor's trained width: 7 perception + 22 onboard channels.
OBS_DIM = 7 + ONBOARD_FEATURES

#: the fused graph keeps both stages' published names verbatim: the perception
#: CNN's camera input and the actor's state input are its two inputs, and the
#: actor's action plus the carried buffer are its two outputs.
STATE_INPUT = ACTOR_INPUT
ACTION_OUTPUT = ACTOR_OUTPUT
#: the carried buffer for the NEXT frame. It cannot be called "state": ONNX
#: forbids an input and an output sharing a name, and the exporter silently
#: renames the loser (to "state.1"), which would break the node's feed.
CARRIED_OUTPUT = "next_state"

#: max absolute torch-vs-onnxruntime difference tolerated per output. 1e-4 is
#: the repo's documented workstation parity gate (deploy/onnx.py's _verify);
#: the actor's mean is unbounded, so the gate is paired with a relative one.
ATOL = 1e-4

#: max difference tolerated relative to each output's peak magnitude. Two
#: runtime kernel orders differ by ~1e-6 of the output scale here, so 1e-4 is a
#: loose ceiling that only a genuinely wrong graph can hit.
RTOL = 1e-4

DEFAULT_STACK_ORDER = "oldest_first (newest frame = last 3 channels)"
DEFAULT_STACK_PRIMING = "repeat_first_frame (never zeros)"

#: slice boundaries of the 22 carried channels, in the actor's trained order.
SLICE_PREV = (0, 4)          # prev_action[2 x 2]: a[t-1], a[t-2]
SLICE_SPEED = (4, 6)         # speed_error[2]: newest first
SLICE_STEER = (6, 14)        # steer_response_error[8]: newest first
SLICE_YAW = (14, 22)         # yaw_error[8]: newest first


class FusedDecoupled(nn.Module):
    """Camera stack and carried onboard buffer in, action and next buffer out.

    The perception CNN and the MLP actor are the two halves the car runs as
    separate sessions. Between them sits the only recurrence in the pipeline:
    the 22 onboard channels are error terms against the PREVIOUS command plus
    rolling histories, so they cannot be computed from one frame alone. The
    graph therefore computes them itself from a 22-float buffer it also emits,
    which makes the node's whole job "carry 22 floats" instead of "run an
    assembler and hand the result to a second session".

    Attributes:
        perception: The camera-to-features CNN.
        actor: The MLP actor with its observation normalizer already folded in.
        max_steer_rad: Steering cap the error channels are built with.
        min_speed: Lower action-space speed cap, m/s.
        speed_cmd_max_speed: Upper cap ``speed_cmd`` was computed with.
        speed_err_norm: Divisor of the speed-error channel.
    """

    def __init__(self, perception: nn.Module, actor: nn.Module, *,
                 max_steer_rad: float = MAX_STEER_RAD,
                 min_speed: float = MIN_SPEED,
                 speed_cmd_max_speed: float = MAX_SPEED,
                 speed_err_norm: float = MAX_SPEED) -> None:
        """Wrap the two trained halves and the feature-recurrence constants.

        Args:
            perception: Module mapping ``(1, 3k, H, W)`` frames to 7 channels.
            actor: Module mapping ``(1, 29)`` raw features to ``(1, 2)``.
            max_steer_rad: Steering action cap in radians.
            min_speed: Lower speed cap, m/s.
            speed_cmd_max_speed: Upper speed cap the speed error used.
            speed_err_norm: Divisor applied to the speed error.
        """
        super().__init__()
        self.perception = perception
        self.actor = actor
        self.max_steer_rad = float(max_steer_rad)
        self.min_speed = float(min_speed)
        self.speed_cmd_max_speed = float(speed_cmd_max_speed)
        self.speed_err_norm = float(speed_err_norm)

    def _errors(self, perception: torch.Tensor,
                prev_action: torch.Tensor):
        """Return the three error channels for this frame and the previous command.

        Mirrors ``envs/features.py``'s ``_with_errors`` exactly: the estimates
        are the CNN's own speed and yaw rate, and the expected yaw comes from
        the fixed nominal bicycle, not from the real car's geometry.

        Args:
            perception: ``(1, 7)`` normalized perception channels.
            prev_action: ``(1, 2)`` normalized command applied since the frame.

        Returns:
            ``(speed_err, steer_err, yaw_err)``, each ``(1, 1)``.
        """
        v_forward = perception[:, 2] * MAX_SPEED
        yaw_rate = perception[:, 3] * YAW_RATE_NORM
        steer_cmd = prev_action[:, 0] * self.max_steer_rad
        speed_cmd = (self.min_speed
                     + (prev_action[:, 1] + 1.0) * 0.5
                     * (self.speed_cmd_max_speed - self.min_speed))
        yaw_expected = v_forward * torch.tan(steer_cmd) / NOMINAL_WHEELBASE
        a_lat_expected = v_forward * yaw_expected
        a_lat_actual = v_forward * yaw_rate
        speed_err = ((speed_cmd - v_forward) / self.speed_err_norm
                     ).unsqueeze(1)
        steer_err = torch.clamp((a_lat_expected - a_lat_actual) / A_LAT_NORM,
                                -2.0, 2.0).unsqueeze(1)
        yaw_err = torch.clamp((yaw_expected - yaw_rate) / YAW_RATE_NORM,
                              -2.0, 2.0).unsqueeze(1)
        return speed_err, steer_err, yaw_err

    def forward(self, camera: torch.Tensor, state: torch.Tensor):
        """Run one frame stack and the carried buffer to action and next buffer.

        Args:
            camera: ``(1, 3k, H, W)`` float32 frames in ``[0, 1]``.
            state: ``(1, 22)`` carried onboard buffer; zeros at reset.

        Returns:
            ``(action, next_state)``: the raw unbounded Gaussian mean and the
            22-float buffer for the next frame, whose newest action entry is
            this step's clipped command.
        """
        perception = self.perception(camera)
        prev_actions = state[:, SLICE_PREV[0]:SLICE_PREV[1]]
        speed_hist = state[:, SLICE_SPEED[0]:SLICE_SPEED[1]]
        steer_hist = state[:, SLICE_STEER[0]:SLICE_STEER[1]]
        yaw_hist = state[:, SLICE_YAW[0]:SLICE_YAW[1]]

        speed_err, steer_err, yaw_err = self._errors(perception,
                                                     prev_actions[:, 0:2])
        # the actor's 29-vector: perception, then the 22 channels as of now
        obs = torch.cat([perception,
                         prev_actions,
                         speed_err, speed_hist[:, 0:1],
                         steer_err, steer_hist[:, 0:7],
                         yaw_err, yaw_hist[:, 0:7]], dim=1)
        action = self.actor(obs)

        # the buffer for the next frame: same channels, action history rolled
        # forward with THIS step's clipped command (the history holds the
        # applied, clipped action, exactly as the training env stores it)
        command = torch.clamp(action, -1.0, 1.0)
        next_state = torch.cat([command,
                                prev_actions[:, 0:2],
                                speed_err, speed_hist[:, 0:1],
                                steer_err, steer_hist[:, 0:7],
                                yaw_err, yaw_hist[:, 0:7]], dim=1)
        return action, next_state


def build_fused(perception_checkpoint, policy_checkpoint, *,
                obs_dim: int = OBS_DIM,
                hidden_dims=(256, 128, 64),
                activation: str = "elu",
                input_hw=(120, 160),
                record=None,
                max_steer_rad: float = MAX_STEER_RAD,
                min_speed: float = MIN_SPEED,
                speed_cmd_max_speed: float = MAX_SPEED,
                speed_err_norm: float = MAX_SPEED) -> FusedDecoupled:
    """Rebuild both trained halves from their checkpoints as one module.

    Args:
        perception_checkpoint: Path to a ``PerceptionCNN`` state dict.
        policy_checkpoint: Path to the rsl-rl save holding ``actor_state_dict``.
        obs_dim: Actor input width; must be the CNN's target count plus 22.
        hidden_dims: Actor hidden layer widths.
        activation: Actor activation name.
        input_hw: Frame height and width for a bare (arch-less) CNN checkpoint.
        record: Parsed ``eval_record.json`` of the actor run, if available; its
            ``policy.mlp`` block then overrides `hidden_dims`/`activation`.
        max_steer_rad: Steering cap for the error channels.
        min_speed: Lower speed cap for the error channels.
        speed_cmd_max_speed: Upper cap ``speed_cmd`` was computed with.
        speed_err_norm: Divisor of the speed-error channel.

    Returns:
        The fused module in eval mode.

    Raises:
        ValueError: If the CNN's target count and ``obs_dim`` disagree with the
            7 + 22 feature layout the actor was trained on.
    """
    if record:
        mlp = (record.get("spec") or {}).get("policy", {}).get("mlp") or {}
        hidden_dims = tuple(mlp.get("hidden") or hidden_dims)
        activation = mlp.get("activation") or activation

    perception = build_perception_cnn(perception_checkpoint, input_hw=input_hw)
    n_targets = int(perception.arch["n_targets"])
    if n_targets + ONBOARD_FEATURES != obs_dim:
        raise ValueError(
            f"the perception CNN emits {n_targets} channels but the actor takes "
            f"{obs_dim}: the fused graph assumes {n_targets} + "
            f"{ONBOARD_FEATURES} onboard channels, so train/export the actor "
            f"at width {n_targets + ONBOARD_FEATURES} to fuse this pair")

    actor = build_feature_actor(policy_checkpoint, obs_dim=obs_dim,
                                hidden_dims=hidden_dims,
                                activation=activation)
    return FusedDecoupled(perception, actor, max_steer_rad=max_steer_rad,
                          min_speed=min_speed,
                          speed_cmd_max_speed=speed_cmd_max_speed,
                          speed_err_norm=speed_err_norm).eval()


def _feed_shapes(fused: FusedDecoupled):
    """Camera and carried-buffer shapes the fused graph is wired for."""
    arch = fused.perception.arch
    h, w = arch["input_hw"]
    return (1, int(arch["in_channels"]), int(h), int(w)), (1, ONBOARD_FEATURES)


def _stats(got: np.ndarray, ref: np.ndarray) -> dict:
    """Absolute, peak-relative and RMS difference between two float arrays.

    The relative figure is divided by the output's PEAK magnitude, not per
    element: this actor's mean is unbounded and its near-zero entries make a
    per-element ratio meaningless, while the peak ratio answers the question
    that matters — how large is the error next to the signal.

    Args:
        got: The value under test (onnxruntime).
        ref: The reference value (torch, or the two-graph chain).

    Returns:
        ``max_abs``, ``max_rel`` (peak-relative), ``rms`` and ``peak``.
    """
    g = got.astype(np.float64)
    r = ref.astype(np.float64)
    delta = np.abs(g - r)
    peak = float(np.abs(r).max()) if r.size else 0.0
    return {"max_abs": float(delta.max()),
            "max_rel": float(delta.max() / peak) if peak else float(delta.max()),
            "rms": float(np.sqrt((delta ** 2).mean())),
            "peak": peak}


def verify_parity(fused: FusedDecoupled, onnx_path: str, *, draws: int = 16,
                  seed: int = 0, atol: float = ATOL, rtol: float = RTOL) -> dict:
    """Check the fused graph against torch on random inputs.

    Inputs are drawn from a fixed seed so the numbers in the report are
    reproducible: camera frames uniform in ``[0, 1]`` (the trained input range,
    no mean/std) and carried buffers uniform in ``[-1, 1]`` (what the node
    hands over — the action entries are clipped to ``[-1, 1]`` and the error
    channels to ``[-2, 2]``). Each output is compared separately because their
    scales differ.

    Args:
        fused: The torch module the graph was traced from.
        onnx_path: The written fused graph.
        draws: Number of random input draws.
        seed: Seed of the draw generator.
        atol: Largest tolerated absolute difference on either output.
        rtol: Largest tolerated difference relative to the output's peak.

    Returns:
        Per-output ``{max_abs, max_rel, rms, peak}`` for torch-vs-ONNX.

    Raises:
        RuntimeError: If either output exceeds the absolute or relative gate.
    """
    import onnxruntime as ort

    cam_shape, state_shape = _feed_shapes(fused)
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    rng = np.random.RandomState(seed)
    blank = {"max_abs": 0.0, "max_rel": 0.0, "rms": 0.0, "peak": 0.0}
    worst = {"action": dict(blank), "state": dict(blank)}
    for _ in range(draws):
        camera = rng.rand(*cam_shape).astype(np.float32)
        state = rng.uniform(-1.0, 1.0, state_shape).astype(np.float32)
        with torch.no_grad():
            ref_action, ref_state = fused(torch.from_numpy(camera),
                                          torch.from_numpy(state))
        got_action, got_state = session.run(
            [ACTION_OUTPUT, CARRIED_OUTPUT],
            {PERCEPTION_INPUT: camera, STATE_INPUT: state})
        for name, got, ref in (("action", got_action, ref_action.numpy()),
                               ("state", got_state, ref_state.numpy())):
            stats = _stats(got, ref)
            for key, value in stats.items():
                worst[name][key] = max(worst[name][key], value)
            if stats["max_abs"] > atol or stats["max_rel"] > rtol:
                raise RuntimeError(
                    f"fused graph diverges from torch on {name}: max abs "
                    f"{stats['max_abs']:.3e} (gate {atol:.0e}), peak-relative "
                    f"{stats['max_rel']:.3e} (gate {rtol:.0e})")

    return {"draws": draws, "seed": seed, "atol": atol, "rtol": rtol,
            "input_ranges": {PERCEPTION_INPUT: "[0, 1] uniform",
                             STATE_INPUT: "[-1, 1] uniform"},
            "torch_vs_onnx": worst}


def verify_against_chain(fused_path: str, chain_paths, frames,
                         *, atol: float = ATOL) -> dict:
    """Replay frames through the fused graph and through the two-graph chain.

    The chain side runs the REFERENCE feature assembler (``dr_onnx
    .PolicyFeatureState``) and the deployed ``perception.onnx`` + ``actor.onnx``
    in the same order the car runs them, starting from the same zero buffer, so
    this checks the in-graph recurrence — not just the two stages' math. It is
    the check that the carried buffer means what the node will assume it means.

    Args:
        fused_path: The fused ``.onnx``.
        chain_paths: ``(perception.onnx, actor.onnx)`` of the same weights.
        frames: Preprocessed ``(1, 3k, H, W)`` frame stack sequence.
        atol: Largest tolerated absolute difference on the action.

    Returns:
        ``{"frames", "action", "carried_state", "max_command"}`` where the two
        stats blocks compare fused against chain.

    Raises:
        RuntimeError: If the reference assembler is unavailable, or the two
            loops disagree beyond ``atol``.
    """
    import onnxruntime as ort

    _import_dr_onnx()
    try:
        from dr_onnx.policy_features import PolicyFeatureState
    except ImportError as exc:  # pragma: no cover - environment, not logic
        raise RuntimeError(
            "the chain replay needs dr_onnx (the reference feature assembler) "
            f"on sys.path: {exc}") from exc

    providers = ["CPUExecutionProvider"]
    fused = ort.InferenceSession(fused_path, providers=providers)
    perception, actor = (ort.InferenceSession(p, providers=providers)
                         for p in chain_paths)
    assembler = PolicyFeatureState()

    carried = np.zeros((1, ONBOARD_FEATURES), np.float32)
    prev_cmd = np.zeros(2, np.float32)
    fused_actions, chain_actions, fused_buffers, chain_buffers = [], [], [], []
    for stack in frames:
        action, carried = fused.run(
            [ACTION_OUTPUT, CARRIED_OUTPUT],
            {PERCEPTION_INPUT: stack, STATE_INPUT: carried})
        (feat,) = perception.run(None, {PERCEPTION_INPUT: stack})
        state29 = assembler.assemble(feat[0], prev_cmd)
        (chain_action,) = actor.run(None, {STATE_INPUT: state29[None, :]})
        cmd = np.clip(chain_action[0], -1.0, 1.0).astype(np.float32)
        # the buffer the chain's assembler would hand over at t+1: this step's
        # clipped command, then the previous command, then this step's errors
        chain_buffers.append(np.concatenate([cmd, state29[7:9],
                                             state29[11:29]]))
        fused_buffers.append(carried[0])
        prev_cmd = cmd
        fused_actions.append(action[0])
        chain_actions.append(chain_action[0])

    action_stats = _stats(np.asarray(fused_actions), np.asarray(chain_actions))
    state_stats = _stats(np.asarray(fused_buffers),
                         np.asarray(chain_buffers))
    if action_stats["max_abs"] > atol:
        raise RuntimeError(
            f"the fused replay differs from the chain replay by "
            f"{action_stats['max_abs']:.3e} (> {atol:.0e}) over "
            f"{len(frames)} frames: the in-graph recurrence disagrees with the "
            "reference feature assembler")

    return {"frames": len(frames), "action": action_stats,
            "carried_state": state_stats}


def _percentiles(samples_ms) -> dict:
    """Mean, p50 and p95 of a latency sample list, in milliseconds."""
    a = np.asarray(samples_ms, dtype=np.float64)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max()),
            "n": int(a.size)}


def bench_latency(fused_path: str, chain_paths, *, iters: int = 300,
                  warmup: int = 30, seed: int = 0,
                  intra_op_threads: int = 1) -> dict:
    """Time one fused session against the two-session chain on batch 1.

    Both paths are driven with the same preprocessed input and an explicit
    concatenation for the chain, so the difference is the execution split and
    the extra dispatch, not the input preparation. Sessions are pinned to
    ``intra_op_threads`` (1 by default) because the car node's callback is
    single-threaded: a multi-threaded pool measures the host's spare cores,
    not the per-decision cost.

    Args:
        fused_path: The fused ``.onnx``.
        chain_paths: ``(perception.onnx, actor.onnx)`` of the same weights.
        iters: Timed calls per path.
        warmup: Untimed calls per path before timing.
        seed: Seed of the fixed input.
        intra_op_threads: ORT intra-op threads per session.

    Returns:
        ``{"fused", "chain", "perception", "actor", "bytes", "session"}`` with
        per-path percentiles.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(intra_op_threads)
    options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    fused = ort.InferenceSession(fused_path, options, providers=providers)
    perception, actor = (ort.InferenceSession(p, options, providers=providers)
                         for p in chain_paths)

    cam_shape = tuple(int(d) for d in fused.get_inputs()[0].shape)
    rng = np.random.RandomState(seed)
    camera = rng.rand(*cam_shape).astype(np.float32)
    state = rng.uniform(-1.0, 1.0, (1, ONBOARD_FEATURES)).astype(np.float32)
    actor_input = np.zeros((1, OBS_DIM), np.float32)

    def run_fused():
        return fused.run([ACTION_OUTPUT],
                         {PERCEPTION_INPUT: camera, STATE_INPUT: state})[0]

    def run_chain():
        (feat,) = perception.run(None, {PERCEPTION_INPUT: camera})
        return actor.run(None, {STATE_INPUT: np.concatenate([feat, state],
                                                            axis=1)})[0]

    def run_perception():
        return perception.run(None, {PERCEPTION_INPUT: camera})[0]

    def run_actor():
        return actor.run(None, {STATE_INPUT: actor_input})[0]

    timings = {}
    for name, fn in (("fused", run_fused), ("chain", run_chain),
                     ("perception", run_perception), ("actor", run_actor)):
        for _ in range(warmup):
            fn()
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1e3)
        timings[name] = _percentiles(samples)

    return {
        **timings,
        "bytes": {"fused": os.path.getsize(fused_path),
                  "perception": os.path.getsize(chain_paths[0]),
                  "actor": os.path.getsize(chain_paths[1])},
        "session": {"providers": providers,
                    "onnxruntime": ort.__version__,
                    "intra_op_threads": int(intra_op_threads)},
        "iters": iters,
    }


def export_fp16_variant(onnx_path: str, out_path: str, *, iters: int = 300,
                        warmup: int = 30, seed: int = 0,
                        intra_op_threads: int = 1):
    """Convert the fused graph to float16 weights and re-measure it.

    Kept as a cheap side experiment: fp16 halves the bytes but x86 has no fp16
    arithmetic, so onnxruntime may run the converted graph through cast nodes
    and end up slower — the measurement says which. Inputs and outputs stay
    fp32 (``keep_io_types``), so the node's feed shape is unchanged.

    Args:
        onnx_path: The fp32 fused graph.
        out_path: Destination for the converted graph.
        iters: Timed calls.
        warmup: Untimed calls before timing.
        seed: Seed of the fixed input.
        intra_op_threads: ORT intra-op threads.

    Returns:
        ``{"path", "bytes", "parity_vs_fp32", "latency"}``, or
        ``{"skipped": reason}`` when the converter is unavailable.
    """
    import onnx

    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError as exc:
        return {"skipped": f"onnxruntime.transformers.float16 unavailable: {exc}"}

    import onnxruntime as ort

    model = convert_float_to_float16(onnx.load(onnx_path), keep_io_types=True)
    onnx.save(model, out_path)

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(intra_op_threads)
    options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    fp32 = ort.InferenceSession(onnx_path, options, providers=providers)
    fp16 = ort.InferenceSession(out_path, options, providers=providers)

    cam_shape = tuple(int(d) for d in fp32.get_inputs()[0].shape)
    rng = np.random.RandomState(seed)
    camera = rng.rand(*cam_shape).astype(np.float32)
    state = rng.uniform(-1.0, 1.0, (1, ONBOARD_FEATURES)).astype(np.float32)
    feeds = {PERCEPTION_INPUT: camera, STATE_INPUT: state}

    (ref_action,) = fp32.run([ACTION_OUTPUT], feeds)
    (got_action,) = fp16.run([ACTION_OUTPUT], feeds)
    parity = _stats(got_action, ref_action)

    def timed(session):
        """Time one session on the fixed input; returns its percentiles."""
        for _ in range(warmup):
            session.run([ACTION_OUTPUT], feeds)
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            session.run([ACTION_OUTPUT], feeds)
            samples.append((time.perf_counter() - start) * 1e3)
        return _percentiles(samples)

    # fp32 is timed first so cache warmth is shared, not credited to fp16
    latency = {"fp32": timed(fp32), "fp16": timed(fp16)}

    return {"path": os.path.abspath(out_path),
            "bytes": os.path.getsize(out_path),
            "parity_vs_fp32": parity, "latency": latency}


def _camera_card(spec, in_channels: int, h: int, w: int, perception) -> dict:
    """Model-card entry for the fused graph's camera input.

    Uses the exact stack strings dr-onnx's card checker requires, so a loader
    that cross-checks a sibling ``model_card.json`` accepts this graph.
    """
    card = {
        "shape": [1, in_channels, h, w],
        "dtype": "float32",
        "range": "[0, 1] (= uint8 RGB / 255, no mean/std)",
        "layout": "NCHW, RGB",
        "frame_stack": in_channels // 3,
        "stack_order": DEFAULT_STACK_ORDER,
        "stack_priming": DEFAULT_STACK_PRIMING,
        "frame_interval_s": getattr(perception, "frame_interval_s", None),
    }
    if spec is not None:
        period = control_period_s(spec.env)
        interval = frame_interval_s_of(spec.env)
        card.update({"control_dt_s": period, "frame_interval_s": interval,
                     "frame_stride": frame_stride(interval, period),
                     "fov_deg": spec.env.fov,
                     **camera_geometry_card(spec)})
    return card


def _state_card(fused: FusedDecoupled, spec) -> dict:
    """Model-card entry for the fused graph's carried-buffer input/output."""
    card = {
        "shape": [1, ONBOARD_FEATURES],
        "dtype": "float32",
        "layout": "the actor's raw channels 7..28, i.e. prev_action[2 x 2] "
                  "(newest first), speed_error[2], steer_response_error[8], "
                  "yaw_error[8] (newest first)",
        "meaning": "NOT the actor's 29-vector: it is the 22-channel onboard "
                   "recurrence the graph advances. The graph joins its own "
                   "7 perception channels to this buffer to form the 29-vector",
        "at_reset": "zeros, matching the training env's episode reset (no "
                    "action applied yet, no error history)",
        "node_rule": "carry this output into this input on the next frame; "
                     "the newest action entry is already this step's clipped "
                     "command, so the node computes nothing",
        "normalization": "raw; the actor's observation normalizer is baked into "
                         "the graph, so no per-channel scaling is applied here",
        "constants": {
            "max_steering_deg": float(np.degrees(fused.max_steer_rad)),
            "speed_cmd_min_speed_mps": fused.min_speed,
            "speed_cmd_max_speed_mps": fused.speed_cmd_max_speed,
            "speed_err_norm_mps": fused.speed_err_norm,
            "a_lat_norm_mps2": A_LAT_NORM,
            "yaw_rate_norm_rad_s": YAW_RATE_NORM,
            "wheelbase_m": NOMINAL_WHEELBASE,
        },
    }
    if spec is not None:
        card["control_dt_s"] = control_period_s(spec.env)
    return card


def export_fused(perception_checkpoint: str, policy_checkpoint: str,
                 out_dir: str, *, obs_dim: int = OBS_DIM,
                 hidden_dims=(256, 128, 64), activation: str = "elu",
                 input_hw=(120, 160), eval_record: str | None = None,
                 actor_card: str | None = None, max_speed: float | None = None,
                 opset: int = DEFAULT_OPSET, draws: int = 16,
                 bench_iters: int = 300, intra_op_threads: int = 1,
                 fp16: bool = False, replay_frames: int = 0) -> dict:
    """Write the fused graph, its model card, and the parity/latency record.

    Args:
        perception_checkpoint: ``.pt`` with the perception CNN weights.
        policy_checkpoint: ``.pt`` rsl-rl save with the actor weights.
        out_dir: Directory the graph, card and chain baseline are written to.
        obs_dim: Actor input width (7 perception + 22 onboard).
        hidden_dims: Actor hidden widths; overridden by the eval record.
        activation: Actor activation; overridden by the eval record.
        input_hw: Frame height and width for a bare CNN checkpoint.
        eval_record: Path to the actor run's ``eval_record.json``; supplies the
            action caps, control period and camera geometry for the card.
        actor_card: The deployed ``actor_card.json``; its
            ``onboard_feature_caps`` (when present) fix the error-channel
            constants, so the fused graph matches the chain the car runs.
        max_speed: Trained speed cap in m/s for the action mapping; read from
            the eval record if None.
        opset: ONNX opset to emit (11 is the car's OpenVINO 2021.1 limit).
        draws: Random input draws for the torch-vs-ONNX parity check.
        bench_iters: Timed calls per path in the latency comparison.
        intra_op_threads: ORT intra-op threads for the benchmark sessions.
        fp16: Also write and measure a float16-weight variant.
        replay_frames: Frame stacks to replay through fused vs chain (0 = skip).

    Returns:
        A summary dict: paths, sizes, parity, latency, and the card it wrote.
    """
    record = None
    if eval_record:
        with open(eval_record) as f:
            record = json.load(f)
    spec = None
    if record is not None:
        with warnings.catch_warnings():
            # the reconstructed spec feeds card metadata only; its renderer/DR
            # advisories are about training, not this export
            warnings.simplefilter("ignore")
            spec = spec_from_record(record)
        if max_speed is None:
            max_speed = (record.get("spec", {}).get("env", {}).get("max_speed")
                         or None)

    caps = _caps_from_actor_card(actor_card)
    fused = build_fused(perception_checkpoint, policy_checkpoint,
                        obs_dim=obs_dim, hidden_dims=hidden_dims,
                        activation=activation, input_hw=input_hw, record=record,
                        max_steer_rad=caps["max_steer_rad"],
                        min_speed=caps["min_speed"],
                        speed_cmd_max_speed=caps["speed_cmd_max_speed"],
                        speed_err_norm=caps["speed_err_norm"])
    cam_shape, state_shape = _feed_shapes(fused)
    dummy = (torch.zeros(*cam_shape), torch.zeros(*state_shape))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "fused_decoupled.onnx")
    # Static batch 1 and opset 11, exactly like the other car exports: the car
    # infers one frame at a time and OpenVINO 2021.1 predates newer opsets.
    torch.onnx.export(fused, dummy, path, opset_version=opset,
                      input_names=[PERCEPTION_INPUT, STATE_INPUT],
                      output_names=[ACTION_OUTPUT, CARRIED_OUTPUT],
                      dynamo=False)

    chain_dir = os.path.join(out_dir, "chain")
    perception_path = export_perception_cnn(perception_checkpoint,
                                            os.path.join(chain_dir, "perception"),
                                            input_hw=input_hw, opset=opset)
    actor_path = export_feature_actor(policy_checkpoint,
                                      os.path.join(chain_dir, "policy"),
                                      obs_dim=obs_dim, hidden_dims=hidden_dims,
                                      activation=activation, max_speed=max_speed,
                                      opset=opset)

    parity = verify_parity(fused, path, draws=draws)
    replay = None
    if replay_frames:
        replay = verify_against_chain(
            path, (perception_path, actor_path),
            _replay_frames(fused, replay_frames))
        parity["replay_vs_chain"] = replay
    latency = bench_latency(path, (perception_path, actor_path),
                            iters=bench_iters,
                            intra_op_threads=intra_op_threads)

    fp16_result = None
    if fp16:
        fp16_result = export_fp16_variant(
            path, os.path.join(out_dir, "fused_decoupled.fp16.onnx"),
            iters=bench_iters, intra_op_threads=intra_op_threads)

    card = {
        "kind": "fused_decoupled",
        "policy": {
            "file": os.path.basename(path),
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "opset": opset,
            "batch": 1,
            "verified_against_torch": True,
        },
        "fusion": {
            "stages": ["perception_cnn", "feature_actor"],
            "boundary": "INSIDE the graph at the perception output: the 7 "
                        "normalized channels never leave it, they join the 22 "
                        "onboard channels that the graph itself advances",
            "concat_order": "perception[7] then the carried buffer[22] -> 29, "
                            "the actor's own trained order",
            "why_the_buffer_exists": "the 22 onboard channels are error terms "
                                     "against the previous command plus "
                                     "rolling histories, so they cannot be "
                                     "computed from one frame; the graph "
                                     "computes them from the carried buffer "
                                     "and emits the buffer for the next frame",
        },
        "action_space": {
            "type": "continuous",
            "output": f"{ACTION_OUTPUT} (1, 2) = [steer, speed], raw Gaussian "
                      "mean, UNBOUNDED — clip to [-1, 1] before use (the "
                      "training env clips before mapping)",
            "normalized_to_physical": (action_physical(spec) if spec is not None
                                       else None),
            "max_speed_mps": max_speed,
        },
        "observations": {
            PERCEPTION_INPUT: _camera_card(spec, *cam_shape[1:],
                                           fused.perception),
            STATE_INPUT: _state_card(fused, spec),
        },
        "outputs": {
            ACTION_OUTPUT: {"shape": [1, 2], "dtype": "float32",
                            "clipping": "clip to [-1, 1]; the carried buffer "
                                        "already holds the clipped value"},
            CARRIED_OUTPUT: {"shape": [1, ONBOARD_FEATURES],
                             "dtype": "float32",
                             "layout": "same as the state input",
                             "node_rule": "feed back on the next frame; zeros "
                                          "at reset/reload"},
        },
        "parity": parity,
        "latency_cpu_ms": latency,
        "variants": ({"fp16": fp16_result} if fp16_result else {}),
        "training": {
            "perception_checkpoint": os.path.abspath(perception_checkpoint),
            "policy_checkpoint": os.path.abspath(policy_checkpoint),
            "policy_iteration": _policy_iteration(policy_checkpoint),
            "eval_record": os.path.abspath(eval_record) if eval_record else None,
            "actor_card": os.path.abspath(actor_card) if actor_card else None,
            "spec_id": (spec.id() if spec is not None else None),
        },
        "parameters": {
            "perception": sum(p.numel() for p in fused.perception.parameters()),
            "actor": sum(p.numel() for p in fused.actor.parameters()),
        },
    }
    with open(os.path.join(out_dir, "model_card.json"), "w") as f:
        json.dump(card, f, indent=2)

    metadata = {
        "action_space": {
            "steering_angle": {
                "high": (card["action_space"]["normalized_to_physical"] or
                         {}).get("steering", {}).get("high", 30.0),
                "low": (card["action_space"]["normalized_to_physical"] or
                        {}).get("steering", {}).get("low", -30.0)},
            "speed": {
                "high": max_speed if max_speed is not None else 4.0,
                "low": (card["action_space"]["normalized_to_physical"] or
                        {}).get("speed", {}).get("low", 0.1)},
        },
        "action_space_type": "continuous",
        # the graph reads the camera, unlike the state-only e2e export; the 22
        # onboard channels ride inside it, not instead of it
        "sensor": [PERCEPTION_INPUT],
        "neural_network": "DEEP_CONVOLUTIONAL_NETWORK_SHALLOW",
        "training_algorithm": "clipped_ppo",
        "version": "5",
    }
    with open(os.path.join(out_dir, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return {"onnx": os.path.abspath(path),
            "card": os.path.join(os.path.abspath(out_dir), "model_card.json"),
            "metadata": os.path.join(os.path.abspath(out_dir),
                                     "model_metadata.json"),
            "chain": [os.path.abspath(perception_path),
                      os.path.abspath(actor_path)],
            "size_bytes": os.path.getsize(path),
            "parity": parity, "latency": latency, "fp16": fp16_result,
            "card_body": card}


def _caps_from_actor_card(actor_card: str | None) -> dict:
    """Error-channel constants, resolved the way dr-onnx resolves them.

    The deployed ``actor_card.json``'s ``onboard_feature_caps`` block is the
    exporter's confirmed statement of the caps the 22 channels were built with;
    a card from before that block existed (or no card) falls back to the
    physics constants, which is exactly what the car's feature assembler does.
    Keeping the two in step is what makes the fused graph match the chain.

    Args:
        actor_card: Path to the deployed ``actor_card.json``, or None.

    Returns:
        ``{max_steer_rad, min_speed, speed_cmd_max_speed, speed_err_norm}``.
    """
    caps = {}
    if actor_card:
        with open(actor_card) as f:
            caps = (json.load(f) or {}).get("onboard_feature_caps") or {}

    def pick(key, default):
        """Present-and-non-null card value, else the physics default."""
        value = caps.get(key)
        return default if value is None else float(value)

    return {
        "max_steer_rad": float(np.radians(
            pick("max_steering_deg", float(np.degrees(MAX_STEER_RAD))))),
        "min_speed": pick("speed_cmd_min_speed_mps", MIN_SPEED),
        "speed_cmd_max_speed": pick("speed_cmd_max_speed_mps", MAX_SPEED),
        "speed_err_norm": pick("speed_err_norm_mps", MAX_SPEED),
    }


def _replay_frames(fused: FusedDecoupled, count: int):
    """Load real rendered camera frames as preprocessed frame stacks.

    The source is the most recent onboard capture under ``logs/`` — real
    renders at the policy's resolution, not synthetic noise — because the
    recurrence check has to see frame-to-frame motion to build histories the
    way a drive does.

    Args:
        fused: The fused module, for the stack depth and resolution.
        count: Number of frame stacks to produce.

    Returns:
        A list of ``(1, 3k, H, W)`` float32 stacks, oldest frame first.
    """
    import cv2

    _import_dr_onnx()
    from dr_onnx.preprocess import preprocess
    from dr_onnx.stacking import FrameStacker

    cam_shape = _feed_shapes(fused)[0]
    k = cam_shape[1] // 3
    h, w = cam_shape[2], cam_shape[3]
    source = _replay_source()
    cap = cv2.VideoCapture(source)
    stacker = FrameStacker(k)
    stacks = []
    while len(stacks) < count:
        ok, frame = cap.read()
        if not ok:
            break
        # push every frame; the stacker primes on the first one and rolls after
        stacks.append(stacker.push(preprocess(frame, "bgr8",
                                              resolution=(w, h))))
    cap.release()
    return stacks


def _import_dr_onnx() -> None:
    """Make dr_onnx importable: the repo's sibling checkout, or ``DR_ONNX_ROOT``.

    Raises:
        ImportError: If neither the env var nor the sibling checkout resolves.
    """
    try:
        import dr_onnx  # noqa: F401 - probe only
        return
    except ImportError:
        pass
    root = os.environ.get("DR_ONNX_ROOT") or os.path.abspath(
        os.path.join(REPO_ROOT, "..", "dr-onnx"))
    if os.path.isdir(os.path.join(root, "dr_onnx")):
        if root not in sys.path:
            sys.path.insert(0, root)
        return
    raise ImportError(
        "dr_onnx (the node's preprocess/stacking/feature assembler) is not "
        "installed; set DR_ONNX_ROOT to the dr-onnx checkout")


def _replay_source() -> str:
    """Path of the rendered onboard capture used for the replay check."""
    candidates = [
        os.path.join(REPO_ROOT, "logs", "validation_hetero", "onboard_env0.mp4"),
        os.path.join(REPO_ROOT, "logs", "validation_policy", "onboard_env0.mp4"),
        os.path.join(REPO_ROOT, "logs", "eval", "onboard.mp4"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "no rendered onboard capture found under logs/ for the replay check; "
        f"looked for {candidates}")


def _policy_iteration(checkpoint: str):
    """The training iteration recorded in an rsl-rl save, or None."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return payload.get("iter")


def main(argv=None) -> dict:
    """CLI: export, verify and benchmark the fused decoupled graph.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        The summary dict (also printed as JSON when ``--json-out`` is given).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("perception_checkpoint")
    parser.add_argument("policy_checkpoint")
    parser.add_argument("--out", default="runs/export/decoupled_fused")
    parser.add_argument("--eval-record", default=None,
                        help="the actor run's eval_record.json (card metadata)")
    parser.add_argument("--actor-card", default=None,
                        help="the deployed actor_card.json (error-channel caps)")
    parser.add_argument("--max-speed", type=float, default=None)
    parser.add_argument("--obs-dim", type=int, default=OBS_DIM)
    parser.add_argument("--hidden", type=int, nargs="+", default=(256, 128, 64))
    parser.add_argument("--activation", default="elu")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--bench-iters", type=int, default=300)
    parser.add_argument("--intra-op-threads", type=int, default=1,
                        help="ORT intra-op threads (1 mirrors the node's "
                             "single-threaded callback)")
    parser.add_argument("--fp16", action="store_true",
                        help="also write and measure a float16-weight variant")
    parser.add_argument("--replay-frames", type=int, default=0,
                        help="frame stacks to replay through fused vs chain")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    summary = export_fused(
        args.perception_checkpoint, args.policy_checkpoint, args.out,
        obs_dim=args.obs_dim, hidden_dims=tuple(args.hidden),
        activation=args.activation, eval_record=args.eval_record,
        actor_card=args.actor_card, max_speed=args.max_speed,
        opset=args.opset, draws=args.draws, bench_iters=args.bench_iters,
        intra_op_threads=args.intra_op_threads, fp16=args.fp16,
        replay_frames=args.replay_frames)

    parity = summary["parity"]["torch_vs_onnx"]
    latency = summary["latency"]
    print(f"\nfused graph  {summary['onnx']}  "
          f"{summary['size_bytes'] / 1e6:.2f} MB  opset {args.opset}")
    print("parity (torch vs onnxruntime, "
          f"{summary['parity']['draws']} draws, seed {summary['parity']['seed']}):")
    for name, stats in parity.items():
        print(f"  {name:<11} max_abs {stats['max_abs']:.3e}  "
              f"max_rel {stats['max_rel']:.3e}  rms {stats['rms']:.3e}  "
              f"peak {stats['peak']:.2f}")
    if "replay_vs_chain" in summary["parity"]:
        replay = summary["parity"]["replay_vs_chain"]
        print(f"replay vs chain ({replay['frames']} real frames): action max_abs "
              f"{replay['action']['max_abs']:.3e}  carried state max_abs "
              f"{replay['carried_state']['max_abs']:.3e}")
    print(f"latency (CPU, batch 1, {latency['iters']} runs):")
    for name in ("fused", "chain", "perception", "actor"):
        p = latency[name]
        print(f"  {name:<11} p50 {p['p50']:.3f} ms  p95 {p['p95']:.3f} ms  "
              f"mean {p['mean']:.3f} ms")
    sizes = latency["bytes"]
    print(f"size: fused {sizes['fused'] / 1e6:.2f} MB vs chain "
          f"{(sizes['perception'] + sizes['actor']) / 1e6:.2f} MB")
    if summary.get("fp16"):
        variant = summary["fp16"]
        if "skipped" in variant:
            print(f"fp16: skipped ({variant['skipped']})")
        else:
            stats = variant["parity_vs_fp32"]
            print(f"fp16: {variant['bytes'] / 1e6:.2f} MB  vs fp32 max_abs "
                  f"{stats['max_abs']:.3e} peak-rel {stats['max_rel']:.3e}  "
                  f"p50 {variant['latency']['fp16']['p50']:.3f} ms "
                  f"(fp32 {variant['latency']['fp32']['p50']:.3f} ms)")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({k: v for k, v in summary.items() if k != "card_body"},
                      f, indent=2)
    return summary


if __name__ == "__main__":
    main()
