"""Export trained policies to ONNX plus a JSON model card, rebuilt on CPU.

Runs without genesis (it shares clashing LLVM symbols with onnxruntime): run as
its own process, e.g. ``python -m deepracer_genesis.deploy.onnx <target>``.

The export contract (see dissertation docs/inference-node-plan.md, decisions
D3/D5/D6): opset 11 and a static batch of 1 because the deployment target is
OpenVINO 2021.1's ONNX importer on the physical car, which predates newer
opsets and dynamic shapes; one input named after the physical sensor
(``FRONT_FACING_CAMERA``) because the AWS device stack dispatches sensor data
to model inputs by name substring; output ``action`` is the raw Gaussian mean,
UNBOUNDED — consumers must clip to [-1, 1] before rescaling, exactly as the
training env does (envs/base_env.py clips before mdp.map_action).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tarfile
from dataclasses import fields

from ..experiment.spec import (
    ActionDRSpec,
    AlgorithmSpec,
    ControlSpec,
    EncoderSpec,
    EnvSpec,
    EvalConfig,
    ExperimentSpec,
    ObsDRSpec,
    PolicySpec,
    SpecError,
    action_caps,
    camera_tilt_deg_of,
    control_period_s,
    frame_interval_s_of,
    frame_stride,
)

logger = logging.getLogger(__name__)


def camera_geometry_card(spec: ExperimentSpec) -> dict:
    """The camera geometry a camera policy trained with, for its model card.

    Additive card fields (absent from pre-2026-10-13 cards; readers treat
    them as optional): the nominal tilt and the per-env DR ranges.

    Args:
        spec: The experiment the exported model was trained from.

    Returns:
        ``camera_tilt_deg`` (nominal, deg below horizontal), and ``camera_dr``
        with ``fov_deg_range`` / ``tilt_deg_range`` (degenerate without DR).
    """
    tilt = camera_tilt_deg_of(spec.env)
    jitter = spec.obs_dr.camera_jitter
    pitch = float(jitter.get("pitch_deg", 0.0) or 0.0)
    fov = jitter.get("fov_deg")
    fov_range = ([float(fov[0]), float(fov[1])] if fov
                 else [float(spec.env.fov), float(spec.env.fov)])
    return {
        "camera_tilt_deg": tilt,
        "camera_dr": {
            "fov_deg_range": fov_range,
            "tilt_deg_range": [tilt - pitch, tilt + pitch],
            "note": ("vertical FOV and downward tilt each env trained with, "
                     "drawn once per run; the FOV is a centre crop-zoom of the "
                     "fov_deg render"),
        },
    }


def action_physical(spec: ExperimentSpec) -> dict:
    """Physical meaning of the normalized action channels for one spec.

    Read from ``action_caps``, the same caps the training sim is built with.
    This IS the AWS device action contract (``model_metadata()`` reads only
    the ``low``/``high``/``unit`` keys it picks out below, so an extra
    ``note`` key here never reaches the device file — it rides only into
    ``model_card.json``'s documentation copy).

    Args:
        spec: The experiment the exported model was trained from.

    Returns:
        Per-channel ``low``/``high``/``unit`` ranges; ``speed`` additionally
        carries a ``note`` when the spec trained with a static-friction
        throttle deadband (2026-10-17 car calibration) — the car-reported
        ``low`` is the action-space floor, not the true training-time speed
        floor, which is 0 m/s below the deadband.
    """
    caps = action_caps(spec.env)
    steer = caps["max_steering_deg"]
    speed = {"low": caps["min_speed"], "high": caps["max_speed"], "unit": "m/s"}
    if spec.action_dr.throttle_scale is not None and spec.action_dr.throttle_deadband:
        speed["note"] = (
            f"throttle_deadband={spec.action_dr.throttle_deadband} was set "
            f"(throttle_scale={spec.action_dr.throttle_scale}): the policy "
            "actually trained with a TRUE STOP (0 m/s, static-friction "
            "stall), not this 'low' floor, whenever the stock throttle "
            f"curve's fraction fell below {spec.action_dr.throttle_deadband} "
            "— this action-space range is unchanged (the car's rescale "
            "contract), this note documents the training-time behaviour only")
    return {
        "steering": {"low": -steer, "high": steer, "unit": "deg"},
        "speed": speed,
    }

#: ONNX input/output names. The camera input is named after the sensor (not
#: "camera") so a name-substring dispatch like the AWS inference node's can
#: route EvoSensorMsg.images[0] to it; "action" (singular) matches the model
#: card and all prior deployment docs.
CAMERA_INPUT = "FRONT_FACING_CAMERA"
#: feature-policy input: the assembled state vector (computed onboard by the
#: perception pipeline — stock AWS nodes only feed camera models)
STATE_INPUT = "STATE"
ACTION_OUTPUT = "action"

#: number of continuous action channels [steer, speed] (envs/base_env.py).
NUM_ACTIONS = 2


def state_dim(spec: ExperimentSpec) -> int:
    """Width of the state vector (delegates to the spec's feature set).

    ``envs/__init__`` exports lazily (PEP 562), so importing ``envs.features``
    is genesis-free and safe in the export process.
    """
    from ..envs.features import feature_dim
    base = feature_dim(spec.env.feature_set, lookahead_k=spec.env.lookahead_k,
                       params=spec.env.feature_params)
    extra = 3 if (spec.control.active and spec.control.observe_state) else 0
    return base + extra


def state_layout(spec: ExperimentSpec) -> str:
    """Channel-by-channel description of the state vector."""
    from ..envs.features import feature_layout
    layout = feature_layout(spec.env.feature_set,
                            lookahead_k=spec.env.lookahead_k,
                            params=spec.env.feature_params)
    if spec.control.active and spec.control.observe_state:
        layout += ", pid_i_speed/i_clamp, pid_v_meas/max_speed, pid_v_ref/max_speed"
    return layout


def model_metadata(spec: ExperimentSpec) -> dict:
    """AWS-device-compatible ``model_metadata.json`` content for the spec.

    The device webserver/ctrl/navigation nodes parse this file to drive the
    load flow; the continuous ranges below are what the stock navigation node
    rescales the model's [-1, 1] outputs into, so they MUST equal the training
    env's action caps or the car drives with silently wrong units.
    """
    if spec.policy.actions is not None:
        raise NotImplementedError(
            "discrete action-space metadata not implemented: the rsl-rl "
            "backend cannot train discrete policies (rsl_supported), so an "
            "exported discrete model cannot exist yet")
    phys = action_physical(spec)
    steer, speed = phys["steering"], phys["speed"]
    return {
        "action_space": {
            "steering_angle": {"high": steer["high"], "low": steer["low"]},
            "speed": {"high": speed["high"], "low": speed["low"]},
        },
        "action_space_type": "continuous",
        "sensor": [STATE_INPUT if tuple(spec.policy.actor_keys) == ("state",)
                   else CAMERA_INPUT],
        "neural_network": "DEEP_CONVOLUTIONAL_NETWORK_SHALLOW",
        "training_algorithm": "clipped_ppo",
        "version": "5",
    }


def _state_layout_for_card(spec: ExperimentSpec, ckpt_dim: int) -> str:
    """The state layout for the model card, cross-checked against the ckpt.

    The layout is only claimed when the spec's feature set reproduces the
    checkpoint's input width; a set rebuilt from its name alone never does.
    """
    try:
        if state_dim(spec) == ckpt_dim:
            return state_layout(spec)
    except Exception:  # noqa: BLE001 - a card label must never fail the export
        pass
    name = getattr(spec.env.feature_set, "__name__", "the default")
    return (f"unknown ({ckpt_dim} channels): feature set {name} is not known to "
            "genesis or does not match the checkpoint width. See the training "
            "repo.")


def _rebuild_actor(spec: ExperimentSpec, ckpt_payload: dict):
    """Rebuild the trained actor on CPU and wrap it for single-input export.

    Uses rsl-rl's own model classes with the SAME cfg mapping training uses
    (``spec_to_train_cfg``), so exporter and trainer cannot disagree on
    architecture; then loads ``actor_state_dict`` strictly so any mismatch
    fails here, not on the car.

    Returns:
        ``(export_actor, reference_model)`` — the export wrapper (one input
        tensor in, action out) and the full rsl-rl model as parity reference.
    """
    keys = tuple(spec.policy.actor_keys)
    if keys == ("camera",) and spec.env.modality == "camera":
        return _rebuild_camera_actor(spec, ckpt_payload)
    if keys == ("state",):
        return _rebuild_feature_actor(spec, ckpt_payload)
    raise NotImplementedError(
        f"export supports camera-only (actor_keys=('camera',)) or feature "
        f"(actor_keys=('state',)) actors; got modality={spec.env.modality!r}, "
        f"actor_keys={keys!r} — routed/mixed-key actors are not wired.")


def _feature_input_dim(ckpt_payload: dict) -> int:
    """State width read from the checkpoint itself — ground truth even when a
    record-reconstructed spec lost a custom feature_set class."""
    sd = ckpt_payload["actor_state_dict"]
    mean = sd.get("obs_normalizer._mean")
    if mean is not None:
        return int(mean.shape[-1])
    if "mlp.0.weight" in sd:
        return int(sd["mlp.0.weight"].shape[1])
    raise KeyError(
        f"cannot infer the state width: checkpoint actor keys {sorted(sd)[:6]}... "
        "carry neither obs_normalizer._mean nor mlp.0.weight")


def _rebuild_feature_actor(spec: ExperimentSpec, ckpt_payload: dict):
    """Rebuild a vector (state) actor for export, baking the normalization.

    The exported forward is ``head(mlp((state - mean) / (std + eps)))`` —
    ``EmpiricalNormalization.forward`` over frozen buffers is plain tensor
    math, so it exports as part of the graph (P6).
    """
    import copy

    import torch
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    from torch import nn

    from ..experiment.rsl_backend import spec_to_train_cfg

    train_cfg = spec_to_train_cfg(spec)
    actor_cfg = dict(train_cfg["actor"])
    class_name = actor_cfg.pop("class_name")
    if class_name != "MLPModel":
        raise NotImplementedError(
            f"feature export supports the MLP actor; got {class_name!r} "
            "(a recurrent actor keeps hidden state outside the graph — not wired)")

    dim = _feature_input_dim(ckpt_payload)
    dummy_obs = TensorDict({"state": torch.zeros(1, dim)}, batch_size=[1])
    model = MLPModel(dummy_obs, train_cfg["obs_groups"], "actor", NUM_ACTIONS,
                     **actor_cfg)
    model.load_state_dict(ckpt_payload["actor_state_dict"], strict=True)
    model.eval()

    class _ExportFeatureActor(nn.Module):
        """state (1, D) float32 -> action (1, 2); normalization baked, no sampling."""

        def __init__(self, m: MLPModel):
            super().__init__()
            self.norm = copy.deepcopy(m.obs_normalizer)   # or Identity
            self.mlp = copy.deepcopy(m.mlp)
            self.head = (m.distribution.as_deterministic_output_module()
                         if m.distribution is not None else nn.Identity())

        def forward(self, state):
            return self.head(self.mlp(self.norm(state)))

    actor = _ExportFeatureActor(model).eval()

    with torch.no_grad():
        state = torch.rand(1, dim)
        ref = model(TensorDict({"state": state}, batch_size=[1]))
        got = actor(state)
        if not torch.equal(ref, got):
            raise RuntimeError(
                f"export wrapper diverges from MLPModel forward "
                f"(max abs diff {(ref - got).abs().max().item():.3e})")
    return actor, model


def _rebuild_camera_actor(spec: ExperimentSpec, ckpt_payload: dict):
    """Rebuild the camera actor for export (see :func:`_rebuild_actor`)."""
    import copy

    import torch
    from rsl_rl.models import CNNModel
    from tensordict import TensorDict
    from torch import nn

    from ..experiment.rsl_backend import spec_to_train_cfg

    train_cfg = spec_to_train_cfg(spec)
    actor_cfg = dict(train_cfg["actor"])
    class_name = actor_cfg.pop("class_name")
    if class_name != "CNNModel":
        raise NotImplementedError(f"unexpected actor class {class_name!r}")

    w, h = spec.env.resolution
    channels = 3 * getattr(spec.env, "frame_stack", 1)
    # Only the actor's obs groups are read (rsl-rl _get_obs_dim indexes
    # obs_groups["actor"]), so no "state" entry: computing its width would
    # import envs.features -> envs/__init__ -> genesis, poisoning this
    # deliberately genesis-free process.
    dummy_obs = TensorDict({"camera": torch.zeros(1, channels, h, w)},
                           batch_size=[1])
    model = CNNModel(dummy_obs, train_cfg["obs_groups"], "actor", NUM_ACTIONS,
                     **actor_cfg)
    model.load_state_dict(ckpt_payload["actor_state_dict"], strict=True)
    model.eval()

    class _ExportActor(nn.Module):
        """camera (1,3,H,W) float32 in [0,1] -> action (1,2), no sampling."""

        def __init__(self, m: CNNModel):
            super().__init__()
            self.cnn = copy.deepcopy(m.cnns["camera"])
            self.mlp = copy.deepcopy(m.mlp)
            # GaussianDistribution's deterministic output is the identity on
            # the MLP output (the mean); kept explicit so a future squashing
            # distribution exports correctly instead of silently diverging.
            self.head = (m.distribution.as_deterministic_output_module()
                         if m.distribution is not None else nn.Identity())

        def forward(self, camera):
            return self.head(self.mlp(self.cnn(camera)))

    actor = _ExportActor(model).eval()

    # Wiring self-check: the wrapper must reproduce the full model's
    # deterministic forward bit-for-bit before we trust the ONNX of it.
    with torch.no_grad():
        cam = torch.rand(1, channels, h, w)
        td = TensorDict({"camera": cam}, batch_size=[1])
        ref = model(td)
        got = actor(cam)
        if not torch.equal(ref, got):
            raise RuntimeError(
                f"export wrapper diverges from CNNModel forward "
                f"(max abs diff {(ref - got).abs().max().item():.3e})")
    return actor, model


def export_policy(target, *, root: str = "runs", ckpt: str | None = None,
                  out: str | None = None, opset: int = 11,
                  bundle_name: str | None = None, **overrides) -> str:
    """Export ``target``'s trained actor to ONNX + model card + car bundle.

    Args:
        target (Any): Any experiment handle accepted by ``experiment.run.build``.
        root: Runs directory the run dir resolves under.
        ckpt: Checkpoint path; defaults to ``model.pt`` in the run dir.
        out: Output directory; defaults to ``<run_dir>/export``.
        opset: ONNX opset. Default 11 — the newest the car's OpenVINO 2021.1
            ONNX importer is known to accept (proven by the dr-gym gates).
        bundle_name: Name for the car bundle tar.gz; defaults to the variant
            or "agent".
        **overrides (Any): Keyword overrides forwarded to ``build(target)``.

    Returns:
        The export directory (contains ``policy.onnx``, ``model_card.json``,
        ``model_metadata.json`` and ``<bundle_name>.tar.gz``).
    """
    import sys
    if "genesis" in sys.modules:
        raise RuntimeError(
            "export_policy must run in a process that has NOT imported "
            "genesis: genesis and onnxruntime bundle clashing LLVM symbols "
            "and crash together. Run the export as its own step/script.")

    import torch

    from ..experiment.run import build

    spec: ExperimentSpec = build(target, **overrides)
    run_dir = spec.run_dir(root)
    ckpt = ckpt or os.path.join(run_dir, "model.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"no checkpoint at {ckpt} — train first")
    out = out or os.path.join(run_dir, "export")
    os.makedirs(out, exist_ok=True)

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    # A DistillationRunner save carries the deployable actor under
    # 'student_state_dict' (the frozen teacher is not exported); its inner
    # keys are the same CNNModel/MLPModel names, so promote it to the actor
    # dict the rest of this exporter reads.
    if "actor_state_dict" not in payload and "student_state_dict" in payload:
        payload = {**payload, "actor_state_dict": payload["student_state_dict"]}
    if "actor_state_dict" not in payload:
        raise KeyError(
            f"checkpoint {ckpt} has keys {sorted(payload)} — expected an "
            "rsl-rl OnPolicyRunner save with 'actor_state_dict' (or a "
            "DistillationRunner save with 'student_state_dict')")
    actor, _model = _rebuild_actor(spec, payload)

    if tuple(spec.policy.actor_keys) == ("state",):
        dim = _feature_input_dim(payload)
        dummy = torch.zeros(1, dim)
        input_name = STATE_INPUT
        obs_card = {
            STATE_INPUT: {
                "shape": [1, dim],
                "dtype": "float32",
                "range": "raw feature vector, normalization is BAKED into the "
                         "graph ((x - mean) / (std + 1e-2), frozen from training)",
                "layout": _state_layout_for_card(spec, dim),
                "note": "stock AWS nodes feed camera models only; the state "
                        "vector must be assembled onboard (perception pipeline)",
                "control_dt_s": control_period_s(spec.env),
            },
        }
    else:
        w, h = spec.env.resolution
        frame_stack = getattr(spec.env, "frame_stack", 1)
        dummy = torch.zeros(1, 3 * frame_stack, h, w)
        input_name = CAMERA_INPUT
        period = control_period_s(spec.env)
        interval = frame_interval_s_of(spec.env)
        obs_card = {
            CAMERA_INPUT: {
                "shape": [1, 3 * frame_stack, h, w],
                "dtype": "float32",
                "range": "[0, 1] (= uint8 RGB / 255, no mean/std)",
                "layout": "NCHW, RGB",
                # The stack contract the node must reproduce exactly:
                "frame_stack": frame_stack,
                "stack_order": "oldest_first (newest frame = last 3 channels)",
                "stack_priming": "repeat_first_frame (never zeros)",
                # Timing contract (ADR 0005): the policy decided every
                # control_dt_s seconds in training and saw frames
                # frame_interval_s apart; the node must stack at that spacing.
                "control_dt_s": period,
                "frame_interval_s": interval,
                "frame_stride": frame_stride(interval, period),
                "stack_source": "policy_decisions",
                "stack_source_note": (
                    "the stack holds the frames observed at policy decisions "
                    "(one per control_dt_s), keeping every frame_stride-th one; "
                    "it is NOT fed by every camera frame, and a skipped "
                    "decision leaves a gap rather than a duplicate"),
                "fov_deg": spec.env.fov,
                "camera": "front RGB, native 160x120 in sim (no train-time resize)",
                **camera_geometry_card(spec),
            },
        }

    onnx_path = os.path.join(out, "policy.onnx")
    # Static batch 1 on purpose: the car infers one frame at a time and
    # OpenVINO 2021.1 handles static shapes most reliably; parity tests loop
    # per-sample instead of batching.
    torch.onnx.export(
        actor, (dummy,), onnx_path, opset_version=opset,
        input_names=[input_name], output_names=[ACTION_OUTPUT],
        dynamo=False,
    )

    verified = _verify_onnx(actor, onnx_path, dummy, input_name)

    card = {
        "policy": {
            "file": "policy.onnx",
            "sha256": hashlib.sha256(open(onnx_path, "rb").read()).hexdigest(),
            "opset": opset,
            "batch": 1,
            "verified_against_torch": verified,
        },
        "action_space": {
            "type": "continuous",
            "output": f"{ACTION_OUTPUT} (1, {NUM_ACTIONS}) = [steer, speed], raw "
                      "Gaussian mean, UNBOUNDED — clip to [-1, 1] before use "
                      "(training env clips before mapping)",
            "normalized_to_physical": action_physical(spec),
        },
        "observations": obs_card,
        "training": {
            "spec": spec.to_dict(),
            "spec_id": spec.id(),
            "checkpoint": os.path.abspath(ckpt),
            "metrics": _load_metrics(os.path.dirname(ckpt)) or _load_metrics(run_dir),
        },
    }
    with open(os.path.join(out, "model_card.json"), "w") as f:
        json.dump(card, f, indent=2)

    meta = model_metadata(spec)
    with open(os.path.join(out, "model_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    bundle = _write_bundle(out, bundle_name or spec.variant or "agent")
    print(f"[export] policy.onnx + model_card.json + {os.path.basename(bundle)} -> {out}"
          + ("" if verified else "  (onnxruntime missing: NOT verified)"))
    return out


def _verify_onnx(actor, onnx_path: str, dummy, input_name: str = CAMERA_INPUT) -> bool:
    """Check the ONNX graph reproduces the torch actor on random inputs.

    Returns False (with a loud warning) only when onnxruntime is missing;
    a numeric mismatch raises — an unverified export must never reach the car
    silently.
    """
    import torch
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("[export] WARNING: onnxruntime not installed — graph NOT "
              "verified against torch. Install the 'export' extra.")
        return False
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for _ in range(8):
        rand = torch.rand_like(dummy)
        (onnx_out,) = sess.run(None, {input_name: rand.numpy()})
        with torch.no_grad():
            torch_out = actor(rand).numpy()
        # 1e-5 is comfortably above fp32 kernel-order noise for this graph
        # size and far below the 1e-4 workstation parity gate.
        if not np.allclose(onnx_out, torch_out, atol=1e-5):
            raise RuntimeError(
                f"ONNX/torch mismatch: max abs diff "
                f"{np.abs(onnx_out - torch_out).max():.3e}")
    return True


def _write_bundle(out_dir: str, name: str) -> str:
    """Pack the AWS-style car bundle: metadata + model at the archive root.

    Layout mirrors what the device console extracts into
    /opt/aws/deepracer/artifacts/<name>/ — flat, with model_metadata.json next
    to the model file, because both the (patched) model optimizer and the
    navigation node resolve siblings of the model artifact path.
    """
    bundle_path = os.path.join(out_dir, f"{name}.tar.gz")
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(os.path.join(out_dir, "model_metadata.json"),
                arcname="model_metadata.json")
        tar.add(os.path.join(out_dir, "policy.onnx"), arcname="model.onnx")
        tar.add(os.path.join(out_dir, "model_card.json"),
                arcname="model_card.json")
    return bundle_path


def _load_metrics(run_dir: str) -> dict:
    p = os.path.join(run_dir, "eval_record.json")
    if os.path.exists(p):
        return json.load(open(p)).get("metrics", {})
    return {}


#: Record blocks rebuilt as their own dataclass; other fields are plain values.
_BLOCKS = {"env": EnvSpec, "policy": PolicySpec, "algorithm": AlgorithmSpec,
           "encoder": EncoderSpec, "obs_dr": ObsDRSpec, "action_dr": ActionDRSpec,
           "control": ControlSpec, "eval": EvalConfig}
#: Blocks that only shape training or evaluation, never what the car must run.
_TRAINING_BLOCKS = ("algorithm", "obs_dr", "eval")
#: Fields the record keeps beside its ``spec`` block.
_RECORD_TAGS = ("seed", "group", "variant")
#: Modules whose feature sets a record can name.
_FEATURE_MODULES = ("deepracer_genesis.envs.features", "deepracer_genesis.envs.scan",
                    "deepracer_genesis.perception.features")


def _known_fields(cls: type, data: dict, block: str) -> dict:
    """Keep the fields ``cls`` has, refusing unknown ones a deployment may need.

    Args:
        cls: The spec dataclass being rebuilt.
        data: Its dump from the record.
        block: Name of the block in the record, "" for the spec itself.

    Returns:
        Constructor arguments, with JSON lists turned back into tuples.

    Raises:
        SpecError: If a field that is set, and is not training-only, is unknown.
    """
    known = {f.name for f in fields(cls)}
    # an unset unknown field is harmless; "ablation_group" is the old name of group
    unknown = [f"{block}.{name}".lstrip(".") for name, value in data.items()
               if name not in known and value and name != "ablation_group"]
    if unknown and block not in _TRAINING_BLOCKS:
        raise SpecError(
            f"the run record sets {unknown}, which this genesis version does not "
            "know: exporting would silently drop them. Export with the version "
            "that trained the run")
    if unknown:
        logger.warning("record fields unknown to this version, dropped: %s", unknown)
    return {name: tuple(value) if isinstance(value, list) else value
            for name, value in data.items() if name in known}


def _feature_set_named(name: str) -> type:
    """Return genesis's feature set of that name, or a stand-in that keeps it.

    The stand-in has no width or layout, so nothing can mistake it for the default.
    """
    from importlib import import_module

    from deepracer_genesis.envs.features import FeatureSet

    for module in _FEATURE_MODULES:
        found = getattr(import_module(module), name, None)
        if isinstance(found, type) and issubclass(found, FeatureSet):
            return found
    logger.warning("feature set %s is not part of genesis: the model card cannot "
                   "state the state layout", name)
    return type(name, (FeatureSet,), {"__qualname__": name})


def _spec_from_record(payload: dict) -> ExperimentSpec:
    """Reconstruct an exportable spec from a saved eval_record spec dump.

    The dump stores callables by name; the reward and algorithm class come back as None.

    Args:
        payload: The parsed ``eval_record.json``.

    Returns:
        A validated ExperimentSpec equivalent to the trained one for
        export purposes.

    Raises:
        SpecError: If the record sets a deploy-relevant field unknown here.
    """
    dump = {**payload["spec"], "env": dict(payload["spec"]["env"]),
            "algorithm": dict(payload["spec"]["algorithm"])}
    if isinstance(dump["env"].get("feature_set"), str):
        dump["env"]["feature_set"] = _feature_set_named(dump["env"]["feature_set"])
    for block, name in (("env", "reward"), ("algorithm", "cls")):
        if isinstance(dump[block].get(name), str):
            logger.warning("%s.%s = %s is training code the record only names: the "
                           "rebuilt spec (and its spec_id) omits it",
                           block, name, dump[block][name])
            dump[block][name] = None

    if isinstance(dump.get("env"), dict):
        # a record without the field drove every wheel at one speed (ADR 0015)
        dump["env"] = {"wheel_speeds": "equal", **dump["env"]}
    kwargs = _known_fields(ExperimentSpec, dump, "")
    for block, cls in _BLOCKS.items():
        # records older than the control block were trained without a controller
        data = dump.get(block, {}) if block == "control" else dump[block]
        kwargs[block] = cls(**_known_fields(cls, data, block))
    kwargs.update({tag: payload.get(tag) for tag in _RECORD_TAGS},
                  seed=payload["seed"])
    return ExperimentSpec(**kwargs).validate()


def spec_from_record(payload: dict) -> ExperimentSpec:
    """Reconstruct an exportable spec from a saved ``eval_record.json``.

    Public entry point for callers that need the trained spec's plain data
    (action caps, camera geometry, control period) rather than a full export.

    Args:
        payload: The parsed ``eval_record.json``.

    Returns:
        A validated ExperimentSpec. The reward and algorithm class come back
        as None; a feature set genesis does not have comes back as a stand-in.

    Raises:
        SpecError: If the record sets a deploy-relevant field unknown here.
    """
    return _spec_from_record(payload)


def export_from_run_dir(run_dir: str, *, out: str | None = None,
                        opset: int = 11,
                        bundle_name: str | None = None) -> str:
    """Export a finished run's actor using only its run directory.

    Reads ``eval_record.json`` for the spec and ``model.pt`` for the
    weights — no experiment code needed, which makes this the natural
    genesis-free export entry point for notebook-defined experiments:

        python -m deepracer_genesis.deploy.onnx runs/<group>/<run-dir>

    Args:
        run_dir: A run directory containing ``eval_record.json`` and
            ``model.pt``.
        out: Output directory; defaults to ``<run_dir>/export``.
        opset: ONNX opset (default 11 — the car's OpenVINO 2021.1 limit).
        bundle_name: Car-bundle name; defaults to the record's variant.

    Returns:
        The export directory.
    """
    import json as _json

    with open(os.path.join(run_dir, "eval_record.json")) as f:
        payload = _json.load(f)
    spec = _spec_from_record(payload)
    return export_policy(spec, ckpt=os.path.join(run_dir, "model.pt"),
                         out=out or os.path.join(run_dir, "export"),
                         opset=opset,
                         bundle_name=bundle_name or payload.get("variant"))


def main(argv=None) -> None:
    """CLI: ``python -m deepracer_genesis.deploy.onnx <target> [options]``.

    ``target`` is either an experiment as ``module:ClassName`` or a **run
    directory** (a folder holding ``eval_record.json`` + ``model.pt``) —
    the run-dir form needs no importable experiment code, so it exports
    notebook-defined experiments too.
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=export_policy.__doc__)
    parser.add_argument("target",
                        help="experiment as module:ClassName, or a run dir")
    parser.add_argument("--root", default="runs")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--bundle-name", default=None)
    args = parser.parse_args(argv)

    if os.path.isdir(args.target):
        export_from_run_dir(args.target, out=args.out, opset=args.opset,
                            bundle_name=args.bundle_name)
        return

    # build() takes classes, not names — resolve the CLI's module:ClassName.
    # Targets like examples.camera live under the project root (= cwd).
    import importlib
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    mod_name, cls_name = args.target.split(":")
    target = getattr(importlib.import_module(mod_name), cls_name)
    export_policy(target, root=args.root, ckpt=args.ckpt, out=args.out,
                  opset=args.opset, bundle_name=args.bundle_name)


if __name__ == "__main__":
    main()
