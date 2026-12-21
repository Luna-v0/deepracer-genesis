"""Process-wide RNG seeding plus the ``DR_DETERMINISTIC`` GPU-determinism switch.

``run()`` applies :func:`seed_everything` before the sim exists, so
``spec.seed`` pins the python/numpy/torch RNGs. ``DR_DETERMINISTIC=1`` then
also pins the GPU kernel stack and returns the ``determinism`` block that
every ``eval_record.json`` records — E34 found same-seed camera runs
irreproducible with no trace of the switch's state in any artifact.

**Stream split (common random numbers).** One global stream means the env's
spawn/DR draws sit downstream of every policy draw, so two arms sharing a seed
compare different episodes. :mod:`deepracer_genesis.crn` splits them:

* the *environment stream* is keyed by ``(seed, episode)`` and materialized as
  a persisted scenario bank (``<run>/scenarios_<seed>.json``); a reset consumes
  its env's next entry instead of calling the global RNG;
* the *policy stream* is whatever the trainer samples from — rsl-rl keeps the
  global torch RNG (unchanged default), while the categorical trainer takes a
  dedicated generator from :func:`policy_generator`.

``spec.crn = True`` turns the bank on; the default (False) leaves both the
draws and every pre-existing checkpoint bit-identical.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

DETERMINISM_ENV = "DR_DETERMINISTIC"

# Env values that read as "off"; any other non-empty value turns the switch
# on (the historical ``bool(os.environ.get(...))`` behaviour, extended so an
# explicit 0/false/off means off, as any launcher would expect).
_FALSY = {"", "0", "false", "off", "no"}

# cuBLAS consults this when the CUDA context is created; without it,
# deterministic GEMMs warn (and may reorder) under use_deterministic_algorithms.
CUBLAS_WORKSPACE_DEFAULT = ":4096:8"


def determinism_requested(env: dict[str, str] | None = None) -> bool:
    """True when ``DR_DETERMINISTIC`` is set to something other than an off value.

    Args:
        env: Mapping to read instead of ``os.environ`` (unit-test seam).

    Returns:
        Whether this process asks for pinned GPU determinism.
    """
    raw = (os.environ if env is None else env).get(DETERMINISM_ENV, "")
    return raw.strip().lower() not in _FALSY


def _disable_tf32() -> None:
    """Turn TF32 off for matmul and cuDNN convolutions on either torch API.

    torch>=2.9 exposes ``fp32_precision`` ("ieee" = full fp32); older torch
    only has the ``allow_tf32`` booleans. The two APIs must not be mixed per
    backend: torch 2.9+ raises when cuDNN conv and RNN carry flags set
    through different APIs, so the new path writes conv AND rnn together.
    """
    matmul = torch.backends.cuda.matmul
    conv = getattr(torch.backends.cudnn, "conv", None)
    if hasattr(matmul, "fp32_precision"):
        matmul.fp32_precision = "ieee"
    else:
        matmul.allow_tf32 = False
    if conv is not None and hasattr(conv, "fp32_precision"):
        conv.fp32_precision = "ieee"
        rnn = getattr(torch.backends.cudnn, "rnn", None)
        if rnn is not None and hasattr(rnn, "fp32_precision"):
            rnn.fp32_precision = "ieee"
    else:
        torch.backends.cudnn.allow_tf32 = False


def _matmul_tf32() -> bool:
    """Effective TF32 state of matmul, readable across both torch APIs."""
    try:
        return bool(torch.backends.cuda.matmul.allow_tf32)
    except RuntimeError:              # mixed-API flags; conv-style fallback
        return torch.backends.cuda.matmul.fp32_precision == "tf32"


def _cudnn_tf32() -> bool:
    """Effective TF32 state of cuDNN, readable across both torch APIs."""
    try:
        return bool(torch.backends.cudnn.allow_tf32)
    except RuntimeError:              # conv/rnn set through different APIs
        return torch.backends.cudnn.conv.fp32_precision == "tf32"


def apply_determinism(enabled: bool) -> None:
    """Pin the GPU-determinism flags when ``enabled``; touch nothing otherwise.

    The pins: cuDNN forced to deterministic algorithms with the autotuner
    off (``benchmark=False`` — otherwise it may pick a nondeterministic
    kernel), TF32 off for matmul and convolutions (the float32 fast paths
    reduce in nondeterministic order), and ``CUBLAS_WORKSPACE_CONFIG`` so
    deterministic cuBLAS GEMMs have their pinned workspace.

    ``torch.use_deterministic_algorithms`` runs in ``warn_only=True`` mode
    on purpose: a hard ``True`` raises on the first op without a
    deterministic variant (Genesis/rsl-rl scatter-atomics in the backward
    of dense losses) and would kill a long GPU run mid-flight, while
    warn_only keeps training and every pin above still holds. warn_only
    mode deliberately leaves ``cudnn.deterministic`` False, so it is
    pinned explicitly after the call.

    Args:
        enabled: Apply the pins. ``False`` is a guaranteed no-op, keeping
            the plain (unset-env) training path byte-identical.
    """
    if not enabled:
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_DEFAULT)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    _disable_tf32()


def determinism_state(enabled: bool | None = None) -> dict[str, object]:
    """Snapshot the effective determinism state, for a run's ``_meta`` block.

    Reads the live torch flags back rather than echoing intent, so the
    block describes what this process would actually run with — switch on
    or off — and makes a finished run's confidence intervals auditable.

    Args:
        enabled: Switch value to record; ``None`` re-reads
            ``DR_DETERMINISTIC`` from the environment.

    Returns:
        JSON-safe dict: raw env value, ``enabled``, each final boolean
        flag, the cuBLAS workspace config, and torch/CUDA/cuDNN versions.
    """
    if enabled is None:
        enabled = determinism_requested()
    try:
        cudnn_version = torch.backends.cudnn.version()
    except Exception:  # cudnn not loadable on a pure-CPU torch build
        cudnn_version = None
    return {
        "env": {DETERMINISM_ENV: os.environ.get(DETERMINISM_ENV, "")},
        "enabled": bool(enabled),
        "flags": {
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "matmul_allow_tf32": _matmul_tf32(),
            "cudnn_allow_tf32": _cudnn_tf32(),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()),
            "deterministic_warn_only": bool(
                torch.is_deterministic_algorithms_warn_only_enabled()),
        },
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": cudnn_version,
    }


def seed_everything(seed: int, *, deterministic: bool | None = None) -> dict[str, object]:
    """Seed python, numpy, and torch (CPU + all CUDA devices) in one call.

    ``run()`` applies this before the sim exists so spawn draws, DR draws,
    and net init all flow from these RNGs (P14).

    Args:
        seed: The seed applied to every RNG.
        deterministic: ``None`` (default) consults ``DR_DETERMINISTIC``;
            True forces the GPU-determinism pins, False applies none
            (the P5 investigation knob).

    Returns:
        The :func:`determinism_state` block for this process's effective
        flags, stamped into ``EvalRecord.determinism`` by the run.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic is None:
        deterministic = determinism_requested()
    apply_determinism(deterministic)
    return determinism_state(deterministic)


def policy_generator(seed: int, device: str = "cpu") -> torch.Generator:
    """A policy-stream generator kept out of every env stream's key space.

    Trainers that own their sampling loop (the categorical PPO) draw actions
    from this generator, so turning CRN on never hands the policy the numbers
    an env episode drew for its spawn/DR. rsl-rl has no such hook and keeps the
    global torch stream, which is why the split lives at the bank boundary.

    Args:
        seed: Experiment seed.
        device: Device the generator produces for.

    Returns:
        A torch generator seeded from :func:`deepracer_genesis.crn.policy_stream_seed`.
    """
    from .crn import policy_stream_seed

    gen = torch.Generator(device=device)
    gen.manual_seed(policy_stream_seed(seed))
    return gen
