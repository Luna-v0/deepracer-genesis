"""``DR_DETERMINISTIC`` as a complete, recorded switch (E34 follow-up).

Pure-CPU tests: the flag setters are lazy torch settings, so no CUDA context
is created and no GPU lease is needed. The end-to-end proof that a real run
emits the ``determinism`` block lives in the 2026-11-16 determinism-wiring
report (one GPU smoke run), not here.

Flag reads go through ``determinism_state`` (the production accessor):
torch 2.9+ raises when a legacy and a new-API TF32 write coexist, so tests
must never touch the raw legacy getters after any new-API write.
"""

import json
import os

import pytest
import torch

from deepracer_genesis.seeding import (
    CUBLAS_WORKSPACE_DEFAULT,
    DETERMINISM_ENV,
    apply_determinism,
    determinism_requested,
    determinism_state,
    seed_everything,
)


def _live_flags() -> dict:
    """The process's current effective determinism flags, via production reads."""
    return determinism_state(enabled=False)["flags"]


def _set_tf32(matmul: bool, cudnn: bool) -> None:
    """Write both TF32 families through ONE torch API (new when present).

    Args:
        matmul: True turns TF32 on for cuBLAS matmul.
        cudnn: True turns TF32 on for cuDNN conv (and RNN, kept consistent —
            conv/rnn divergence is what makes torch's module getter raise).
    """
    mm = torch.backends.cuda.matmul
    if hasattr(mm, "fp32_precision"):
        mm.fp32_precision = "tf32" if matmul else "ieee"
    else:
        mm.allow_tf32 = matmul
    conv = getattr(torch.backends.cudnn, "conv", None)
    if conv is not None and hasattr(conv, "fp32_precision"):
        conv.fp32_precision = "tf32" if cudnn else "ieee"
        rnn = getattr(torch.backends.cudnn, "rnn", None)
        if rnn is not None and hasattr(rnn, "fp32_precision"):
            rnn.fp32_precision = "tf32" if cudnn else "ieee"
    else:
        torch.backends.cudnn.allow_tf32 = cudnn


@pytest.fixture(autouse=True)
def _restore_torch_flags():
    """Snapshot/restore the process-global torch flags these tests mutate.

    Yields:
        Nothing; the teardown reapplies the snapshot after each test.
    """
    snap = dict(
        flags=_live_flags(),
        enabled=torch.are_deterministic_algorithms_enabled(),
        warn=torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    yield
    # torch forbids flipping warn_only while staying enabled; the
    # disable-then-reapply order keeps teardown from raising over state drift.
    try:
        torch.use_deterministic_algorithms(snap["enabled"], warn_only=snap["warn"])
    except RuntimeError:
        torch.use_deterministic_algorithms(False)
        torch.use_deterministic_algorithms(snap["enabled"], warn_only=snap["warn"])
    torch.backends.cudnn.deterministic = snap["flags"]["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = snap["flags"]["cudnn_benchmark"]
    _set_tf32(snap["flags"]["matmul_allow_tf32"], snap["flags"]["cudnn_allow_tf32"])


@pytest.mark.parametrize("value,expected", [
    (None, False),           # unset -> off (the byte-identical default path)
    ("", False),
    ("0", False),
    ("false", False),
    ("OFF", False),
    ("no", False),
    ("1", True),
    ("true", True),
    ("yes", True),
    ("anything-else", True),  # legacy bool(env.get(...)) semantics kept
])
def test_determinism_requested_parsing(monkeypatch, value, expected):
    """DR_DETERMINISTIC values map on/off as documented, via the env seam."""
    if value is None:
        monkeypatch.delenv(DETERMINISM_ENV, raising=False)
    else:
        monkeypatch.setenv(DETERMINISM_ENV, value)
    assert determinism_requested() is expected


def test_apply_on_pins_every_flag(monkeypatch):
    """With the switch on, all four pin families end up set correctly."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    _set_tf32(True, True)

    apply_determinism(True)

    flags = _live_flags()
    assert flags["cudnn_deterministic"] is True
    assert flags["cudnn_benchmark"] is False
    assert flags["matmul_allow_tf32"] is False
    assert flags["cudnn_allow_tf32"] is False
    assert flags["deterministic_algorithms"] is True
    # deliberate choice: warn_only keeps long runs alive when an op lacks a
    # deterministic variant (a hard True would raise mid-training)
    assert flags["deterministic_warn_only"] is True
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == CUBLAS_WORKSPACE_DEFAULT


def test_apply_off_touches_nothing(monkeypatch):
    """Off is a guaranteed no-op: import-safe and byte-identical to today's
    unset-DR_DETERMINISTIC path — no flag and no env var is modified."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    _set_tf32(True, True)
    before = _live_flags()

    apply_determinism(False)

    assert _live_flags() == before
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_seed_everything_off_leaves_flags_and_reports_them(monkeypatch):
    """seed_everything() with the env unset seeds RNGs only and still emits
    an accurate (enabled=False) record block."""
    monkeypatch.delenv(DETERMINISM_ENV, raising=False)
    before = _live_flags()

    block = seed_everything(123)

    assert _live_flags() == before              # untouched
    assert block["enabled"] is False
    assert block["env"][DETERMINISM_ENV] == ""


def test_seed_everything_on_returns_pinned_block(monkeypatch):
    """The forced-on path pins the flags and reports enabled=True; an
    explicit env value of 0 stays off (documented change vs the old
    bool() truthiness, which read 0 as on)."""
    monkeypatch.setenv(DETERMINISM_ENV, "0")
    assert determinism_requested() is False
    block = seed_everything(123, deterministic=True)
    assert block["enabled"] is True
    assert block["flags"]["cudnn_deterministic"] is True
    assert block["flags"]["cudnn_benchmark"] is False
    assert block["flags"]["matmul_allow_tf32"] is False
    assert block["flags"]["cudnn_allow_tf32"] is False
    assert block["flags"]["deterministic_algorithms"] is True
    assert block["flags"]["deterministic_warn_only"] is True


def test_determinism_state_schema():
    """The recorded block is JSON-safe and carries the audit fields."""
    block = determinism_state(enabled=False)
    assert json.loads(json.dumps(block)) == block
    assert isinstance(block["torch_version"], str)
    assert block["cuda_version"] is None or isinstance(block["cuda_version"], str)
    assert set(block["flags"]) == {
        "cudnn_deterministic", "cudnn_benchmark", "matmul_allow_tf32",
        "cudnn_allow_tf32", "deterministic_algorithms",
        "deterministic_warn_only"}


def test_eval_record_roundtrips_determinism(tmp_path):
    """EvalRecord writes and re-reads the block; old records default empty."""
    from deepracer_genesis.experiment.evaluator import EvalRecord

    block = determinism_state(enabled=True)
    rec = EvalRecord(spec_id="x", spec={}, seed=1, group=None, variant=None,
                     determinism=block)
    path = rec.save(str(tmp_path))
    assert EvalRecord.load(path).determinism == block

    payload = json.load(open(path))
    del payload["determinism"]                  # a pre-field record
    json.dump(payload, open(path, "w"))
    assert EvalRecord.load(path).determinism == {}
