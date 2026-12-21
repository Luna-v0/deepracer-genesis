"""The run record: atomic writing, the spec-less writer, and tolerant loading."""

import json
from pathlib import Path

import numpy as np
import pytest

from deepracer_genesis.action_table import aws_style_table
from deepracer_genesis.dash.app import list_runs, run_index
from deepracer_genesis.experiment import (
    PPO,
    EvalRecord,
    FeatureEnvironment,
    VectorPolicy,
    capture_provenance,
    run,
    write_run_record,
)
from deepracer_genesis.experiment.report import build_report

#: The folder holding both repos, when this checkout sits in one.
WORKSPACE = next((p for p in Path(__file__).resolve().parents
                  if (p / "deepracer-studies").is_dir()), Path("no-workspace"))

# Trimmed copies of the shapes found on disk on 2026-12-21, one per writer.
PRE_RENAME = {"spec_id": "a1", "spec": {"seed": 0}, "seed": 0,
              "ablation_group": "baselines", "variant": "feature",
              "metrics": {"completion_rate": 0.5}, "train": {},
              "created_at": "2026-07-01T00:00:00"}
RUNPOD = {"study_name": "arch_hpo", "arm_id": "arm", "trial_number": 2,
          "fold_index": 0, "seed": 5, "params": {"lr": 1e-3}, "worker_id": "w",
          "metrics": {"completion_rate": 0.4},
          "holdout": {"Oval_track": {"completion_rate": 0.3}}}


def _dump(folder, payload):
    path = folder / "eval_record.json"
    path.write_text(json.dumps(payload))
    return path


def _write(run_dir, **changes):
    fields = {"kind": "train_cnn", "group": "cnn", "variant": "small", "seed": 3,
              "metrics": {"val_mse": 0.1}, "provenance": capture_provenance()}
    return write_run_record(run_dir, **{**fields, **changes})


# --- loading ----------------------------------------------------------------


def test_load_pre_rename_record(tmp_path):
    record = EvalRecord.load(_dump(tmp_path, PRE_RENAME))
    assert record.group == "baselines"
    assert record.provenance == {} and record.kind == "" and record.extra == {}


def test_load_keeps_unknown_keys_and_defaults_missing_ones(tmp_path):
    record = EvalRecord.load(_dump(tmp_path, RUNPOD))
    assert record.metrics == RUNPOD["metrics"] and record.seed == 5
    assert record.spec == {} and record.spec_id == "" and record.group is None
    assert record.extra["study_name"] == "arch_hpo"
    assert record.extra["params"] == {"lr": 1e-3}


def test_unknown_keys_survive_a_second_save(tmp_path):
    first = EvalRecord.load(_dump(tmp_path, {**RUNPOD, "extra": {"note": "n"}}))
    assert first.extra["note"] == "n" and first.extra["arm_id"] == "arm"
    first.save(tmp_path / "copy")
    second = EvalRecord.load(tmp_path / "copy" / "eval_record.json")
    assert second.extra == first.extra


def test_null_reads_as_missing(tmp_path):
    record = EvalRecord.load(_dump(tmp_path, {"metrics": None, "seed": None}))
    assert record.metrics == {} and record.seed is None


def test_load_rejects_a_file_that_is_not_an_object(tmp_path):
    with pytest.raises(ValueError, match="JSON object"):
        EvalRecord.load(_dump(tmp_path, [1, 2]))


@pytest.mark.parametrize("repo", ["deepracer-studies", "deepracer-genesis"])
def test_real_old_records_load(repo):
    """One record per shape of keys on this machine, read-only."""
    root = WORKSPACE / repo / "runs"
    by_shape = {}
    for path in root.rglob("eval_record.json"):
        payload = json.loads(path.read_text())
        by_shape.setdefault(frozenset(payload), (path, payload))
    if not by_shape:
        pytest.skip(f"no records under {root}")
    for path, payload in by_shape.values():
        record = EvalRecord.load(path)
        assert record.seed == payload["seed"]
        assert list(record.metrics) == list(payload["metrics"])


# --- writing ----------------------------------------------------------------


def test_write_run_record_roundtrips(tmp_path):
    provenance = capture_provenance()
    path = _write(tmp_path / "new" / "run", provenance=provenance,
                  holdout={"Oval_track": {"val_mse": 0.2}}, extra={"lr": 1e-3})
    assert path == str(tmp_path / "new" / "run" / "eval_record.json")
    record = EvalRecord.load(path)
    assert (record.kind, record.group, record.variant, record.seed) == (
        "train_cnn", "cnn", "small", 3)
    assert record.holdout == {"Oval_track": {"val_mse": 0.2}}
    assert record.extra == {"lr": 1e-3} and record.provenance == provenance
    assert record.spec == {} and record.created_at


def test_numpy_metrics_are_written_as_numbers(tmp_path):
    path = _write(tmp_path, metrics={"a": np.float32(0.5), "b": np.arange(2)})
    assert EvalRecord.load(path).metrics == {"a": 0.5, "b": [0, 1]}


def test_a_failed_write_leaves_the_old_record_whole(tmp_path, monkeypatch):
    path = _write(tmp_path)
    before = Path(path).read_text()

    def killed(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr("os.replace", killed)
    with pytest.raises(KeyboardInterrupt):
        _write(tmp_path, metrics={"val_mse": 9.0})
    assert Path(path).read_text() == before
    # what the killed writer leaves behind is not taken for a record
    assert len(list(tmp_path.glob("**/eval_record.json"))) == 1


# --- reading it back in the dashboard and the report ------------------------


def test_dash_and_report_accept_records_without_a_spec(tmp_path):
    run_dir = tmp_path / "cnn" / "small" / "seed_3"
    _write(run_dir, holdout={"Oval_track": {"completion_rate": 0.5}})
    (tmp_path / "pod").mkdir()
    _dump(tmp_path / "pod", RUNPOD)
    refs = list_runs(str(tmp_path))
    assert [(row.name, row.seed) for row in run_index(refs)] == [
        ("cnn/small/seed_3", 3), ("pod", 5)]
    report = build_report(str(tmp_path))
    assert "2 run record(s)" in report and "2 without a spec" in report


# --- the real run paths -----------------------------------------------------


@pytest.mark.smoke
@pytest.mark.parametrize(("policy", "kind"), [
    (VectorPolicy(), "run_rsl"),
    (VectorPolicy(actions=aws_style_table(5, (1.5, 1.85))), "run_categorical")])
def test_training_records_the_provenance_captured_at_the_start(
        tmp_path, monkeypatch, policy, kind):
    captured = []

    def capture():
        captured.append({"code": "at the start"})
        return captured[-1]

    monkeypatch.setattr(
        "deepracer_genesis.experiment.provenance.capture_provenance", capture)
    monkeypatch.setattr(
        "deepracer_genesis.experiment.rsl_backend.capture_provenance", capture)
    captured_by_first_eval = []
    run(FeatureEnvironment(tracks=("reinvent_base",), num_envs=4, backend="cpu")
        >> policy >> PPO(),
        root=str(tmp_path), total_env_steps=96, eval_every_steps=96,
        on_eval=lambda frames, metrics: captured_by_first_eval.append(len(captured)))
    assert captured_by_first_eval[0] == 1 and len(captured) == 1
    [path] = tmp_path.rglob("eval_record.json")
    record = EvalRecord.load(path)
    assert record.kind == kind and record.provenance == captured[0]
