"""Exporter-side proof of the versioned perception feature schema.

Exports the current 7-channel encoder and the pruned 6-channel variant in a
genesis-free subprocess, then checks the ONNX metadata, the sidecar mirror and
the deliberate-corruption failure modes. Nothing here needs a trained model.
"""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("onnxruntime", reason="needs the [export] extra")

_DRIVER = r"""
import copy, json, os, shutil, sys
import numpy as np
import onnx
import onnxruntime as ort
import torch

from deepracer_genesis.deploy.perception_onnx import export_perception_cnn
from deepracer_genesis.perception.model import PerceptionCNN, save_checkpoint
from deepracer_genesis.perception.schema import (
    CHECKPOINT_KEY, DIGEST_KEY, METADATA_KEY, SIDECAR_NAME, VERSION_KEY,
    SchemaError, SchemaMismatchError, read_schema_from_onnx, read_sidecar,
    verify_artefact_schema, write_onnx_metadata, write_sidecar)

out = sys.argv[1]
torch.manual_seed(0)
report = {}

# --- the two contract versions, from checkpoints of the matching width ------
v1_ckpt = os.path.join(out, "perception_v1.pt")
save_checkpoint(PerceptionCNN().eval(), v1_ckpt, frame_interval_s=0.07)
v2_ckpt = os.path.join(out, "perception_v2.pt")
save_checkpoint(PerceptionCNN(n_targets=6).eval(), v2_ckpt,
                frame_interval_s=0.07)
legacy_ckpt = os.path.join(out, "perception_legacy.pt")
save_checkpoint(PerceptionCNN(n_targets=5).eval(), legacy_ckpt,
                frame_interval_s=0.07)

v1_path = export_perception_cnn(v1_ckpt, os.path.join(out, "v1"), schema="1")
v2_path = export_perception_cnn(v2_ckpt, os.path.join(out, "v2"), schema="2")
legacy_path = export_perception_cnn(legacy_ckpt, os.path.join(out, "legacy"),
                                    schema=None)

# --- schema documents: embedded vs sidecar, byte for byte -------------------
def facts(path, sidecar):
    schema = read_schema_from_onnx(path)
    mirrored = read_sidecar(sidecar)
    model = onnx.load(path, load_external_data=False)
    props = {p.key: p.value for p in model.metadata_props}
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {
        session.get_inputs()[0].name: np.zeros(
            session.get_inputs()[0].shape, dtype=np.float32)})[0]
    return {
        "version": schema.schema_version,
        "channels": list(schema.channel_names),
        "input_shape": schema.input_shape,
        "output_shape": schema.output_shape,
        "digest": schema.digest(),
        "canonical_b64": __import__("base64").b64encode(
            schema.canonical_json()).decode(),
        "sidecar_matches": schema.canonical_json() == mirrored.canonical_json(),
        "metadata_keys": sorted(props),
        "metadata_raw_is_canonical": props[METADATA_KEY] == schema.canonical_json().decode("utf-8"),
        "metadata_digest": props[DIGEST_KEY],
        "metadata_version": props[VERSION_KEY],
        "metadata_checkpoint": props[CHECKPOINT_KEY],
        "runtime_inputs": [(i.name, list(i.shape)) for i in session.get_inputs()],
        "runtime_outputs": [(o.name, list(o.shape)) for o in session.get_outputs()],
        "runtime_output_shape": list(outputs.shape),
        "card": json.load(open(os.path.join(os.path.dirname(path),
                                            "perception_card.json"))),
    }

report["v1"] = facts(v1_path, os.path.join(out, "v1", SIDECAR_NAME))
report["v2"] = facts(v2_path, os.path.join(out, "v2", SIDECAR_NAME))
report["legacy"] = {
    "metadata_keys": sorted(p.key for p in onnx.load(legacy_path).metadata_props),
    "sidecar_exists": os.path.isfile(os.path.join(out, "legacy", SIDECAR_NAME)),
    "card": json.load(open(os.path.join(out, "legacy", "perception_card.json"))),
}

# --- corrupted sidecar: same version, different bytes ----------------------
bad = os.path.join(out, "v1_bad_sidecar")
shutil.copytree(os.path.join(out, "v1"), bad)
sidecar = os.path.join(bad, SIDECAR_NAME)
document = json.load(open(sidecar))
document["channels"][0]["scale"] = 2.0
json.dump(document, open(sidecar, "w"), indent=2, sort_keys=True)
try:
    verify_artefact_schema(os.path.join(bad, "perception.onnx"), sidecar)
    report["corrupt_sidecar"] = "ACCEPTED"
except SchemaMismatchError as err:
    report["corrupt_sidecar"] = str(err)
    report["corrupt_sidecar_type"] = type(err).__name__

# --- tampered embedded digest ---------------------------------------------
bad = os.path.join(out, "v1_bad_digest")
shutil.copytree(os.path.join(out, "v1"), bad)
path = os.path.join(bad, "perception.onnx")
model = onnx.load(path)
for prop in model.metadata_props:
    if prop.key == DIGEST_KEY:
        prop.value = "f" * 64
onnx.save(model, path)
try:
    read_schema_from_onnx(path)
    report["tampered_digest"] = "ACCEPTED"
except SchemaMismatchError as err:
    report["tampered_digest"] = str(err)
    report["tampered_digest_type"] = type(err).__name__

# --- applying the wrong version to a checkpoint is refused -----------------
try:
    export_perception_cnn(v1_ckpt, os.path.join(out, "wrong_version"),
                          schema="2")
    report["wrong_version"] = "ACCEPTED"
except SchemaError as err:
    report["wrong_version"] = str(err)

# --- a bare (pre-arch) state dict still exports ---------------------------
bare = os.path.join(out, "bare.pt")
torch.save(PerceptionCNN().state_dict(), bare)
bare_path = export_perception_cnn(bare, os.path.join(out, "bare"), schema="1")
report["bare"] = {
    "version": read_schema_from_onnx(bare_path).schema_version,
    "channels": list(read_schema_from_onnx(bare_path).channel_names),
}

# --- an in-memory bare state dict takes the same path ---------------------
dict_path = export_perception_cnn(
    PerceptionCNN().state_dict(), os.path.join(out, "dict_payload"), schema="1")
report["dict_payload"] = {
    "version": read_schema_from_onnx(dict_path).schema_version,
    "channels": list(read_schema_from_onnx(dict_path).channel_names),
}

# --- stamping keeps every property the schema does not own -----------------
kept = os.path.join(out, "kept.onnx")
shutil.copy(os.path.join(out, "v1", "perception.onnx"), kept)
model = onnx.load(kept)
for prop in model.metadata_props:
    if prop.key == DIGEST_KEY:
        prop.value = "stale"
for key, value in (("deploy.contract", "{}"), ("author", "someone else")):
    entry = model.metadata_props.add()
    entry.key, entry.value = key, value
onnx.save(model, kept)
write_onnx_metadata(kept, read_sidecar(os.path.join(out, "v1", SIDECAR_NAME)))
pairs = [(p.key, p.value) for p in onnx.load(kept).metadata_props]
report["restamped"] = {
    "props": dict(pairs), "count": len(pairs),
    "version": read_schema_from_onnx(kept).schema_version}

print("REPORT:" + json.dumps(report))
"""


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """Run both exports in a subprocess that never imports genesis."""
    out = tmp_path_factory.mktemp("perception_schema")
    proc = subprocess.run(
        [sys.executable, "-c", _DRIVER, str(out)], capture_output=True, text=True,
        check=False,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert proc.returncode == 0, f"driver failed:\n{proc.stdout}\n{proc.stderr}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("REPORT:"))
    return json.loads(line[len("REPORT:"):])


def test_v1_exports_the_current_seven_channel_contract(report):
    v1 = report["v1"]
    assert v1["version"] == "perception-features/1"
    assert v1["channels"] == ["lateral", "heading", "speed", "yaw_rate",
                              "beta", "curv@1m", "curv@3m"]
    assert v1["input_shape"] == [1, 12, 120, 160]
    assert v1["output_shape"] == [1, 7]
    assert v1["runtime_output_shape"] == [1, 7]


def test_v2_exports_the_pruned_six_channel_contract(report):
    v2 = report["v2"]
    assert v2["version"] == "perception-features/2"
    assert v2["channels"] == ["lateral", "heading", "speed", "yaw_rate",
                              "curv@1m", "corner_kappa"]
    assert v2["input_shape"] == [1, 12, 120, 160]
    assert v2["output_shape"] == [1, 6]
    assert v2["runtime_output_shape"] == [1, 6]


def test_versions_are_distinct(report):
    assert report["v1"]["version"] != report["v2"]["version"]
    assert report["v1"]["digest"] != report["v2"]["digest"]
    assert report["v1"]["channels"] != report["v2"]["channels"]


def test_onnxruntime_reloads_the_exported_graphs(report):
    for key in ("v1", "v2"):
        facts = report[key]
        assert facts["runtime_inputs"] == [["FRONT_FACING_CAMERA",
                                            [1, 12, 120, 160]]]
        assert facts["runtime_outputs"] == [["perception",
                                             facts["output_shape"]]]


def test_schema_round_trips_byte_identically(report):
    for key in ("v1", "v2"):
        facts = report[key]
        assert facts["sidecar_matches"] is True
        assert facts["metadata_raw_is_canonical"] is True
        assert facts["metadata_digest"] == facts["digest"]
        assert facts["metadata_version"] == facts["version"]
        assert len(facts["metadata_checkpoint"]) == 64
        assert facts["metadata_keys"] == sorted(
            ["feature_schema", "feature_schema_sha256",
             "feature_schema_version", "source_checkpoint_sha256"])


def test_corrupted_sidecar_raises_schema_mismatch(report):
    message = report["corrupt_sidecar"]
    assert message != "ACCEPTED"
    assert report["corrupt_sidecar_type"] == "SchemaMismatchError"
    assert "disagree" in message and "channels" in message


def test_tampered_embedded_digest_raises_schema_mismatch(report):
    message = report["tampered_digest"]
    assert message != "ACCEPTED"
    assert report["tampered_digest_type"] == "SchemaMismatchError"
    assert "digest mismatch" in message


def test_wrong_schema_version_for_a_checkpoint_is_refused(report):
    message = report["wrong_version"]
    assert message != "ACCEPTED"
    assert "declares 6 channels" in message and "outputs 7" in message


def test_legacy_export_still_works_without_metadata(report):
    legacy = report["legacy"]
    assert legacy["metadata_keys"] == []
    assert legacy["sidecar_exists"] is False
    assert legacy["card"]["feature_schema"] is None
    assert legacy["card"]["outputs"]["perception"]["channels"] == [
        "lateral", "heading", "speed", "yaw_rate", "beta", "curv@1m",
        "curv@3m"][:5]


def test_model_cards_carry_the_schema_summary(report):
    v1 = report["v1"]["card"]["feature_schema"]
    v2 = report["v2"]["card"]["feature_schema"]
    assert v1["schema_version"] == "perception-features/1"
    assert v2["schema_version"] == "perception-features/2"
    assert v1["sha256"] == report["v1"]["digest"]
    assert v2["sha256"] == report["v2"]["digest"]
    assert v1["channels"] == report["v1"]["channels"]
    assert v2["channels"] == report["v2"]["channels"]


def test_bare_state_dict_still_exports_with_a_schema(report):
    assert report["bare"]["version"] == "perception-features/1"
    assert report["bare"]["channels"] == ["lateral", "heading", "speed",
                                          "yaw_rate", "beta", "curv@1m",
                                          "curv@3m"]


def test_in_memory_state_dict_exports_with_a_schema(report):
    assert report["dict_payload"]["version"] == "perception-features/1"
    assert report["dict_payload"]["channels"] == report["bare"]["channels"]


def test_stamping_a_schema_keeps_the_other_metadata(report):
    """PROBLEMS P15: the writer erased properties written by other tools."""
    restamped = report["restamped"]
    assert restamped["props"]["deploy.contract"] == "{}"
    assert restamped["props"]["author"] == "someone else"
    assert restamped["count"] == len(restamped["props"]) == 6    # 4 own keys + 2
    assert restamped["version"] == "perception-features/1"
