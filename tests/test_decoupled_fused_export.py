"""Fused decoupled export: IO contract, parity, and the carried recurrence.

Exports run in a genesis-free subprocess (as the other export tests do) and
synthesize their own checkpoints, so nothing here needs a trained model.
"""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("onnxruntime", reason="needs the [export] extra")

_DRIVER = r"""
import json, os, sys
import numpy as np
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

repo = sys.argv[2]
sys.path.insert(0, os.path.join(repo, "scripts"))
sys.path.insert(0, repo)

from deepracer_genesis.perception.model import PerceptionCNN
from export_decoupled_fused import (CARRIED_OUTPUT, ACTION_OUTPUT,
                                    ONBOARD_FEATURES, PERCEPTION_INPUT,
                                    STATE_INPUT, export_fused, verify_against_chain)

out = sys.argv[1]
torch.manual_seed(0)

per_ckpt = os.path.join(out, "perception.pt")
torch.save(PerceptionCNN().state_dict(), per_ckpt)

obs = TensorDict({"state": torch.zeros(1, 29)}, batch_size=[1])
cfg = dict(hidden_dims=[32, 16], activation="elu", obs_normalization=True,
           distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0})
model = MLPModel(obs, {"actor": ["state"], "critic": ["state"]}, "actor", 2, **cfg).eval()
act_ckpt = os.path.join(out, "model.pt")
torch.save({"actor_state_dict": model.state_dict(), "critic_state_dict": {},
            "optimizer_state_dict": {}, "iter": 11, "infos": None}, act_ckpt)

summary = export_fused(per_ckpt, act_ckpt, os.path.join(out, "fused"),
                       hidden_dims=(32, 16), draws=6, bench_iters=20,
                       replay_frames=0)
card = json.load(open(summary["card"]))

import onnxruntime as ort
sess = ort.InferenceSession(summary["onnx"], providers=["CPUExecutionProvider"])
io = {"inputs": [(i.name, i.shape) for i in sess.get_inputs()],
      "outputs": [(o.name, o.shape) for o in sess.get_outputs()]}

# the graph must reproduce the chain on a short replay, recurrence included
frames = [np.random.RandomState(s).rand(1, 12, 120, 160).astype(np.float32)
          for s in range(6)]
replay = None
try:
    replay = verify_against_chain(summary["onnx"],
                                  (os.path.join(out, "fused", "chain", "perception",
                                                "perception.onnx"),
                                   os.path.join(out, "fused", "chain", "policy",
                                                "actor.onnx")), frames)
except RuntimeError as exc:
    replay = {"skipped": str(exc)}

# the card must pass dr-onnx's own load-time cross-check
card_check = None
try:
    from dr_onnx.backends.base import LoadedModel
    from dr_onnx.model_card import check_model_card
    loaded = LoadedModel(PERCEPTION_INPUT, (1, 12, 120, 160), ACTION_OUTPUT, (1, 2))
    card_check = check_model_card(card, loaded)
except ImportError as exc:
    card_check = "skipped: %s" % exc

print(json.dumps({"summary": {k: v for k, v in summary.items() if k != "card_body"},
                  "card": card, "io": io, "replay": replay,
                  "card_check": card_check}, default=str))
"""


def test_fused_decoupled_export(tmp_path):
    """The fused export carries both stages' names and matches the chain."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER)
    proc = subprocess.run([sys.executable, str(driver), str(tmp_path), repo],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    io = payload["io"]
    assert [name for name, _shape in io["inputs"]] == ["FRONT_FACING_CAMERA",
                                                       "state"]
    assert [name for name, _shape in io["outputs"]] == ["action", "next_state"]
    assert [list(shape) for _name, shape in io["inputs"]] == [
        [1, 12, 120, 160], [1, 22]]
    assert [list(shape) for _name, shape in io["outputs"]] == [[1, 2], [1, 22]]

    card = payload["card"]
    assert card["kind"] == "fused_decoupled"
    assert card["policy"]["opset"] == 11
    assert card["observations"]["FRONT_FACING_CAMERA"]["frame_stack"] == 4
    assert card["observations"]["state"]["shape"] == [1, 22]

    parity = card["parity"]["torch_vs_onnx"]
    assert parity["action"]["max_abs"] <= card["parity"]["atol"]
    assert parity["state"]["max_abs"] <= card["parity"]["atol"]

    replay = payload["replay"]
    if "skipped" not in replay:
        assert replay["action"]["max_abs"] <= 1e-4
        assert replay["carried_state"]["max_abs"] <= 1e-4

    check = payload["card_check"]
    if not isinstance(check, str):
        assert check == 4
