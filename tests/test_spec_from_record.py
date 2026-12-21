"""An export rebuilt from a run record must keep what the policy trained with.

PROBLEMS P14: the rebuild listed the blocks it copied, and ``control`` was not one.
"""

import json
import logging
import os
import subprocess
import sys
import warnings
from dataclasses import fields, replace

import pytest

from deepracer_genesis.deploy.onnx import (
    _state_layout_for_card,
    spec_from_record,
    state_dim,
    state_layout,
)
from deepracer_genesis.envs.features import (
    FeatureSet,
    PerceptionFeatures,
    SelectFeatures,
)
from deepracer_genesis.experiment import (
    ExperimentSpec,
    FeatureEnvironment,
    OutputControl,
    VectorPolicy,
)
from deepracer_genesis.experiment.spec import SpecError

GAINS = {"steer": {"kp": 0.4, "ki": 0.1}, "speed": {"kp": 0.5}}
#: ExperimentSpec fields the record keeps beside the ``spec`` block, not in it.
TAGS = {"seed": 3, "group": "g", "variant": "v"}


class TwoChannelFeatures(FeatureSet):
    """A study-defined set that genesis cannot import by name."""


def _record(spec: ExperimentSpec) -> dict:
    """The parts of ``eval_record.json`` the rebuild reads, through real JSON."""
    return json.loads(json.dumps({
        "spec": spec.to_dict(), "spec_id": spec.id(), "seed": spec.seed,
        "group": spec.group, "variant": spec.variant}))


def _spec(*stages, **env) -> ExperimentSpec:
    pipeline = FeatureEnvironment(num_envs=2, backend="cpu", **env) >> VectorPolicy()
    for stage in stages:
        pipeline = pipeline >> stage
    return pipeline.build(seed=3)


def test_the_controller_survives_the_record():
    spec = _spec(OutputControl(**GAINS))
    back = spec_from_record(_record(spec))
    assert back.control == spec.control
    assert back.control.active
    assert back.id() == spec.id()


def test_an_observed_controller_keeps_its_three_inputs():
    spec = _spec(OutputControl(**GAINS, observe_state=True))
    back = spec_from_record(_record(spec))
    assert state_dim(back) == state_dim(_spec()) + 3
    assert state_layout(back).endswith(
        "pid_i_speed/i_clamp, pid_v_meas/max_speed, pid_v_ref/max_speed")


def test_a_record_older_than_the_control_block_has_no_controller():
    record = _record(_spec())
    del record["spec"]["control"]
    assert not spec_from_record(record).control.active


def test_every_spec_field_round_trips():
    """A field added to ExperimentSpec later must not be lost here again."""
    spec = replace(
        _spec(OutputControl(**GAINS)), resume="runs/a/model.pt",
        total_env_steps=123, eval_every_steps=45, objective="score.v1", crn=True,
        crn_episodes=7, **TAGS)
    plain = ExperimentSpec()
    same = [f.name for f in fields(ExperimentSpec)
            if f.name not in ("obs_dr", "encoder", "action_dr", "eval")
            and getattr(spec, f.name) == getattr(plain, f.name)]
    assert not same, f"give these fields a non-default value here: {same}"
    back = spec_from_record(_record(spec))
    assert back.to_dict() == spec.to_dict()
    assert back.id() == spec.id()


@pytest.mark.parametrize("env", [
    {"feature_set": PerceptionFeatures},
    {"feature_set": SelectFeatures,
     "feature_params": {"features": ("v_forward", "yaw_rate")}},
], ids=["perception", "select"])
def test_a_genesis_feature_set_is_restored(env):
    spec = _spec(**env)
    back = spec_from_record(_record(spec))
    assert back.env.feature_set is env["feature_set"]
    assert state_layout(back) == state_layout(spec)
    assert back.id() == spec.id()


def test_an_unknown_feature_set_is_named_and_never_claimed_as_the_default(caplog):
    record = _record(_spec(feature_set=TwoChannelFeatures))
    with caplog.at_level(logging.WARNING):
        back = spec_from_record(record)
    assert "TwoChannelFeatures" in caplog.text
    # same width as the default set: only the name can tell them apart
    label = _state_layout_for_card(back, state_dim(_spec()))
    assert label.startswith("unknown")
    assert "TwoChannelFeatures" in label


def test_a_lost_training_callable_is_logged(caplog):
    record = _record(_spec())
    record["spec"]["env"]["reward"] = "my_reward"
    with caplog.at_level(logging.WARNING):
        assert spec_from_record(record).env.reward is None
    assert "env.reward" in caplog.text


@pytest.mark.parametrize("block", ["env", "policy", "encoder", "action_dr", "control"])
def test_an_unknown_deploy_field_is_refused(block):
    record = _record(_spec())
    record["spec"][block]["from_the_future"] = 1.5
    with pytest.raises(SpecError, match=f"{block}.from_the_future"):
        spec_from_record(record)


def test_an_unknown_block_is_refused():
    record = _record(_spec())
    record["spec"]["filter"] = {"cutoff_hz": 3.0}
    with pytest.raises(SpecError, match="filter"):
        spec_from_record(record)


def test_harmless_unknown_fields_still_load(caplog):
    record = _record(_spec())
    record["spec"]["ablation_group"] = "old name of group"
    record["spec"]["env"]["unset_knob"] = None
    record["spec"]["algorithm"]["kind"] = "ppo"
    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert spec_from_record(record).id() == _spec().id()
    assert "algorithm.kind" in caplog.text


_DRIVER = r"""
import json, os, sys

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from deepracer_genesis.deploy.onnx import NUM_ACTIONS, export_from_run_dir, state_dim
from deepracer_genesis.experiment import FeatureEnvironment, OutputControl, VectorPolicy
from deepracer_genesis.experiment.evaluator import EvalRecord
from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg

out = sys.argv[1]
spec = (FeatureEnvironment(num_envs=2, backend="cpu") >> VectorPolicy()
        >> OutputControl(steer={"kp": 0.4}, speed={"kp": 0.5}, observe_state=True)
        ).build(seed=3)
cfg = spec_to_train_cfg(spec)
actor_cfg = dict(cfg["actor"])
actor_cfg.pop("class_name")
torch.manual_seed(0)
model = MLPModel(TensorDict({"state": torch.zeros(1, state_dim(spec))}, batch_size=[1]),
                 cfg["obs_groups"], "actor", NUM_ACTIONS, **actor_cfg)
torch.save({"actor_state_dict": model.state_dict()}, os.path.join(out, "model.pt"))
EvalRecord(spec_id=spec.id(), spec=spec.to_dict(), seed=3, group=None,
           variant="pid").save(out)
card = json.load(open(os.path.join(export_from_run_dir(out), "model_card.json")))
print("REPORT:" + json.dumps({
    "same_id": card["training"]["spec_id"] == spec.id(),
    "control": card["training"]["spec"]["control"],
    "state": card["observations"]["STATE"]}))
"""


def test_a_run_dir_export_states_the_controller(tmp_path):
    """End to end, in a process that never imports genesis (see test_export_onnx)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run([sys.executable, "-c", _DRIVER, str(tmp_path)],
                          capture_output=True, text=True, check=False, cwd=root)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("REPORT:"))
    report = json.loads(line[len("REPORT:"):])
    assert report["control"] == {"steer": {"kp": 0.4}, "speed": {"kp": 0.5},
                                 "observe_state": True}
    assert report["same_id"]
    assert report["state"]["shape"] == [1, 31]          # 28 classic + 3 loop channels
    assert "pid_v_ref/max_speed" in report["state"]["layout"]
