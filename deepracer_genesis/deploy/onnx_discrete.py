"""Export a trained categorical (discrete-table) policy to ONNX + model card.

Contract, deliberately aligned with the continuous exporter
(``deploy/onnx.py``) so a deployment can tell them apart by the card only:

* **input** ``STATE`` -- ``(1, obs_dim)`` raw feature vector, dtype float32,
  opset 11, static batch 1. The same node name the continuous feature export
  publishes, because the onboard node dispatches sensor data by name.
* **output** ``action`` -- ``(1, K)`` **logits** (not probabilities, not the
  argmax). The node takes ``argmax`` and looks the index up in the exported
  ``action_table.json`` to get ``(steer_deg, speed_mps)``. Logits were chosen
  over the argmax index so the graph stays differentiable/inspectable and the
  consumer can apply its own tie-breaking or confidence threshold.

Runs without genesis (it shares clashing LLVM symbols with onnxruntime).
"""

import hashlib
import json
import os

#: Same node names the continuous feature export publishes.
STATE_INPUT = "STATE"
ACTION_OUTPUT = "action"


def load_categorical(checkpoint: str):
    """Rebuild a trained categorical actor-critic from its checkpoint.

    Args:
        checkpoint: Path to the ``model.pt`` written by
            :func:`~deepracer_genesis.algorithms.categorical_ppo.run_categorical`.

    Returns:
        ``(model, payload)`` -- the eval-mode model and its metadata dict.

    Raises:
        KeyError: If the checkpoint is not a categorical-policy payload.
        RuntimeError: If genesis is already imported in this process.
    """
    import sys

    if "genesis" in sys.modules:
        raise RuntimeError(
            "export must run in a process that has NOT imported genesis: "
            "genesis and onnxruntime bundle clashing LLVM symbols")

    import torch
    from ..algorithms.categorical_ppo import CategoricalActorCritic

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("policy_kind") != "categorical":
        raise KeyError(
            f"{checkpoint} is not a categorical policy checkpoint "
            f"(policy_kind={payload.get('policy_kind')!r}); use "
            "deepracer_genesis.deploy.onnx for continuous policies")
    model = CategoricalActorCritic(int(payload["obs_dim"]),
                                   int(payload["num_actions"]),
                                   hidden=tuple(payload["hidden"]),
                                   activation=payload.get("activation", "elu"))
    model.load_state_dict(payload["actor_state_dict"], strict=True)
    return model.eval(), payload


def export_discrete(checkpoint: str, *, out: str | None = None,
                    opset: int = 11) -> str:
    """Write ``policy.onnx`` + ``model_card.json`` + ``action_table.json``.

    Args:
        checkpoint: Trained categorical ``model.pt``.
        out: Output directory; defaults to ``<checkpoint dir>/export``.
        opset: ONNX opset (11 keeps the car's OpenVINO 2021.1 importer happy).

    Returns:
        The export directory.
    """
    import numpy as np
    import torch

    model, payload = load_categorical(checkpoint)
    out = out or os.path.join(os.path.dirname(os.path.abspath(checkpoint)),
                              "export")
    os.makedirs(out, exist_ok=True)

    class _Logits(torch.nn.Module):
        """state (1, D) -> logits (1, K); the value head is not exported."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, state):
            logits, _value = self.m(state)
            return logits

    actor = _Logits(model).eval()
    dim = int(payload["obs_dim"])
    dummy = torch.zeros(1, dim)
    onnx_path = os.path.join(out, "policy.onnx")
    torch.onnx.export(actor, (dummy,), onnx_path, opset_version=opset,
                      input_names=[STATE_INPUT], output_names=[ACTION_OUTPUT],
                      dynamo=False)

    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for _ in range(8):
        x = torch.rand(1, dim)
        (onnx_logits,) = sess.run(None, {STATE_INPUT: x.numpy()})
        with torch.no_grad():
            torch_logits = actor(x).numpy()
        if not np.allclose(onnx_logits, torch_logits, atol=1e-5):
            raise RuntimeError(
                f"ONNX/torch logits mismatch: max abs diff "
                f"{np.abs(onnx_logits - torch_logits).max():.3e}")
        if int(onnx_logits.argmax()) != int(torch_logits.argmax()):
            raise RuntimeError("ONNX/torch argmax disagree")

    table = payload["action_table"]
    with open(os.path.join(out, "action_table.json"), "w") as f:
        json.dump(table, f, indent=1)
    card = {
        "policy": {
            "file": "policy.onnx",
            "sha256": hashlib.sha256(open(onnx_path, "rb").read()).hexdigest(),
            "opset": opset,
            "batch": 1,
            "verified_against_torch": True,
            "policy_kind": "categorical",
        },
        "action_space": {
            "type": "discrete",
            "num_actions": int(payload["num_actions"]),
            "output": f"{ACTION_OUTPUT} (1, K) = raw LOGITS, unbounded; "
                      "the node takes argmax and looks the index up in "
                      "action_table.json (steer_deg, speed_mps)",
            "action_table": table,
            "index_order": "row order of action_table.actions",
        },
        "observations": {
            STATE_INPUT: {
                "shape": [1, dim],
                "dtype": "float32",
                "range": "raw feature vector, normalization is baked into the graph",
            },
        },
        "spec_id": payload.get("spec_id"),
    }
    with open(os.path.join(out, "model_card.json"), "w") as f:
        json.dump(card, f, indent=1)
    print(f"[export] discrete policy -> {onnx_path} "
          f"(K={payload['num_actions']}, opset {opset})")
    return out


def main(argv=None) -> int:
    """CLI: ``python -m deepracer_genesis.deploy.onnx_discrete <model.pt>``.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default=None)
    ap.add_argument("--opset", type=int, default=11)
    args = ap.parse_args(argv)
    export_discrete(args.checkpoint, out=args.out, opset=args.opset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ACTION_OUTPUT", "STATE_INPUT", "export_discrete", "load_categorical"]
