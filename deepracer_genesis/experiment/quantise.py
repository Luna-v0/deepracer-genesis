"""Quantisation evaluator: what a continuous checkpoint loses as a discrete table.

The cheap win: no retraining. Take a trained continuous actor, snap every
command it emits to the nearest entry of an :class:`~deepracer_genesis.
action_table.ActionTable`, and evaluate both on the SAME CRN scenario bank, so
the completion/progress delta is the cost of the table rather than the cost of
different episodes.

The quantised arm feeds action INDICES to the env (``env.step`` resolves them
through ``env.action_table``), so the steering/speed the physics sees are
exactly the table's normalized pairs — the same code path a trained discrete
policy would take.
"""

import json
import os

import torch

from ..action_table import ActionTable, nearest_index, speeds_from_actions


class QuantisedActor:
    """Wrap a continuous actor and snap its command to the nearest table entry.

    Attributes:
        actor: The wrapped actor (TensorDict in, TensorDict out).
        table: The table to snap onto.
        action_cfg: The env ``action`` config (caps for the distance metric).
        action_dr: The action-DR dict (throttle curve), or an empty dict.
        stats: Running ``{"steer_deg", "speed_mps", "count"}`` absolute
            quantisation error, so the report can say HOW far the snap moved it.
    """

    def __init__(self, actor, table: ActionTable, action_cfg: dict,
                 action_dr: dict | None = None) -> None:
        """Store the wrapped actor and the table it snaps to.

        Args:
            actor: Continuous actor returning a TensorDict with ``action``.
            table: The discrete table.
            action_cfg: The env ``action`` config.
            action_dr: The action-DR dict (throttle curve/deadband).
        """
        self.actor = actor
        self.table = table
        self.action_cfg = action_cfg
        self.action_dr = action_dr or {}
        self.stats = {"steer_deg": 0.0, "speed_mps": 0.0, "count": 0}

    def __call__(self, td):
        """Replace the continuous command with a table index.

        Args:
            td: Observation TensorDict.

        Returns:
            The same TensorDict with ``action`` as a long ``(N,)`` index tensor.
        """
        td = self.actor(td)
        # The actor's mean is UNBOUNDED (see deploy/onnx.py); the env clips to
        # [-1, 1] before mapping, so clip first or the snap measures a command
        # the car would never receive.
        cmd = td["action"].clamp(-1.0, 1.0)
        idx, snapped = nearest_index(self.table, cmd, self.action_cfg,
                                     self.action_dr)
        lo = float(self.action_cfg["min_speed"])
        hi = float(self.action_cfg["max_speed"])
        cap = float(self.action_cfg["max_steering_deg"])
        phys = cmd.detach().clone()
        phys[:, 0] = cmd[:, 0] * cap
        phys[:, 1] = torch.as_tensor(
            speeds_from_actions(cmd[:, 1], self.action_cfg, self.action_dr))
        snapped_phys = snapped.detach().clone()
        snapped_phys[:, 0] = snapped[:, 0] * cap
        snapped_phys[:, 1] = torch.as_tensor(
            speeds_from_actions(snapped[:, 1], self.action_cfg, self.action_dr))
        err = (phys - snapped_phys).abs()
        self.stats["steer_deg"] += float(err[:, 0].sum())
        self.stats["speed_mps"] += float(err[:, 1].sum())
        self.stats["count"] += int(cmd.shape[0])
        td["action"] = idx
        return td

    def summary(self) -> dict:
        """Mean absolute quantisation error per channel.

        Returns:
            ``{"steer_deg", "speed_mps"}`` means over every command snapped
            (empty means NaN when nothing ran).
        """
        n = max(self.stats["count"], 1)
        return {"steer_deg": self.stats["steer_deg"] / n,
                "speed_mps": self.stats["speed_mps"] / n}


def evaluate_quantisation(spec, table: ActionTable, *, checkpoint: str | None = None,
                          run_dir: str | None = None, track: str | None = None,
                          num_envs: int = 16, steps: int | None = None,
                          seed: int | None = None, episodes: int = 64,
                          out: str | None = None) -> dict:
    """Evaluate one checkpoint continuous and quantised on one scenario bank.

    Args:
        spec: The experiment spec the checkpoint was trained under.
        table: The discrete table to snap onto.
        checkpoint: Weights path; defaults to ``<run_dir>/model.pt`` (falling
            back to ``model_best.pt``).
        run_dir: Directory holding the checkpoint and where the record would
            live; defaults to ``spec.run_dir()``. Pass it explicitly when the
            spec was edited (an edit changes its content hash).
        track: Evaluate on this single track instead of the spec's list.
        num_envs: Parallel envs.
        steps: Rollout length; defaults to the sim's own episode window.
        seed: CRN seed for the bank; defaults to ``spec.seed``.
        episodes: Bank length.
        out: Optional JSON path for the report.

    Returns:
        ``{continuous, quantised, delta, quantisation_error, table,
        scenario_hash, track, num_envs, steps}``.
    """
    from dataclasses import replace

    from ..crn import build_scenario_bank
    from ..envs import DeepRacerEnv
    from .._gs import ensure_init
    from ..experiment.builder import Builder
    from ..experiment.evaluator import evaluate_policy
    from ..experiment.rsl_backend import _RslActor, spec_to_train_cfg

    seed = int(spec.seed if seed is None else seed)
    tracks = (track,) if track else tuple(spec.env.tracks)
    if len(tracks) != 1:
        raise ValueError("quantisation eval needs one track; pass track=...")
    single = replace(spec, env=replace(spec.env, tracks=tracks,
                                       num_envs=num_envs))
    cfg = Builder(single).sim_cfg()
    cfg["sim"]["track"] = tracks[0]
    ensure_init(cfg["sim"].get("backend", "gpu"))
    sim = DeepRacerEnv(num_envs=num_envs, env_cfg=cfg)

    table.validate(cfg["action"], cfg.get("action_dr") or {})

    ckpt = checkpoint or os.path.join(run_dir or spec.run_dir(), "model.pt")
    if not os.path.exists(ckpt):
        alt = os.path.join(run_dir or spec.run_dir(), "model_best.pt")
        if os.path.exists(alt):
            ckpt = alt
        else:
            raise FileNotFoundError(f"no checkpoint at {ckpt} (or model_best.pt)")

    from rsl_rl.runners import OnPolicyRunner
    runner = OnPolicyRunner(sim, spec_to_train_cfg(spec), None,
                            device=str(sim.device))
    runner.load(ckpt)
    actor = _RslActor(runner.get_inference_policy(device=str(sim.device)))

    # Attach the table AFTER the continuous actor was built: rsl-rl sizes its
    # head from env.num_actions, so setting this first would break the load.
    norm_pairs = table.normalized(cfg["action"], cfg.get("action_dr") or {})
    sim.action_table = torch.tensor(norm_pairs, dtype=torch.float32,
                                    device=sim.device)
    sim.num_actions = len(table)

    bank = build_scenario_bank(seed, episodes, sim)
    cont = evaluate_policy(sim, actor, steps=steps, scenarios=bank)
    quantised_actor = QuantisedActor(actor, table, cfg["action"],
                                     cfg.get("action_dr") or {})
    quant = evaluate_policy(sim, quantised_actor, steps=steps, scenarios=bank)

    delta = {}
    for key in ("completion_rate", "mean_progress_m", "mean_laps", "halts",
                "mean_speed_mps", "lap_time_s"):
        if key in cont and key in quant:
            delta[key] = float(quant[key]) - float(cont[key])
    report = {
        "checkpoint": os.path.abspath(ckpt),
        "spec_id": spec.id(),
        "track": tracks[0],
        "num_envs": int(num_envs),
        "steps": steps,
        "seed": seed,
        "scenario_hash": bank.digest(),
        "table": table.to_dict(),
        "continuous": {k: v for k, v in cont.items()
                       if isinstance(v, (int, float))},
        "quantised": {k: v for k, v in quant.items()
                      if isinstance(v, (int, float))},
        "delta": delta,
        "quantisation_error": quantised_actor.summary(),
    }
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(report, f, indent=1)
    print(f"[quantise] completion {cont.get('completion_rate', 0):.3f} -> "
          f"{quant.get('completion_rate', 0):.3f} "
          f"(delta {delta.get('completion_rate', 0):+.3f})")
    return report


__all__ = ["QuantisedActor", "evaluate_quantisation"]
