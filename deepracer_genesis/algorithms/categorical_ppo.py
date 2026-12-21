"""A small honest categorical PPO for discrete DeepRacer action tables.

rsl-rl's policies are continuous Gaussians only, so a discrete table has no
trainer there. This module is the smallest loop that trains a real categorical
policy against the SAME env contract: it steps ``DeepRacerEnv`` with action
INDICES (``env.step`` looks them up in ``env.action_table``, so ``map_command``,
the off-track predicate, DR and telemetry are untouched), collects a rollout,
computes GAE and runs clipped-surrogate PPO on a categorical log-probability.

Not a discretized Gaussian: the distribution is ``Categorical(logits)``, the
ratio is a ratio of categorical log-probabilities, and the entropy bonus is the
categorical entropy. Feature (state-vector) modality only.
"""

import json
import os
import time
from dataclasses import dataclass, field

import torch
from torch import nn

from ..action_table import ActionTable
from ..seeding import policy_generator, seed_everything


@dataclass(frozen=True)
class CategoricalPPOConfig:
    """Hyperparameters of the categorical PPO loop.

    Attributes:
        horizon: Rollout steps per env per iteration.
        epochs: Optimization passes over one rollout.
        minibatches: Minibatches the flattened rollout is split into.
        clip: PPO surrogate clipping range.
        gamma: Reward discount.
        lam: GAE bias-variance trade-off.
        lr: Adam learning rate.
        entropy_coef: Weight on the categorical entropy bonus.
        value_coef: Weight on the value loss.
        max_grad_norm: Gradient-norm clipping threshold.
        hidden: Trunk widths.
        activation: Trunk activation name (``elu``/``relu``/``tanh``).
    """

    horizon: int = 24
    epochs: int = 5
    minibatches: int = 4
    clip: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3.0e-4
    entropy_coef: float = 0.01
    value_coef: float = 1.0
    max_grad_norm: float = 1.0
    hidden: tuple = (256, 128, 64)
    activation: str = "elu"


def _activation(name: str) -> nn.Module:
    """Return the activation module for a config name.

    Args:
        name: ``elu``, ``relu`` or ``tanh``.

    Returns:
        The corresponding ``nn.Module``.

    Raises:
        ValueError: On an unknown activation name.
    """
    table = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}
    if name not in table:
        raise ValueError(f"unknown activation {name!r}; choose {sorted(table)}")
    return table[name]()


class CategoricalActorCritic(nn.Module):
    """Shared-trunk actor-critic whose policy head emits ``K`` action logits.

    Attributes:
        num_actions: K, the table size.
        obs_dim: State-vector width the trunk consumes.
        trunk: The shared MLP.
        pi: The ``K``-logit policy head.
        v: The scalar value head.
    """

    def __init__(self, obs_dim: int, num_actions: int,
                 hidden=(256, 128, 64), activation: str = "elu") -> None:
        """Build the trunk and the two heads.

        Args:
            obs_dim: State-vector width.
            num_actions: Number of discrete actions (table size).
            hidden: Trunk widths.
            activation: Trunk activation name.
        """
        super().__init__()
        self.num_actions = int(num_actions)
        self.obs_dim = int(obs_dim)
        layers: list[nn.Module] = []
        last = self.obs_dim
        for width in hidden:
            layers += [nn.Linear(last, int(width)), _activation(activation)]
            last = int(width)
        self.trunk = nn.Sequential(*layers)
        self.pi = nn.Linear(last, self.num_actions)
        self.v = nn.Linear(last, 1)
        # Small logits => near-uniform start, so early rollouts actually cover
        # the table instead of committing to one action.
        nn.init.orthogonal_(self.pi.weight, gain=0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v.weight, gain=1.0)
        nn.init.zeros_(self.v.bias)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the trunk once and return both heads.

        Args:
            state: ``(N, obs_dim)`` float tensor.

        Returns:
            ``(logits, values)``: ``(N, K)`` and ``(N,)``.
        """
        h = self.trunk(state)
        return self.pi(h), self.v(h).squeeze(-1)

    @torch.no_grad()
    def act(self, state: torch.Tensor, generator: torch.Generator | None = None,
            deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor,
                                                  torch.Tensor, torch.Tensor]:
        """Sample one action index per env.

        Args:
            state: ``(N, obs_dim)`` observations.
            generator: Policy-stream generator the sample is drawn from; None
                uses the global stream.
            deterministic: Take the argmax instead of sampling.

        Returns:
            ``(index (N,) long, logp (N,), entropy (N,), value (N,))``.
        """
        logits, value = self(state)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            idx = logits.argmax(dim=-1)
        else:
            idx = dist.sample() if generator is None else _sample_with(dist,
                                                                       generator)
        logp = dist.log_prob(idx)
        return idx, logp, dist.entropy(), value


def _sample_with(dist: torch.distributions.Categorical,
                 generator: torch.Generator) -> torch.Tensor:
    """Sample a categorical index from an explicit generator.

    Args:
        dist: The categorical distribution.
        generator: Torch generator to consume.

    Returns:
        ``(N,)`` sampled indices. torch's own ``dist.sample()`` has no generator
        argument, so the inverse-CDF draw is done explicitly.
    """
    probs = dist.probs
    u = torch.rand(probs.shape[:-1], generator=generator,
                   device=probs.device, dtype=probs.dtype)
    cdf = probs.cumsum(dim=-1)
    idx = (cdf < u.unsqueeze(-1)).sum(dim=-1)
    return idx.clamp(max=probs.shape[-1] - 1).long()


class DiscretePolicy:
    """TensorDict adapter so the evaluator can drive a discrete policy.

    Mirrors ``rsl_backend._RslActor`` for the continuous path: the policy sees
    the observation groups and writes the action key the env expects. The action
    is an index tensor, which ``DeepRacerEnv.step`` resolves through the table.

    Attributes:
        model: The actor-critic this policy reads.
        deterministic: Argmax (True) or sample (False).
        generator: Optional policy-stream generator for sampling.
    """

    def __init__(self, model: CategoricalActorCritic, deterministic: bool = True,
                 generator: torch.Generator | None = None) -> None:
        """Wrap a model as an evaluator actor.

        Args:
            model: The actor-critic to drive.
            deterministic: Use the argmax action (evaluation default).
            generator: Sampling stream when ``deterministic`` is False.
        """
        self.model = model
        self.deterministic = deterministic
        self.generator = generator

    def __call__(self, td):
        """Fill ``td["action"]`` with one action index per env.

        Args:
            td: Observation TensorDict with a ``state`` group.

        Returns:
            The same TensorDict, with a long ``action`` entry.
        """
        idx, _, _, _ = self.model.act(td["state"], self.generator,
                                      self.deterministic)
        td["action"] = idx
        return td


def gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
        last_value: torch.Tensor, gamma: float, lam: float) -> tuple:
    """Generalized advantage estimation over a ``(T, N)`` rollout.

    Args:
        rewards: ``(T, N)`` per-step rewards.
        values: ``(T, N)`` value estimates of the states that were stepped.
        dones: ``(T, N)`` bool, True where the episode ended after the step.
        last_value: ``(N,)`` bootstrap value of the final observation.
        gamma: Discount.
        lam: GAE lambda.

    Returns:
        ``(advantages (T, N), returns (T, N))``.
    """
    T, N = rewards.shape
    adv = torch.zeros_like(rewards)
    next_value = last_value
    running = torch.zeros(N, device=rewards.device)
    for t in reversed(range(T)):
        not_done = (~dones[t]).float()
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        running = delta + gamma * lam * not_done * running
        adv[t] = running
        next_value = values[t]
    return adv, adv + values


def _checkpoint_payload(model: CategoricalActorCritic, table: ActionTable,
                        spec, cfg: CategoricalPPOConfig) -> dict:
    """The weights-only payload the export and eval load.

    Args:
        model: Trained actor-critic.
        table: The table the policy acts over (AWS units).
        spec: The experiment spec the run came from.
        cfg: The loop config (architecture is read back from it).

    Returns:
        A dict with ``actor_state_dict`` plus the metadata an exporter needs.
    """
    return {"actor_state_dict": {k: v.detach().cpu().clone()
                                 for k, v in model.state_dict().items()},
            "num_actions": int(model.num_actions),
            "obs_dim": int(model.obs_dim),
            "hidden": list(cfg.hidden),
            "activation": cfg.activation,
            "action_table": table.to_dict(),
            "spec_id": spec.id(),
            "action_space": "discrete",
            "policy_kind": "categorical"}


def run_categorical(spec, root: str = "runs", on_eval=None,
                    early_stop: dict | None = None):
    """Train a discrete policy on ``spec``'s table and write its run record.

    Args:
        spec: A validated ``ExperimentSpec`` whose ``policy.actions`` is the
            normalized table (``ActionTable.normalized``) and whose env is
            feature modality.
        root: Runs directory root.
        on_eval: Optional ``fn(frames, metrics)`` after each eval; raise to stop.
        early_stop: Optional plateau config ``{"metric", "patience",
            "min_steps", "min_delta"}``; breaks gracefully on plateau.

    Returns:
        The run's ``EvalRecord``.

    Raises:
        ValueError: If the spec is not a feature-modality discrete spec.
    """
    from ..experiment.builder import Builder
    from ..experiment.evaluator import evaluate_policy
    from ..experiment.provenance import capture_provenance
    from ..experiment.records import EvalRecord
    from ..experiment.rsl_backend import _early_stop_hit

    if spec.policy is None or not spec.policy.actions:
        raise ValueError("run_categorical needs spec.policy.actions (a table)")
    if spec.env.modality != "feature":
        raise ValueError("the categorical PPO supports feature (state-vector) "
                         "envs; camera discrete policies are not wired")

    det_block = seed_everything(spec.seed)
    provenance = capture_provenance()  # now: the tree may change while we train
    sim = Builder(spec).sim()
    device = str(sim.device)
    run_dir = spec.run_dir(root)
    os.makedirs(run_dir, exist_ok=True)

    table = ActionTable.from_normalized(spec.policy.actions, sim.cfg["action"],
                                        sim.cfg.get("action_dr") or {})
    cfg = CategoricalPPOConfig(hidden=tuple((spec.policy.mlp or {})
                                            .get("hidden", (256, 128, 64))),
                               activation=(spec.policy.mlp or {})
                               .get("activation", "elu"))

    crn_bank = None
    crn_meta: dict = {}
    if spec.crn:
        from ..crn import BANK_FILENAME, SCHEMA_VERSION, build_scenario_bank
        crn_bank = build_scenario_bank(
            spec.seed, max(int(spec.crn_episodes), int(spec.env.num_envs)), sim)
        path = os.path.join(run_dir, BANK_FILENAME.format(seed=spec.seed))
        crn_bank.save(path)
        sim.attach_scenarios(crn_bank)
        crn_meta = {"hash": crn_bank.digest(), "path": os.path.abspath(path),
                    "episodes": crn_bank.episodes, "version": SCHEMA_VERSION}

    obs = sim.get_observations()
    model = CategoricalActorCritic(obs["state"].shape[-1], sim.num_actions,
                                   hidden=cfg.hidden,
                                   activation=cfg.activation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = policy_generator(spec.seed, device=device)

    n_envs = int(sim.num_envs)
    per_iter = n_envs * cfg.horizon
    total_iters = max(1, int(spec.total_env_steps) // per_iter)
    eval_iters = (max(1, int(spec.eval_every_steps) // per_iter)
                  if spec.eval_every_steps else 0)

    eval_history: list[dict] = []
    early_stopped = False
    metrics: dict = {"episodes": 0}
    t0 = time.perf_counter()
    done_iters = 0
    ep_rew = torch.zeros(n_envs, device=device)
    ep_count = 0
    ep_rew_sum = 0.0
    while done_iters < total_iters:
        chunk = min(eval_iters or total_iters, total_iters - done_iters)
        for _ in range(chunk):
            states, idx, logp, values, rewards, dones, raw_sum = _collect(
                sim, model, cfg, gen, device)
            with torch.no_grad():
                last_value = model(sim.get_observations()["state"])[1]
            adv, ret = gae(rewards, values, dones, last_value, cfg.gamma, cfg.lam)
            _update(model, opt, cfg, states, idx, logp, adv, ret)
            ep_rew += raw_sum
            finished = dones.any(dim=0)
            if bool(finished.any()):
                ep_rew_sum += float(ep_rew[finished].sum())
                ep_count += int(finished.sum())
                ep_rew[finished] = 0.0
        done_iters += chunk
        frames = done_iters * per_iter
        if eval_iters:
            metrics = evaluate_policy(sim, DiscretePolicy(model),
                                      scenarios=crn_bank)
            metrics["train_mean_ep_return"] = (ep_rew_sum / ep_count
                                               if ep_count else float("nan"))
            eval_history.append({"frames": frames, **metrics})
            if on_eval is not None:
                on_eval(frames, metrics)
            print(f"[cat] iter {done_iters} eval completion="
                  f"{metrics.get('completion_rate', 0):.3f}", flush=True)
            if early_stop is not None and _early_stop_hit(
                    eval_history, frames, early_stop):
                early_stopped = True
                break

    wall = time.perf_counter() - t0
    metrics = evaluate_policy(sim, DiscretePolicy(model), scenarios=crn_bank)
    frames = done_iters * per_iter
    ckpt = os.path.join(run_dir, "model.pt")
    payload = _checkpoint_payload(model, table, spec, cfg)
    try:
        torch.save(payload, ckpt)
    except Exception:            # noqa: BLE001 - never lose the run over a save
        ckpt = ""
    if ckpt:
        table.save(os.path.join(run_dir, "action_table.json"))

    record = EvalRecord(
        spec_id=spec.id(), spec=spec.to_dict(), seed=spec.seed,
        group=spec.group, variant=spec.variant, metrics=metrics,
        eval_history=eval_history, determinism=det_block, scenario_bank=crn_meta,
        kind="run_categorical", provenance=provenance,
        train={"wall_clock_s": round(wall, 1), "total_env_steps": frames,
               "steps_per_s": round(frames / max(wall, 1e-9), 1),
               "checkpoint": ckpt, "backend": "categorical_ppo",
               "num_actions": int(model.num_actions),
               "action_table": table.to_dict(),
               "policy_kind": "categorical",
               "early_stopped": early_stopped})
    record.save(run_dir)
    print(f"[cat] done: {run_dir} completion={metrics.get('completion_rate', 0):.2f}")
    return record


def _collect(sim, model, cfg: CategoricalPPOConfig, gen, device: str) -> tuple:
    """Roll ``horizon`` steps and return the tensors PPO needs.

    Args:
        sim: The DeepRacer env.
        model: The actor-critic.
        cfg: Loop config (``horizon`` and ``gamma``).
        gen: Policy-stream generator.
        device: Torch device string.

    Returns:
        ``(states, actions, logp, values, rewards, dones, raw_sum)``. States
        have shape (T, N, D), raw reward sums (N,), and other tensors (T, N).
        Rewards include the timeout bootstrap for GAE.
    """
    states, rewards, dones, logps, values, acts = ([] for _ in range(6))
    timeouts = []
    obs = sim.get_observations()["state"].clone()
    for _ in range(cfg.horizon):
        with torch.no_grad():
            idx, logp, _ent, value = model.act(obs, gen)
            _, rew, done, extras = sim.step(idx)
            next_obs = sim.get_observations()["state"].clone()
        # A terminal can coincide with the cap. Use the pre-reset flags so
        # success and failure still end the return on that step.
        timeout = extras.get("time_outs")
        if timeout is None:
            timeout = torch.zeros_like(done, dtype=torch.bool)
        else:
            timeout = timeout.to(device=device, dtype=torch.bool, copy=True)
            info = getattr(sim, "step_info", {})
            for key in ("success", "offtrack", "flipped", "nonfinite"):
                if key in info:
                    timeout &= ~info[key]
        timeouts.append(timeout)
        states.append(obs)
        rewards.append(rew.clone())  # The simulator reuses rew_buf.
        dones.append(done.clone())
        logps.append(logp)
        values.append(value)
        acts.append(idx)
        obs = next_obs
    raw = torch.stack(rewards)
    estimates = torch.stack(values)
    # Match rsl-rl PPO's pre-step value. Keep done set to cut GAE at reset.
    targets = raw + cfg.gamma * (estimates * torch.stack(timeouts))
    return (torch.stack(states), torch.stack(acts), torch.stack(logps),
            estimates, targets, torch.stack(dones).bool(), raw.sum(dim=0))


def _update(model, opt, cfg: CategoricalPPOConfig, states, actions, old_logp,
            adv, ret) -> dict:
    """Run clipped-surrogate PPO on one flattened rollout.

    Args:
        model: The actor-critic (updated in place).
        opt: Its Adam optimizer.
        cfg: Loop config.
        states: ``(T, N, D)`` observations the actions were taken on.
        actions: ``(T, N)`` action indices.
        old_logp: ``(T, N)`` log-probabilities of those actions.
        adv: ``(T, N)`` advantages.
        ret: ``(T, N)`` returns.

    Returns:
        Diagnostics: policy loss, value loss, entropy and approximate KL.
    """
    D = states.shape[-1]
    flat_s = states.reshape(-1, D)
    flat_a = actions.reshape(-1)
    flat_logp = old_logp.reshape(-1)
    flat_adv = adv.reshape(-1)
    flat_ret = ret.reshape(-1)
    # Advantage normalization is standard PPO and keeps the surrogate's scale
    # comparable across env counts (a 16-env run and a 1024-env run).
    flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
    total = flat_a.shape[0]
    mb = max(1, total // max(1, cfg.minibatches))
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
             "approx_kl": 0.0}
    n_upd = 0
    for _ in range(cfg.epochs):
        order = torch.randperm(total, device=flat_a.device)
        for start in range(0, total, mb):
            sel = order[start:start + mb]
            logits, v = model(flat_s[sel])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(flat_a[sel])
            entropy = dist.entropy().mean()
            ratio = torch.exp(logp - flat_logp[sel])
            surr1 = ratio * flat_adv[sel]
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * flat_adv[sel]
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = ((v - flat_ret[sel]) ** 2).mean()
            loss = (policy_loss + cfg.value_coef * value_loss
                    - cfg.entropy_coef * entropy)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                stats["policy_loss"] += float(policy_loss)
                stats["value_loss"] += float(value_loss)
                stats["entropy"] += float(entropy)
                stats["approx_kl"] += float((flat_logp[sel] - logp).mean())
            n_upd += 1
    if n_upd:
        for k in stats:
            stats[k] /= n_upd
    return stats


__all__ = ["CategoricalActorCritic", "CategoricalPPOConfig", "DiscretePolicy",
           "gae", "run_categorical"]
