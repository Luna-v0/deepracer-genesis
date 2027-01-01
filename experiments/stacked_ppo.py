"""rsl-rl's PPO for many separate policies at once.

The policies never mix: each has its own weights, input statistics, learning rate and cars.
Only the arithmetic is shared, so the GPU does one large operation instead of many small ones.
Tensors here start with ``(policies, cars, ...)``.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from math import log
from math import pi
from typing import TYPE_CHECKING

import torch
from torch.nn import Linear
from torch.nn import ReLU
from torch.nn.utils import parameters_to_vector

if TYPE_CHECKING:
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

LEARNING_RATES = (1e-5, 1e-2)  # the limits that rsl-rl's adaptive schedule keeps
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
SMALLEST_STD = 1e-6


class StackedNetwork:
    """The same network once per policy, with separate weights and input statistics.

    Attributes:
        weights: ``(policies, numbers)``: all weights of each policy in one row.
    """

    def __init__(self, models: Sequence[MLPModel]) -> None:
        if not all(isinstance(part, Linear | ReLU) for part in models[0].mlp):
            raise ValueError("Only linear layers with ReLU between them can be stacked")
        self.models = models
        self.groups = models[0].obs_groups
        self.shapes = {name: value.shape for name, value in models[0].named_parameters()}
        rows = [parameters_to_vector(model.parameters()) for model in models]
        self.weights = torch.stack(rows).detach().requires_grad_()
        self.mean = torch.stack([model.obs_normalizer._mean for model in models])
        self.variance = torch.stack([model.obs_normalizer._var for model in models])
        self.eps = models[0].obs_normalizer.eps
        self.seen = 0  # inputs per policy that the statistics cover

    def named_weights(self) -> dict[str, torch.Tensor]:
        """Cuts the rows into layers, each ``(policies, *shape)``."""
        parts = self.weights.split([shape.numel() for shape in self.shapes.values()], dim=1)
        return {
            name: part.reshape(-1, *shape)
            for (name, shape), part in zip(self.shapes.items(), parts, strict=True)
        }

    def inputs(self, seen: TensorDict) -> torch.Tensor:
        """Joins the observation groups that this network reads."""
        return torch.cat([seen[group] for group in self.groups], dim=-1)

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return linear_layers(self.scaled(inputs), self.named_weights())

    def scaled(self, inputs: torch.Tensor) -> torch.Tensor:
        """Scales inputs with each policy's running mean and variance."""
        return (inputs - self.mean) / (self.variance.sqrt() + self.eps)

    def update_statistics(self, inputs: torch.Tensor) -> None:
        """Adds new inputs to each policy's running mean and variance."""
        self.seen += inputs.shape[1]
        rate = inputs.shape[1] / self.seen
        variance, mean = torch.var_mean(inputs, dim=1, unbiased=False, keepdim=True)
        change = mean - self.mean
        self.mean += rate * change
        self.variance += rate * (variance - self.variance + change * (mean - self.mean))

    def state(self, policy: int) -> dict[str, torch.Tensor | int]:
        """Copies what one policy has learned so far."""
        return {
            "weights": self.weights[policy].detach().clone(),
            "mean": self.mean[policy].clone(),
            "variance": self.variance[policy].clone(),
            "seen": self.seen,
        }

    @torch.no_grad()
    def restore(self, states: Sequence[dict]) -> None:
        """Continues from saved states, one per policy."""
        self.weights.copy_(torch.stack([state["weights"] for state in states]))
        self.mean = torch.stack([state["mean"] for state in states])
        self.variance = torch.stack([state["variance"] for state in states])
        self.seen = states[0]["seen"]

    @torch.no_grad()
    def copy_back(self) -> None:
        """Writes the weights and statistics into the models, so that rsl-rl can save them."""
        named = self.named_weights()
        for policy, model in enumerate(self.models):
            for name, parameter in model.named_parameters():
                parameter.copy_(named[name][policy])
            model.obs_normalizer._mean.copy_(self.mean[policy])
            model.obs_normalizer._var.copy_(self.variance[policy])
            model.obs_normalizer._std.copy_(self.variance[policy].sqrt())
            model.obs_normalizer.count.fill_(self.seen)


def linear_layers(value: torch.Tensor, named: dict[str, torch.Tensor]) -> torch.Tensor:
    """Sends inputs through the linear layers of every policy, with ReLU between them.

    Args:
        value: ``(policies, cars, inputs)``.
        named: From ``StackedNetwork.named_weights``; only the layers of "mlp" are used.
    """
    layers = [
        name.removesuffix(".weight")
        for name in named
        if name.startswith("mlp.") and name.endswith(".weight")
    ]
    for layer in layers:
        value = torch.baddbmm(named[f"{layer}.bias"][:, None], value, named[f"{layer}.weight"].mT)
        if layer != layers[-1]:
            value = value.relu()
    return value


ExtraLoss = Callable[[StackedNetwork, torch.Tensor, torch.Tensor], torch.Tensor]


class StackedAdam:
    """Adam with one learning rate per policy, after limiting each policy's gradient."""

    def __init__(self, weights: torch.Tensor, max_grad_norm: torch.Tensor) -> None:
        """Starts with empty averages.

        Args:
            weights: ``(policies, numbers)`` weights that the steps will move.
            max_grad_norm: ``(policies, 1)`` largest length of each policy's gradient.
        """
        self.weights = weights
        self.max_grad_norm = max_grad_norm
        self.average = torch.zeros_like(weights)
        self.average_square = torch.zeros_like(weights)
        self.steps = 0

    @torch.no_grad()
    def step(self, gradient: torch.Tensor, rates: torch.Tensor) -> None:
        """Moves the weights once.

        Args:
            gradient: Gradient of the loss, of the same shape as the weights.
            rates: ``(policies, 1)`` learning rates.
        """
        self.steps += 1
        norm = gradient.norm(dim=1, keepdim=True)
        gradient = gradient * (self.max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
        first, second = ADAM_BETAS
        self.average.lerp_(gradient, 1 - first)
        self.average_square.mul_(second).addcmul_(gradient, gradient, value=1 - second)
        size = (self.average_square / (1 - second**self.steps)).sqrt() + ADAM_EPS
        self.weights -= rates * (self.average / (1 - first**self.steps)) / size

    def state(self, policy: int) -> dict[str, torch.Tensor | int]:
        """Copies one policy's running averages."""
        return {
            "average": self.average[policy].clone(),
            "average_square": self.average_square[policy].clone(),
            "steps": self.steps,
        }

    def restore(self, states: Sequence[dict]) -> None:
        """Continues from saved states, one per policy."""
        self.average = torch.stack([state["average"] for state in states])
        self.average_square = torch.stack([state["average_square"] for state in states])
        self.steps = states[0]["steps"]


@dataclass
class Rollout:
    """What the cars did since the last update; each tensor starts with ``(steps, policies, cars)``.

    Attributes:
        actor_inputs: What the policies saw.
        critic_inputs: What the critics saw.
        actions: Policy outputs, with noise.
        means: Policy outputs without noise.
        log_probs: How likely the noisy outputs were.
        values: What the critics expected.
        rewards: Rewards, with the expected rest added where only the time ran out.
        dones: 1 where an episode ended.
    """

    actor_inputs: torch.Tensor
    critic_inputs: torch.Tensor
    actions: torch.Tensor
    means: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor


@dataclass
class PpoNumbers:
    """PPO's settings that may differ between policies, ``(policies, 1)`` each.

    Attributes:
        learning_rate: Learning rate at the start.
        clip: How far an update may change the chance of an action, and a critic's answer.
        gamma: How much the next step's reward counts compared with this one's.
        lam: How far advantages look ahead: 0 is one step, 1 is to the end.
        entropy: Bonus for keeping the action noise large.
        value_weight: Weight of the critic's error in the loss.
        wanted_kl: Change per update that the learning rate aims at.
        max_grad_norm: Largest length of the gradient.
    """

    learning_rate: torch.Tensor
    clip: torch.Tensor
    gamma: torch.Tensor
    lam: torch.Tensor
    entropy: torch.Tensor
    value_weight: torch.Tensor
    wanted_kl: torch.Tensor
    max_grad_norm: torch.Tensor

    @classmethod
    def of(cls, algorithms: Sequence[PPO], like: torch.Tensor) -> PpoNumbers:
        """Reads the settings of rsl-rl algorithms.

        Args:
            algorithms: One per policy.
            like: Tensor whose device and number type to use.
        """
        rows = [
            (
                ppo.learning_rate, ppo.clip_param, ppo.gamma, ppo.lam, ppo.entropy_coef,
                ppo.value_loss_coef, ppo.desired_kl, ppo.max_grad_norm,
            )
            for ppo in algorithms
        ]
        return cls(*like.new_tensor(rows).T[..., None])


class StackedPpo:
    """Trains many policies side by side with the settings of their rsl-rl algorithms.

    The policies may differ in everything that ``PpoNumbers`` lists.

    Attributes:
        numbers: The settings that may differ.
        actor: The policies' networks.
        critic: The networks that estimate how good a situation is.
        rates: ``(policies, 1)`` learning rates; each adapts to its own policy.
        picks: The part from ``minibatches`` that the policies learn from now.
        extra_loss: Adds something to every policy's loss, or None. It gets the policies'
            networks, their inputs and their outputs for these, and gives ``(policies,)``.
    """

    extra_loss: ExtraLoss | None = None

    def __init__(self, algorithms: Sequence[PPO]) -> None:
        self.epochs, self.batches = shared_settings(algorithms)
        self.policies = len(algorithms)
        self.actor = self.stack_actors([algorithm.actor for algorithm in algorithms])
        self.critic = self.stack_critics([algorithm.critic for algorithm in algorithms])
        self.numbers = PpoNumbers.of(algorithms, self.actor.weights)
        limit = self.numbers.max_grad_norm
        self.optimizers = [StackedAdam(net.weights, limit) for net in (self.actor, self.critic)]
        self.rates = self.numbers.learning_rate
        storage = algorithms[0].storage
        self.steps, self.cars = storage.num_transitions_per_env, storage.num_envs
        self.rollout = self._empty_rollout(storage.actions.shape[-1])
        self.step = 0

    def stack_actors(self, models: Sequence[MLPModel]) -> StackedNetwork:
        """Joins the policies' networks; for networks that are more than linear layers."""
        return StackedNetwork(models)

    def stack_critics(self, models: Sequence[MLPModel]) -> StackedNetwork:
        """Joins the critics' networks."""
        return StackedNetwork(models)

    def minibatches(self) -> Iterator[torch.Tensor]:
        """Shuffles the stored steps and cuts them into parts, once for all policies.

        Their data have nothing in common, so one shuffle links nothing. A step of a car has the
        number step * cars + car.
        """
        everything = self.steps * self.cars
        yield from torch.randperm(everything, device=self.rates.device).chunk(self.batches)

    def means(self, inputs: torch.Tensor) -> torch.Tensor:
        """Gives the policies' outputs for one part from ``minibatches``."""
        return self.actor(inputs)

    def _empty_rollout(self, action_size: int) -> Rollout:
        def empty(*last: int) -> torch.Tensor:
            shape = (self.steps, self.policies, self.cars, *last)
            return torch.zeros(shape, device=self.actor.weights.device)

        return Rollout(
            actor_inputs=empty(self.actor.mean.shape[-1]),
            critic_inputs=empty(self.critic.mean.shape[-1]),
            actions=empty(action_size),
            means=empty(action_size),
            log_probs=empty(),
            values=empty(),
            rewards=empty(),
            dones=empty(),
        )

    def by_policy(self, values: torch.Tensor) -> torch.Tensor:
        """Sorts ``(all cars, ...)`` into ``(policies, cars, ...)``.

        Car n belongs to policy n % policies.
        """
        return values.unflatten(0, (self.cars, self.policies)).transpose(0, 1)

    def std(self) -> torch.Tensor:
        """The policies' action noise, ``(policies, 1, actions)``."""
        return self.actor.named_weights()["distribution.std_param"][:, None].clamp(SMALLEST_STD)

    def act(self, seen: TensorDict) -> torch.Tensor:
        """Chooses noisy commands for all cars of the simulator and remembers them.

        Args:
            seen: What every car sees now.
        """
        memory, now = self.rollout, self.step
        memory.actor_inputs[now] = self.by_policy(self.actor.inputs(seen))
        memory.critic_inputs[now] = self.by_policy(self.critic.inputs(seen))
        mean, std = self.actor(memory.actor_inputs[now]), self.std()
        actions = torch.normal(mean, std.expand_as(mean))
        memory.means[now], memory.actions[now] = mean, actions
        memory.log_probs[now] = log_prob(actions, mean, std)
        memory.values[now] = self.critic(memory.critic_inputs[now]).squeeze(-1)
        return actions.transpose(0, 1).flatten(0, 1)

    def remember(
        self, seen: TensorDict, reward: torch.Tensor, done: torch.Tensor, time_outs: torch.Tensor
    ) -> None:
        """Stores the result of a step.

        Args:
            seen: What every car sees after the step.
            reward: Reward of every car.
            done: Whether each car's episode ended.
            time_outs: Whether it ended only because the time was up.
        """
        memory, now = self.rollout, self.step
        self.actor.update_statistics(self.by_policy(self.actor.inputs(seen)))
        self.critic.update_statistics(self.by_policy(self.critic.inputs(seen)))
        rest = self.numbers.gamma * memory.values[now] * self.by_policy(time_outs)
        memory.rewards[now] = self.by_policy(reward) + rest
        memory.dones[now] = self.by_policy(done).float()
        self.step += 1

    @torch.no_grad()
    def returns_and_advantages(self, seen: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        """Works out how much better than expected each step went.

        Args:
            seen: What every car sees after the last step.

        Returns:
            Returns and normalised advantages, ``(steps, policies, cars)`` each.
        """
        memory, gamma = self.rollout, self.numbers.gamma
        next_value = self.critic(self.by_policy(self.critic.inputs(seen))).squeeze(-1)
        advantage = torch.zeros_like(next_value)
        advantages = torch.zeros_like(memory.values)
        for step in reversed(range(self.steps)):
            goes_on = 1.0 - memory.dones[step]
            surprise = memory.rewards[step] + goes_on * gamma * next_value - memory.values[step]
            advantage = surprise + goes_on * gamma * self.numbers.lam * advantage
            advantages[step] = advantage
            next_value = memory.values[step]
        spread, mean = torch.std_mean(advantages, dim=(0, 2), keepdim=True)
        return advantages + memory.values, (advantages - mean) / (spread + 1e-8)

    def learn(self, seen: TensorDict) -> None:
        """Improves every policy with the stored steps, then forgets them.

        Args:
            seen: What every car sees after the last step.
        """
        returns, advantages = self.returns_and_advantages(seen)
        memory = self.rollout
        data = [
            values.transpose(0, 1).flatten(1, 2)
            for values in (memory.actor_inputs, memory.critic_inputs, memory.actions, memory.means,
                           memory.log_probs, memory.values, returns, advantages)
        ]
        old_std = self.std().detach()
        parts = list(self.minibatches())  # the same parts in every epoch
        for _ in range(self.epochs):
            for self.picks in parts:
                self._improve(old_std, *(values[:, self.picks] for values in data))
        self.step = 0

    def _improve(
        self,
        old_std: torch.Tensor,
        actor_inputs: torch.Tensor,
        critic_inputs: torch.Tensor,
        actions: torch.Tensor,
        old_means: torch.Tensor,
        old_log_probs: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
    ) -> None:
        clip = self.numbers.clip
        mean, std = self.means(actor_inputs), self.std()
        values = self.critic(critic_inputs).squeeze(-1)
        self._adapt_rates(gaussian_kl(old_means, old_std, mean.detach(), std.detach()))

        ratio = torch.exp(log_prob(actions, mean, std) - old_log_probs)
        gain = torch.min(advantages * ratio, advantages * ratio.clamp(1 - clip, 1 + clip))
        near = old_values + (values - old_values).clamp(-clip, clip)
        value_loss = torch.max((values - returns) ** 2, (near - returns) ** 2)
        entropy = (0.5 + 0.5 * log(2 * pi) + std.log()).sum(-1)
        per_policy = (
            -gain.mean(1)
            + self.numbers.value_weight[:, 0] * value_loss.mean(1)
            - self.numbers.entropy[:, 0] * entropy.mean(1)
        )
        if self.extra_loss is not None:
            per_policy = per_policy + self.extra_loss(self.actor, actor_inputs, mean)
        # A policy's loss depends on its own weights only, so the sum keeps gradients apart.
        networks = (self.actor.weights, self.critic.weights)
        for optimizer, gradient in zip(
            self.optimizers, torch.autograd.grad(per_policy.sum(), networks), strict=True
        ):
            optimizer.step(gradient, self.rates)

    def _adapt_rates(self, change: torch.Tensor) -> None:
        """Slows down policies that changed too much, and speeds up those that hardly changed."""
        change, wanted = change.mean(1, keepdim=True), self.numbers.wanted_kl
        slowest, fastest = LEARNING_RATES
        slower = (self.rates / 1.5).clamp(min=slowest)
        faster = (self.rates * 1.5).clamp(max=fastest)
        rates = torch.where((change < wanted / 2) & (change > 0), faster, self.rates)
        self.rates = torch.where(change > wanted * 2, slower, rates)

    def state(self, policy: int) -> dict:
        """Copies everything that one policy needs to continue later, also in another group."""
        parts = (self.actor, self.critic, *self.optimizers)
        return {"parts": [part.state(policy) for part in parts], "rate": self.rates[policy].clone()}

    def restore(self, states: Sequence[dict]) -> None:
        """Continues from saved states.

        Args:
            states: One result of ``state`` per policy, all saved after the same iteration.
        """
        parts = (self.actor, self.critic, *self.optimizers)
        for place, part in enumerate(parts):
            part.restore([state["parts"][place] for state in states])
        self.rates = torch.stack([state["rate"] for state in states])

    def copy_back(self) -> None:
        """Writes the trained networks into the rsl-rl models."""
        self.actor.copy_back()
        self.critic.copy_back()


def shared_settings(algorithms: Sequence[PPO]) -> tuple[int, int]:
    """Reads the settings that must be the same for all policies of a stack.

    Args:
        algorithms: One per policy.

    Returns:
        How often each step is learned from, and in how many parts.

    Raises:
        ValueError: If the policies differ in them.
    """
    found = {(ppo.num_learning_epochs, ppo.num_mini_batches) for ppo in algorithms}
    if len(found) > 1:
        raise ValueError(f"Policies that learn together need equal epochs and batches: {found}")
    return found.pop()


def log_prob(actions: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """How likely these actions are under Gaussian noise, summed over the commands."""
    return (-0.5 * ((actions - mean) / std) ** 2 - std.log() - 0.5 * log(2 * pi)).sum(-1)


def gaussian_kl(
    old_mean: torch.Tensor, old_std: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """How far the new action noise moved from the old one, summed over the commands."""
    ratio = (old_std / std) ** 2
    return 0.5 * (ratio + ((old_mean - mean) / std) ** 2 - 1 - ratio.log()).sum(-1)
