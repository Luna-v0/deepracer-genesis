"""Charges every halt a price that follows the policy's own halts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from experiments.reward_test_2.rewards import LAP_M
from experiments.reward_test_2.rewards import halt_price
from experiments.wrapped_env import WrappedEnv

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tensordict import TensorDict

    from deepracer_genesis.envs.deepracer_env import VectorDeepRacerEnv

KEPT = 0.98  # of the older halts and laps, at every iteration
START = (1.0, 0.0)  # halts and laps before the training


class AdaptivePrice(WrappedEnv):
    """Takes the price of a halt from the reward; the simulator itself must charge nothing.

    Car n belongs to policy n % policies, as in ``shared_training``.

    Attributes:
        simulator: Knows how each car's last decision ended.
        now: ``(policies, 2)`` halts, and laps of ``LAP_M``, in this iteration.
        sums: ``(policies, 2)`` the same for all earlier iterations; older ones count less.
        prices: ``(policies,)`` laps that a halt costs in this iteration.
        history: For each policy its ``sums`` from the start to this iteration.
    """

    def __init__(
        self, sim: WrappedEnv, simulator: VectorDeepRacerEnv, policies: int
    ) -> None:
        super().__init__(sim)
        self.simulator = simulator
        self.now = torch.zeros((policies, 2), device=self.device)
        self.continue_from([[START]] * policies, 0)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        observations, reward, done, extras = self.sim.step(actions)
        info = self.simulator.step_info
        valid = ~info["nonfinite"]  # a broken simulation earns and costs nothing
        halted = valid & (info["offtrack"] | info["flipped"] | info["stalled"])
        driven = info["progress_delta"].where(valid, 0.0) / LAP_M
        policies = len(self.prices)
        cars = torch.stack((halted.float(), driven), dim=1)
        self.now = self.now + cars.view(-1, policies, 2).sum(0)
        price = self.prices.repeat(self.num_envs // policies)
        return observations, reward - price * halted, done, extras

    def end_iteration(self) -> None:
        """Sets the prices of the next iteration from the halts and laps until now."""
        self.set_sums(KEPT * self.sums + self.now.clamp(min=0))
        self.now = self.now * 0
        for past, sums in zip(self.history, self.sums.tolist(), strict=True):
            past.append(sums)

    def set_sums(self, sums: torch.Tensor) -> None:
        """Takes new sums and calculates the prices from them.

        Args:
            sums: ``(policies, 2)`` halts and laps.
        """
        self.sums = sums
        self.prices = halt_price(sums[:, 0] / sums.sum(1))

    def continue_from(
        self, history: Sequence[Sequence[Sequence[float]]], iteration: int
    ) -> None:
        """Takes over the sums of an interrupted training.

        Args:
            history: The saved ``history``.
            iteration: How many iterations are done.
        """
        self.history = [list(past[: iteration + 1]) for past in history]
        newest = [past[-1] for past in self.history]
        self.set_sums(torch.tensor(newest, device=self.device))
