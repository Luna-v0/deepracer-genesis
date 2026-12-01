"""Discrete (action-table) experiments: AWS-units table, categorical PPO.

A discrete policy emits an index into an authored `(steer_deg, speed_mps)`
table instead of a continuous `[steer, throttle]` pair. `run()` dispatches such
a spec to the categorical PPO in `algorithms/categorical_ppo.py` (rsl-rl's
policies are continuous only); everything downstream of `env.step` — domain
randomization, the off-track predicate, telemetry — is unchanged.

Run one::

    python examples/discrete_actions.py
    python -m deepracer_genesis.experiment examples.discrete_actions:DiscreteFeature

See docs/concepts/action-space.md for the table rules, the throttle deadband
interaction, the quantisation evaluator and the ONNX contract.
"""

from deepracer_genesis.action_table import aws_style_table
from deepracer_genesis.experiment import (
    Experiment,
    FeatureEnvironment,
    PPO,
    VectorPolicy,
)


class DiscreteFeature(Experiment):
    """AWS-style 5x3 table on the feature track, categorical PPO.

    Attributes:
        steer_bins: Odd number of steering bins over +-30 deg (5 here).
        speeds_mps: Speeds in m/s; all must be reachable through the spec's
            throttle law (the default sim map has no deadband).
        total_env_steps: Training budget.
    """

    steer_bins: int = 5
    speeds_mps: tuple = (0.6, 1.0, 1.5)
    total_env_steps: int = 120_000
    eval_every_steps: int = 40_000
    group: str = "discrete"
    variant: str = "table-5x3"

    def pipeline(self):
        """Feature env on reinvent_base + a validated 5x3 table + PPO.

        Returns:
            The `>>` stage chain (built by ``Experiment.spec``).
        """
        table = aws_style_table(self.steer_bins, self.speeds_mps)
        return (FeatureEnvironment(tracks=("reinvent_base",), num_envs=16,
                                   episode_length_s=30.0)
                >> VectorPolicy(actions=table) >> PPO())


if __name__ == "__main__":
    record = DiscreteFeature().run()
    print(f"completion={record.metrics.get('completion_rate', 0):.3f} "
          f"progress={record.metrics.get('mean_progress_m', 0):.1f} m "
          f"K={record.train.get('num_actions')}")
