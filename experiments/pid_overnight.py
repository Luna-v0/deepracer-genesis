"""Overnight PID A/B on the feature front: does an output controller help?

Four arms share everything except the ``control`` slice: ``none``,
``pid-steer`` (lateral-error PID added to the policy's steering), ``pid-speed``
(PID tracking the policy's commanded speed, with deadband compensation and a
rate limit) and ``pid-both``. Every arm trains on the same two tracks under the
same calibrated actuation DR (stock throttle curve + friction deadband +
steering asymmetry) so the only difference is the controller.

Run one arm with::

    python -m deepracer_genesis.experiment experiments.pid_overnight:PIDAB \
        --set arm=pid-steer --set seed=0 --root runs/pid_overnight
"""

from deepracer_genesis.experiment import (
    PPO,
    DomainRandomizationActions,
    Evaluation,
    Experiment,
    FeatureEnvironment,
    OutputControl,
    Pipeline,
    VectorPolicy,
)

#: The controller each arm switches on. An empty dict = the loop at its
#: documented defaults (deepracer_genesis/control/schema.py).
ARMS: dict[str, dict | None] = {
    "none": None,
    "pid-steer": {"steer": {}},
    "pid-speed": {"speed": {}},
    "pid-both": {"steer": {}, "speed": {}},
}


class PIDAB(Experiment):
    """One arm of the PID A/B; identical except for the control stage.

    Attributes:
        arm: The arm name, one of :data:`ARMS`.
        num_envs: Parallel envs (1024 keeps the feature front near 40k steps/s).
        total_env_steps: Training budget per arm (bounded; ~2-3 minutes).
        eval_every_steps: Periodic-eval cadence.
        holdout: Whether to run the out-of-loop per-track holdout eval. The
            holdout tracks are short enough (19.5 m, 17.4 m) that a lap fits a
            30 s episode at the trained speed; Spain_track (60 m) does not, and
            read 0% for every arm in the first pass.
        group: Run-grouping tag naming the runs/<group>/ folder.
        seed: Seed of this replicate.
    """

    arm = "none"
    holdout = True          # out-of-loop per-track eval (off for timing probes)
    num_envs = 1024
    total_env_steps = 6_000_000
    eval_every_steps = 1_000_000
    group = "pid_overnight"
    seed = 0
    variant = None

    def pipeline(self) -> Pipeline:
        """Build the arm's stage chain.

        Returns:
            The feature env, policy, calibrated action DR, optional control
            stage and the holdout eval.
        """
        stages = [
            FeatureEnvironment(
                num_envs=self.num_envs,
                backend="gpu",
                tracks=("reinvent_base", "donut_track"),
                random_start=True,
            ),
            VectorPolicy(),
            DomainRandomizationActions(
                # calibrated actuation (docs/reference/calibration.md): the
                # stock node's throttle law, the measured friction deadband and
                # the measured left/right steering pull. Timing DR is left out
                # of this A/B: the controller sits ahead of the timing queue and
                # cannot compensate it, so it would only add variance.
                throttle_scale=0.45,
                throttle_deadband=0.35,
                steer_asym_ratio_range=(1.0 / 1.7, 1.7),
                steer_asym_trim=0.12,
                steer_asym_symmetric_frac=0.2,
            ),
            PPO(),
            Evaluation(
                real_tracks=(("Oval_track", "Bowtie_track") if self.holdout else ()),
                eval_num_envs=64, telemetry_envs=64, charts=False),
        ]
        ctl = ARMS[self.arm]
        if ctl is not None:
            stages.insert(3, OutputControl(**ctl))
        return Pipeline(stages)

    def spec(self):
        """Name the run after its arm so the ledger reads arm-by-arm.

        Returns:
            The built spec with ``variant`` set to the arm name.
        """
        spec = super().spec()
        from dataclasses import replace
        return replace(spec, variant=self.variant or self.arm)
