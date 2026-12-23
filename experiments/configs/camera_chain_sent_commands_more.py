"""Driving from pictures at 2.0 m/s, and at 1.0 m/s with four remembered commands.

It takes no turn on the GPU: it may run next to a camera training, which leaves the GPU mostly free.
"""

from __future__ import annotations

from experiments.camera_chain import run_chain_tests
from experiments.configs.camera_chain_sent_commands import FOUR
from experiments.configs.camera_chain_sent_commands import correction
from experiments.configs.camera_chain_sent_commands import rule
from experiments.configs.camera_chain_sent_commands import tests
from experiments.configs.camera_chain_sent_commands import whole

PARALLEL = 2

if __name__ == "__main__":
    run_chain_tests(
        [
            *tests(FOUR, 2.0, (correction, whole), tuple(rule(2.0))),
            *tests(FOUR, 1.0, (correction, whole)),
        ],
        PARALLEL,
    )
