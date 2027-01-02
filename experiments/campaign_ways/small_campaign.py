"""The campaign of question 1 in small: does everything work together on the graphics card?

About two hours, after ``prepare.py``. A tenth of the driving steps and one try per method, so the
scores mean nothing.
"""

from __future__ import annotations

from dataclasses import replace

from deepracer_genesis.campaign.report import show_status
from deepracer_genesis.campaign.worker import run_worker
from experiments.campaign_ways.question_1 import CAMPAIGN
from experiments.campaign_ways.question_1 import METHODS

SMALL_CAMPAIGN = replace(
    CAMPAIGN,
    name="question_1_small_4_groups",
    database="sqlite:///runs/question_1_small_4_groups.sqlite",
    # As many tries as train together: 1 end-to-end, 3 copies, 1 reader.
    methods={name: replace(method, tries=method.together) for name, method in METHODS.items()},
    search_steps=CAMPAIGN.search_steps // 10,
    checks=3,
)


if __name__ == "__main__":
    run_worker(SMALL_CAMPAIGN)
    show_status(SMALL_CAMPAIGN)
