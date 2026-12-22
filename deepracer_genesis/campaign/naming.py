"""Study names: `<campaign>.search.<pipeline>.r<round>` (pure)."""

from __future__ import annotations

import re
from dataclasses import dataclass

_NAME = re.compile(r"[A-Za-z0-9_-]+")


def check_name(name: str) -> str:
    """Return `name` if it can be part of a study name.

    Raises:
        ValueError: If it is empty or holds anything but letters, digits, _ and -.
    """
    if not _NAME.fullmatch(name):
        raise ValueError(f"{name!r}: use only letters, digits, '_' and '-'")
    return name


@dataclass(frozen=True, order=True)
class StudyKey:
    """Which campaign, pipeline and round a search study belongs to."""

    campaign: str
    pipeline: str
    round: int

    def __str__(self) -> str:
        return f"{self.campaign}.search.{self.pipeline}.r{self.round}"


def study_name(campaign: str, pipeline: str, round_: int) -> str:
    """The study name of one pipeline in one round.

    Raises:
        ValueError: If a part is not a valid name or the round is negative.
    """
    if round_ < 0:
        raise ValueError(f"round must be >= 0, got {round_}")
    return str(StudyKey(check_name(campaign), check_name(pipeline), round_))


def parse_study_name(name: str) -> StudyKey | None:
    """The key of a search study name, or None if `name` is not one."""
    match = re.fullmatch(r"([A-Za-z0-9_-]+)\.search\.([A-Za-z0-9_-]+)\.r(\d+)", name)
    if match is None:
        return None
    return StudyKey(match[1], match[2], int(match[3]))


def search_prefix(campaign: str) -> str:
    """The prefix shared by every search study of a campaign."""
    return f"{check_name(campaign)}.search."
