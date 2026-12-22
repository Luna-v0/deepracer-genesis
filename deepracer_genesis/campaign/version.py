"""The code a campaign was created with, and why other code may not join it (pure)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CodeVersion:
    """The two commits and the campaign file a worker runs.

    Attributes:
        genesis_sha: Commit of deepracer_genesis, or None if unknown.
        genesis_dirty: Whether its checkout has uncommitted changes (None: unknown).
        driver_sha: Commit of the repo holding the campaign file, or None.
        driver_dirty: Whether that checkout has uncommitted changes (None: unknown).
        campaign_sha256: Hash of the campaign file's bytes.
    """

    genesis_sha: str | None
    genesis_dirty: bool | None
    driver_sha: str | None
    driver_dirty: bool | None
    campaign_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CodeVersion:
        return cls(**{name: data[name] for name in cls.__dataclass_fields__})


def refusals(
    actual: CodeVersion,
    expected: CodeVersion | None = None,
    *,
    allow_dirty: bool = False,
) -> list[str]:
    """Every reason this code may not create (no `expected`) or join a campaign.

    Args:
        actual: The code of this process.
        expected: The code stored when the campaign was created.
        allow_dirty: Accept uncommitted changes (recorded in the campaign).

    Returns:
        Human-readable reasons; empty when the code may run.
    """
    reasons = []
    for label, sha, dirty in (
        ("deepracer_genesis", actual.genesis_sha, actual.genesis_dirty),
        ("campaign repo", actual.driver_sha, actual.driver_dirty),
    ):
        if sha is None:
            reasons.append(f"{label}: commit unknown")
        if dirty is not False and not allow_dirty:
            reasons.append(f"{label}: tree is dirty (or its state is unknown)")
    if expected is None:
        return reasons
    for label, field in (
        ("deepracer_genesis commit", "genesis_sha"),
        ("campaign repo commit", "driver_sha"),
        ("campaign file hash", "campaign_sha256"),
    ):
        mine, theirs = getattr(actual, field), getattr(expected, field)
        if mine != theirs:
            reasons.append(f"{label} differs: this worker {mine}, campaign {theirs}")
    return reasons
