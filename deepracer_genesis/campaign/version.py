"""Compare a worker's code with the version stored in the database."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CodeVersion:
    """The two commits and the campaign file a worker runs.

    Attributes:
        genesis_sha: Commit of deepracer_genesis, or None if unknown.
        genesis_dirty: Whether the Genesis checkout has changes, or None if unknown.
        config_repo_sha: Commit of the repo holding the campaign file, or None if unknown.
        config_repo_dirty: Whether the config repo has changes, or None if unknown.
        campaign_sha256: Hash of the campaign file's bytes.
    """

    genesis_sha: str | None
    genesis_dirty: bool | None
    config_repo_sha: str | None
    config_repo_dirty: bool | None
    campaign_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this version for Optuna's study attributes."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CodeVersion:
        """Reconstruct a version recorded in a search study.

        Args:
            data: The study's JSON-decoded "code" attribute.

        Returns:
            The expected code version.

        Raises:
            TypeError: If a field is missing or unknown.
        """
        return cls(**data)


def refusals(
    actual: CodeVersion,
    expected: CodeVersion | None = None,
    *,
    allow_dirty: bool = False,
) -> list[str]:
    """Find the reasons a worker's code may not join a campaign.

    Args:
        actual: Commit and file information from this worker.
        expected: Version stored in the study, or None when creating it.
        allow_dirty: Accept uncommitted changes, for a rehearsal.

    Returns:
        Human-readable reasons; empty when the code may run.
    """
    reasons = _checkout_refusals(actual, allow_dirty)
    if expected is not None:
        reasons.extend(_version_mismatches(actual, expected))
    return reasons


def _checkout_refusals(actual: CodeVersion, allow_dirty: bool) -> list[str]:
    reasons = []
    for label, commit, dirty in (
        ("deepracer_genesis", actual.genesis_sha, actual.genesis_dirty),
        ("campaign repo", actual.config_repo_sha, actual.config_repo_dirty),
    ):
        if commit is None:
            reasons.append(f"{label}: commit unknown")
        if dirty is not False and not allow_dirty:
            reasons.append(f"{label}: tree is dirty (or its state is unknown)")
    return reasons


def _version_mismatches(actual: CodeVersion, expected: CodeVersion) -> list[str]:
    versions = (
        ("deepracer_genesis commit", actual.genesis_sha, expected.genesis_sha),
        ("campaign repo commit", actual.config_repo_sha, expected.config_repo_sha),
        ("campaign file hash", actual.campaign_sha256, expected.campaign_sha256),
    )
    return [
        f"{label} differs: this worker {worker_value}, campaign {stored_value}"
        for label, worker_value, stored_value in versions
        if worker_value != stored_value
    ]
