"""Read the code version that a campaign runs with."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from deepracer_genesis.campaign.version import CodeVersion
from deepracer_genesis.experiment.provenance import capture_code


def capture_code_version(config_file: Path) -> CodeVersion:
    """Read the two Git revisions and fingerprint the campaign file.

    Args:
        config_file: Path of the script defining CAMPAIGN, e.g. campaigns/state.py.

    Returns:
        The Genesis and config repository revisions, tree status, and file hash.

    Raises:
        OSError: If the campaign file cannot be read.
    """
    config_file = config_file.resolve()
    code = capture_code(config_file)
    genesis, config_repo = code["deepracer_genesis"], code["driver"]
    return CodeVersion(
        genesis_sha=genesis["sha"],
        genesis_dirty=genesis["dirty"],
        config_repo_sha=config_repo["sha"],
        config_repo_dirty=config_repo["dirty"],
        campaign_sha256=sha256(config_file.read_bytes()).hexdigest(),
    )
