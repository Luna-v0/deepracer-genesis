"""Read a campaign file and the code it runs with (impure: file system and git)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.version import CodeVersion
from deepracer_genesis.experiment.provenance import capture_code


def load_campaign(path: str | Path) -> Campaign:
    """Import a campaign file and return its `CAMPAIGN`.

    Raises:
        FileNotFoundError: If the file does not exist.
        TypeError: If it defines no `CAMPAIGN` of type `Campaign`.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    module_name = f"dr_campaign_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses and pickling look modules up here
    spec.loader.exec_module(module)
    campaign = getattr(module, "CAMPAIGN", None)
    if not isinstance(campaign, Campaign):
        raise TypeError(f"{path} must define CAMPAIGN = Campaign(...)")
    return campaign


def capture_code_version(campaign_file: str | Path) -> CodeVersion:
    """The commits of deepracer_genesis and of the campaign repo, and the file hash."""
    path = Path(campaign_file).resolve()
    code = capture_code(path)
    genesis, driver = code["deepracer_genesis"], code["driver"]
    return CodeVersion(
        genesis_sha=genesis["sha"],
        genesis_dirty=genesis["dirty"],
        driver_sha=driver["sha"],
        driver_dirty=driver["dirty"],
        campaign_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
