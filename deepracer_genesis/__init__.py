"""DeepRacer-Genesis: AWS DeepRacer RL environment on the Genesis simulator."""

import os
from importlib.metadata import PackageNotFoundError, version

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")

try:
    __version__ = version("deepracer-genesis")
except PackageNotFoundError:  # bare source tree, no installed dist metadata
    __version__ = "0.0.0.dev0"
