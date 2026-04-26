#!/usr/bin/env python3
"""CLI wrapper for the Nano Banana staged reference pipeline."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blender_vision_critic.cli import entrypoint


if __name__ == "__main__":
    entrypoint()
