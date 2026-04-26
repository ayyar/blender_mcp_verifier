"""Runtime configuration for the Nano Banana pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

DEFAULT_MODEL = "gemini-3.1-flash-image-preview"
FAST_MODEL = "gemini-2.5-flash-image"
DEFAULT_VERIFY_MODEL = "gemini-2.5-flash"
DEFAULT_OUTPUT_DIR = Path("output")


@dataclass(frozen=True)
class PipelineConfig:
    subject: str = "object"
    output_dir: Path = DEFAULT_OUTPUT_DIR
    mode: str = "both"
    model: str = DEFAULT_MODEL
    dry_run: bool = False
    env_file: Path = Path(".env")
    verify_model: str = DEFAULT_VERIFY_MODEL
    verify_stages: bool = False
    stages: Optional[str] = None
    max_stages: Optional[int] = None
    criteria_count: int = 3
    granularity: int = 10
    n_verifications: int = 1
    prompt: Optional[str] = None
    output_name: str = "01_generated.png"
    verify_claims: Optional[str] = None
    make: Optional[str] = None
    blender_handoff: bool = True

    def with_updates(self, **kwargs) -> "PipelineConfig":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class RunRequest:
    image: Optional[Path]
    example: Optional[str]
    ui: bool
    leave_ui_running: bool
    pipeline: PipelineConfig

    def with_updates(self, **kwargs) -> "RunRequest":
        return replace(self, **kwargs)
