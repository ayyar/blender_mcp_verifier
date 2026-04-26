"""Shared data models for the Nano Banana pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Stage:
    name: str
    prompt: str


@dataclass(frozen=True)
class StageResult:
    name: str
    prompt: str
    image_path: Optional[str]
    notes_path: Optional[str]
    verification_path: Optional[str]
    status: str
    error: Optional[str] = None
