"""Stage selection helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

from blender_vision_critic.models import Stage
from blender_vision_critic.stages.build_up import build_up_stages
from blender_vision_critic.stages.reduction import reduction_stages, segmentation_stages


def read_stage_names(raw: Optional[str]) -> Optional[set[str]]:
    if not raw:
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def select_stages(
    stages: list[Stage],
    *,
    stage_names: Optional[str],
    max_stages: Optional[int],
) -> list[Stage]:
    wanted = read_stage_names(stage_names)
    selected = [stage for stage in stages if wanted is None or stage.name in wanted]
    if wanted is not None:
        found = {stage.name for stage in selected}
        missing = sorted(wanted - found)
        if missing:
            raise SystemExit(f"Unknown stage name(s): {', '.join(missing)}")
    if max_stages is not None:
        if max_stages < 1:
            raise SystemExit("--max-stages must be >= 1")
        selected = selected[:max_stages]
    return selected


def iter_stages(subject: str, mode: str) -> Iterable[Stage]:
    """Yield stages for the given mode.

    Modes:
      reduce     — reduction stages only (01-04)
      build      — build-up stages only (05-07)
      both       — reduce + build (default, 7 stages total)
      segmented  — segmentation references (01s, 02s) THEN reduce + build
                   adds two extra Gemini calls; gives bpy-ready part names and
                   joint diagrams; recommended for complex multi-part subjects
    """
    if mode == "segmented":
        yield from segmentation_stages(subject)
    if mode in {"reduce", "both", "segmented"}:
        yield from reduction_stages(subject)
    if mode in {"build", "both", "segmented"}:
        yield from build_up_stages(subject)
