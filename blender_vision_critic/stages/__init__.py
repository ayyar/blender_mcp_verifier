"""Stage prompt definitions for the Beam-like Nano Banana pipeline."""

from blender_vision_critic.stages.build_up import build_up_stages
from blender_vision_critic.stages.reduction import reduction_stages, segmentation_stages
from blender_vision_critic.stages.selection import (
    iter_stages,
    read_stage_names,
    select_stages,
)

__all__ = [
    "build_up_stages",
    "iter_stages",
    "read_stage_names",
    "reduction_stages",
    "segmentation_stages",
    "select_stages",
]
