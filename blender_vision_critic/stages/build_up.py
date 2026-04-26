"""Reference build-up stages."""

from __future__ import annotations

from blender_vision_critic.models import Stage
from blender_vision_critic.stages.common import base_constraints


def build_up_stages(subject: str) -> list[Stage]:
    constraints = base_constraints(subject)
    return [
        Stage(
            "05_build_from_primitives",
            f"""{constraints}

Show the {subject} being built from simple Blender primitives. Make the main
forms visibly separate: boxes for body/cabin, cylinders/torus forms for wheels,
wedges for nose/rear, and simple planes for windows. Use numbered-looking
visual grouping through color only; no long text.""",
        ),
        Stage(
            "06_build_with_bevels_and_cuts",
            f"""{constraints}

Starting from the primitive block-out, show the next modeling pass: bevels,
wheel arch cuts, side intakes, window cutout, lights, and panel lines. Keep it
low-poly and show wireframe edges. The image should explain what geometry to
add after the block-out.""",
        ),
        Stage(
            "07_final_low_poly_target",
            f"""{constraints}

Create the final low-poly target reference for Blender: stylized but faithful
to the input, with clean topology, clear wireframe edges, flat shaded surfaces,
and simplified materials. Keep the object suitable for a small procedural
Blender script to reproduce.""",
        ),
    ]
