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

Show a TEMPORARY Blender block-out for the {subject}. Keep major masses
visually separable, but align every block to the blueprint silhouette and make
clear this is scaffold, not the final mesh. Avoid loose decorative slats,
floating trim, or arbitrary primitive-kit clutter. Use color grouping only; no
text, labels, titles, or annotations.""",
        ),
        Stage(
            "06_build_with_bevels_and_cuts",
            f"""{constraints}

Starting from the temporary block-out, show the next coherent mesh pass:
bevels, loop cuts, extrusions, wheel/leg arch cuts, openings, panel/material
slots, and embedded surface detail. Keep it low-poly and show wireframe edges.
The result should read as shaped catalog parts with details built into those
meshes, not a collection of unrelated cubes, cylinders, torus rings, or loose
helper objects.""",
        ),
        Stage(
            "07_final_low_poly_target",
            f"""{constraints}

Create the final low-poly target reference for Blender: stylized but faithful
to the input, with clean topology, clear wireframe edges, flat shaded surfaces,
and simplified materials. The final target must look like coherent shaped
meshes aligned to the blueprint views, with markings and seams embedded as
mesh/material detail rather than separate floating trim. Keep the object
suitable for a small procedural Blender script to reproduce.""",
        ),
    ]
