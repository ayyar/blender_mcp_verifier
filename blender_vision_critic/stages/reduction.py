"""Reference-reduction stages."""

from __future__ import annotations

from blender_vision_critic.models import Stage
from blender_vision_critic.stages.common import base_constraints


def reduction_stages(subject: str) -> list[Stage]:
    constraints = base_constraints(subject)
    return [
        Stage(
            "01_silhouette_blocks",
            f"""{constraints}

Create a clean low-poly construction sheet from the image. Reduce the
{subject} to large primitive masses only: main body volume, cabin volume,
wheels or supports, major protrusions, and largest cut-ins. Use flat shaded
gray clay material with thin black outlines. Keep it simple enough to model
from cubes, cylinders, and bevels.""",
        ),
        Stage(
            "02_extreme_low_poly_wireframe",
            f"""{constraints}

Convert the {subject} into an extreme low-poly wireframe reference. Use only
the minimum planar facets needed to capture the silhouette and primary design
lines. Show visible black mesh edges over flat clay faces. Target about
40-80 apparent polygons for the whole object. Keep the same side/view angle as
the input.""",
        ),
        Stage(
            "03_medium_low_poly_wireframe",
            f"""{constraints}

Create a medium low-poly modeling reference. Add secondary planes for vents,
windows, wheel arches, creases, panel breaks, and bevel zones. Show black
wireframe edges over flat shaded material. Target about 150-300 apparent
polygons, still clean and game-asset-like.""",
        ),
        Stage(
            "04_blueprint_views",
            f"""{constraints}

Create a compact Blender modeling blueprint sheet for the {subject}: front,
side, rear, and 3/4 view. Use low-poly clay shading, crisp black wireframe
edges, and a faint grid. Label only major construction groups such as body,
cabin, wheels, vents, lights, spoiler, and trim. Keep labels small.""",
        ),
    ]
