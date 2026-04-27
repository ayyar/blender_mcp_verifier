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

Create a clean low-poly block-out from the image showing only large primitive
masses for the {subject}: main body volume, major protrusions, and largest
cut-ins. Use flat-shaded gray clay with thin black outlines.
NO TEXT. NO LABELS. NO ANNOTATIONS. NO TITLE. Pure geometry only.
Keep it simple enough to model from cubes, cylinders, and bevels.""",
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

Create a Blender modeling blueprint sheet for the {subject} showing four
angles in this exact 2x2 layout:
  top-left: side view
  top-right: 3/4 view
  bottom-left: front view
  bottom-right: rear view
Each quadrant must contain one complete, distinct view of the same object.
Do not duplicate a front view in the side slot, do not crop off either end of
the object, and do not swap the side/front/rear positions.
Use low-poly clay shading, crisp black wireframe edges, and a faint grid.
The wireframe should reveal topology loops, bevel zones, panel seams, support
attachment points, wheel/leg placement, openings, and surface-detail zones that
a Blender agent can use as mesh-alignment hints.
NO TEXT. NO LABELS. NO ANNOTATIONS. NO TITLE. Pure geometry and construction
lines only; view identity must come from the camera angle, not printed words.
The four views should tile cleanly in one image with thin divider lines.""",
        ),
    ]


def segmentation_stages(subject: str) -> list[Stage]:
    """Optional part-segmentation and joint-reference stages.

    These are disabled by default. Enable with --stages or --mode segmented.
    They produce two references critical for correct bpy object naming and
    joint-coherence verification:

      01s_part_segmentation — flat-color part breakdown (part → bpy object name)
      02s_joint_reference   — exploded view showing where parts connect
    """
    constraints = base_constraints(subject)
    return [
        Stage(
            "01s_part_segmentation",
            f"""{constraints}

Create a flat-color PART SEGMENTATION diagram of the {subject}.
Rules:
- Every discrete component gets its own unique solid color (NO gradients, NO
  shading, NO shadows — pure flat fill only).
- Each color region is a separate Blender mesh object; choose colors that are
  visually distinct (e.g. orange, blue, green, red, purple, yellow, cyan).
- Print a SHORT label directly on each region: the exact Python-safe name you
  would use in bpy (e.g. "Seat", "Backrest", "Leg_FL", "Leg_FR", "Leg_BL",
  "Leg_BR", "Pit").
- Use a white background.
- No other shading or texture — segmentation clarity is the only goal.
- The silhouette and proportions must match the input image.

The resulting diagram is the authoritative part catalog for building the bpy
scene: one color region = one named mesh object.""",
        ),
        Stage(
            "02s_joint_reference",
            f"""{constraints}

Create a JOINT REFERENCE diagram for the {subject}.
Rules:
- Explode the object so connected parts are slightly separated (gap ≈ 5-10% of
  object size) along the axis of the joint.
- Draw a small orange arrow or dot at every joint location showing:
    * the direction the joint face normal points (which part it faces toward)
    * a thin dashed line connecting the two faces that touch
- Label each joint: "seat→leg" / "backrest→seat" / etc.
- Use the same flat-color part segmentation as in the part segmentation stage so
  parts are identifiable.
- White background, no extra decoration.

This diagram is the reference for verifying normal coherence at joints in bpy:
each top face of a leg should face toward the seat; each base of the backrest
should face toward the seat.""",
        ),
    ]
