"""Subject-aware Blender build plan with progressive visual verification.

Each BuildPhase targets one discrete scene element and carries concrete build
hints plus per-phase VLM criteria. The active workflow relies on rendered
evidence: multi-view silhouette checks, localized visual claims, texture
claims, and continuity/attachment claims. The `rubric` field remains in the
schema for compatibility but all plans leave it empty.

The plan also carries a `parts` catalog listing each expected bpy mesh object
and which objects it should be adjacent to, derived from the reference images.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class PartSpec:
    """One discrete mesh object expected in the scene."""
    name: str               # exact bpy object name, e.g. "Seat"
    connects_to: list[str]  # names of adjacent objects it should touch
    color_hint: str = ""    # hex color from segmented skeleton, e.g. "#FF8C00"
    texture_hint: str = ""  # tactile material cue, e.g. "fuzzy fabric"
    atomic: bool = True     # True means surface details belong to this one object
    detail_policy: str = "" # e.g. "rings/grooves are mesh relief or material on this object"
    allowed_detail_objects: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "connects_to": self.connects_to,
            "color_hint": self.color_hint,
            "texture_hint": self.texture_hint,
            "atomic": self.atomic,
            "detail_policy": self.detail_policy,
            "allowed_detail_objects": self.allowed_detail_objects,
        }


@dataclass
class VisualClaim:
    """One localized perceptual claim checked against a rendered thumbnail via VLM.

    Claims are WHERE + WHAT, never abstract. The VLM answers a narrow spatial
    question ("is there a green oval in the upper region?") rather than a
    gestalt one ("does this look like an avocado chair?").
    """
    region: str           # where to look: "upper center", "lower-left corner", "center of seat area"
    claim: str            # what to look for: "curved green oval shape (backrest)"
    visual_indicator: str # more specific signal: "distinct tall green region, taller than wide"
    severity: str = "error"  # "error" = scene must be fixed before shipping; "warning" = logged

    def to_dict(self) -> dict:
        return {
            "region": self.region,
            "claim": self.claim,
            "visual_indicator": self.visual_indicator,
            "severity": self.severity,
        }

    def as_verifier_claim(self) -> str:
        """Format for the verify_image_claims prompt."""
        return f"In the {self.region}: {self.claim}. Visual indicator: {self.visual_indicator}"


@dataclass
class RubricItem:
    """One measurable, bpy-executable verification claim."""
    claim: str      # human-readable
    bpy_check: str  # one-line Python expression → int/float/bool
    operator: str   # "==" | ">" | ">=" | "<" | "<=" | "!=" | "is_true"
    expected: str   # string form of expected value: "0", "True", "1.5"
    severity: str = "error"  # "error" blocks next phase; "warning" logs only

    def to_dict(self) -> dict:
        return {
            "claim": self.claim,
            "bpy_check": self.bpy_check,
            "operator": self.operator,
            "expected": self.expected,
            "severity": self.severity,
        }


@dataclass
class BuildPhase:
    """One discrete scene-construction step with a bpy verification rubric."""
    phase_num: int
    name: str
    description: str
    build_hints: list[str]
    rubric: list[RubricItem]
    max_retries: int = 3
    max_generations: int = 1  # variants to generate; best visual gate score wins
    verify_intro: str = ""
    vlm_criteria: list[str] = field(default_factory=list)  # art-teacher viewport render checks

    def to_dict(self) -> dict:
        return {
            "phase_num": self.phase_num,
            "name": self.name,
            "description": self.description,
            "build_hints": self.build_hints,
            "max_retries": self.max_retries,
            "max_generations": self.max_generations,
            "verify_intro": self.verify_intro,
            "vlm_criteria": self.vlm_criteria,
            "rubric": [r.to_dict() for r in self.rubric],
        }


@dataclass
class VerificationStep:
    """One subject-specific verification node in the build graph.

    These steps are generated from the reference images at runtime. They sit
    above the fixed phase scaffold and describe what evidence must be collected
    before accepting a subject-specific feature.
    """
    id: str
    name: str
    kind: str  # multi_view_silhouette | continuity | texture | visibility | material | lighting | part_atomicity
    target_parts: list[str]
    views: list[str]
    claims: list[str]
    evidence: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    max_retries: int = 3

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "target_parts": self.target_parts,
            "views": self.views,
            "depends_on": self.depends_on,
            "evidence": self.evidence,
            "claims": self.claims,
            "max_retries": self.max_retries,
        }


@dataclass
class BlenderPlan:
    subject: str
    phases: list[BuildPhase]
    parts: list[PartSpec] = field(default_factory=list)
    visual_claims: list[VisualClaim] = field(default_factory=list)
    verification_steps: list[VerificationStep] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "schema_version": "2",
            "subject": self.subject,
            "parts": [p.to_dict() for p in self.parts],
            "phases": [p.to_dict() for p in self.phases],
            "verification_steps": [s.to_dict() for s in self.verification_steps],
            "visual_claims": [v.to_dict() for v in self.visual_claims],
        }

    def mcp_step_labels(self) -> list[str]:
        """Short labels for the CLI progress tree (backward compat)."""
        labels = [
            f"Phase {p.phase_num} [{p.name}]: {p.description}"
            for p in self.phases
        ]
        if self.verification_steps:
            labels.append(
                f"Dynamic verification graph: {len(self.verification_steps)} subject-specific checks"
            )
        if self.visual_claims:
            labels.append(f"Phase 8 [visual_appearance]: VLM check on render ({len(self.visual_claims)} localized claims)")
        return labels


# ---------------------------------------------------------------------------
# Gemini plan generator
# ---------------------------------------------------------------------------

_PLAN_PROMPT = """\
You are a master Blender Python developer and art director.
Design a 8-phase progressive build plan for the Blender scene: "{subject}"

══════════════════════════════════════════════════════════════════════════════
⚠  BEFORE YOU WRITE A SINGLE LINE OF JSON — STUDY THE REFERENCE IMAGES  ⚠
══════════════════════════════════════════════════════════════════════════════

Reference images are attached and each has a different job:
  • initial concept image: source of truth for palette, material, tactile
    texture, fine details, and semantic parts
  • silhouette block-out: source of truth for dominant massing and rough
    proportions only; clay grey is NOT a material cue
  • multi-view blueprint/wireframe: source of truth for mesh topology,
    view-specific silhouette, panel/loop placement, part alignment, and joints;
    clay grey is NOT a material cue

The subject name is a label, not a description. Before writing build_hints or
visual criteria, answer:

  1. MULTI-VIEW SILHOUETTE — Describe the dominant shape in FRONT, SIDE,
     REAR, and 3/4 views. Measure approximate proportions from the blueprint:
     is X > Z? Z > X? Roughly equal? What changes by view?
  2. OPEN OR CLOSED? — Can you see INSIDE the object in the reference?
     A pod chair, bowl, or shell is OPEN (hollow) — you see the interior surface.
     A solid ball, cube, or vase may be CLOSED.
  3. PART POSITIONS — Where is each part relative to the whole?
     (top third, bottom half, centered, offset left/back, etc.)
  4. CONNECTIONS — Do parts overlap, rest against each other, or attach at a face?
     Identify every contact/joint that must not float or detach.
  5. SURFACE TEXTURE — What surfaces are smooth, plush, furry, fuzzy, pebbled,
     wooden, glossy, matte, ribbed, wrinkled, or otherwise tactile?

Then write a plan whose build_hints and visual criteria match those observations.
DO NOT apply name-based stereotypes (e.g. "avocado = tall narrow teardrop").
DO NOT invent scale ratios — read them from the silhouette.
DO NOT infer final material colors or texture absence from grey clay
silhouette/blueprint references. For example, if the initial concept has green
pebbled avocado skin, brown pit material, pale flesh, rubber tires, upholstery,
wood grain, glass, or glowing lights, those details must appear in material
criteria and final visual claims even when the blueprint is grey.

──────────────────────────────────────────────────────────────────────────────
STEP 0 — PARTS CATALOG

List every discrete mesh object the scene needs. Each part gets a unique bpy
object name (Python-safe, no spaces). State adjacency, observed color, and
observed surface texture. Include a short "note" describing WHERE the part
lives in the reference image and which parts it visibly touches.

Small semantic details are not optional. If the reference shows recognizable
functional parts, list them as explicit parts and give each one a localized
visibility claim. For vehicle-like subjects this includes, when visible:
  • every wheel/tire/hub position shown or implied by symmetry
  • driver/passenger seats and headrests
  • steering wheel and steering column
  • windshield/window glass and frame
  • headlights, tail lights, marker lights, bumper, mirrors, exhaust
  • wheel arches/fenders, door/side panels, and cockpit rim

These parts are acceptance-critical even when small. A car-like object with a
good silhouette but missing seats, steering wheel, or lights is a failed build.
Do not hide detail failures behind a broad "secondary masses" claim.

Part atomicity is mandatory:
  • A catalog part is the intended bpy object boundary.
  • If the reference shows markings, grooves, seams, rings, dimples, ridges, or
    color patches on a part, represent them as vertices/faces/material slots,
    procedural texture, bump/displacement, or modifiers ON THAT SAME OBJECT.
  • Do NOT create separate torus/cylinder/curve sibling objects for surface
    markings unless those objects are listed as separate parts in `parts`.
  • For single-piece elements such as an avocado pit pillow, set
    "atomic": true and write a `detail_policy` such as:
    "concentric and radial seed lines are face/material or mesh relief on Pit;
     no separate ring or spoke objects".
  • Use `allowed_detail_objects` only when the detail really is a separate
    physical component, such as buttons sewn onto a cushion or bolts on a plate.

Mesh-first construction is mandatory:
  • The blueprint wireframe is a mesh-alignment target, not permission to stack
    unrelated cubes, cylinders, and torus helper objects.
  • Use edit-mode mesh operations, bmesh, loop cuts, bevels, extrusions,
    proportional editing, shrinkwrap/lattice/deform modifiers, subdivision,
    displacement, material slots, and normal/bump maps to shape each catalog
    part toward the four blueprint views.
  • Simple primitive block-outs are acceptable only as temporary phase-2/3
    scaffolding. By joint_coherence and geometry_quality, the visible model
    must read as coherent shaped meshes with embedded surface detail.
  • A final object that looks like a CSG kit of disconnected primitive blocks,
    floating trim, separate decorative spokes/rings, rectangular seats, or
    slab-like body panels fails even if the beauty render is recognizable.

Example (generic chair, no prescribed dimensions):
  parts: [
    {{"name": "Body",     "connects_to": ["Interior","Pit","Leg_FL","Leg_FR","Leg_BL","Leg_BR"],
      "color_hint": "#4A7A3A", "texture_hint": "pebbled matte avocado skin",
      "atomic": true, "detail_policy": "pebbled skin is material bump/displacement on Body; no separate bump objects",
      "note": "outer shell — shape and proportions from silhouette image; rim touches cushion"}},
    {{"name": "Interior", "connects_to": ["Body"],
      "atomic": true,
      "color_hint": "#C8E88A", "note": "upholstery visible INSIDE open shell from camera angle"}},
    {{"name": "Pit",      "connects_to": ["Body"],
      "atomic": true, "detail_policy": "seed rings/radials are mesh vertices/faces/material on Pit, not toroids or spokes",
      "color_hint": "#6B3A2A", "note": "sphere resting against the inner backrest face"}},
    {{"name": "Leg_FL",   "connects_to": ["Body"], "color_hint": "#1A1A1A"}},
    {{"name": "Leg_FR",   "connects_to": ["Body"], "color_hint": "#1A1A1A"}},
    {{"name": "Leg_BL",   "connects_to": ["Body"], "color_hint": "#1A1A1A"}},
    {{"name": "Leg_BR",   "connects_to": ["Body"], "color_hint": "#1A1A1A"}}
  ]

──────────────────────────────────────────────────────────────────────────────
OPEN / HOLLOW SHELL TECHNIQUE  (required whenever the reference shows an
open interior — pod chairs, bowls, shells, helmets, cups)

If you can see INSIDE the object in the reference, you MUST create an open
mesh, not a closed sphere. A closed UV sphere will always look wrong.

Pattern for Phase 2 build_hints:
  # Step A: add sphere and scale to match observed proportions
  bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=32, radius=1.0)
  bpy.context.object.name = 'Body'
  bpy.context.object.scale = (W, D, H)   # ← from silhouette, e.g. (1.3, 1.0, 1.1)
  bpy.ops.object.transform_apply(scale=True)

  # Step B: open the front face — switch to Edit Mode and delete front vertices
  bpy.ops.object.mode_set(mode='EDIT')
  bpy.ops.mesh.select_all(action='DESELECT')
  bpy.ops.object.mode_set(mode='OBJECT')
  for v in bpy.context.object.data.vertices:
      v.select = (v.co.y > OPEN_THRESHOLD)   # e.g. 0.1 for wide opening
  bpy.ops.object.mode_set(mode='EDIT')
  bpy.ops.mesh.delete(type='VERT')
  bpy.ops.object.mode_set(mode='OBJECT')

  # Step C: Solidify modifier for shell thickness
  mod = bpy.context.object.modifiers.new('Solidify', 'SOLIDIFY')
  mod.thickness = -0.10   # negative = inward

Phase 2 visual criterion for an open shell — confirm shell has a real opening:
  "Front and 3/4 views: the shell has a visible open rim and interior cavity;
   it is not a closed sphere or solid blob."

──────────────────────────────────────────────────────────────────────────────
QUALITY GATE ARCHITECTURE
──────────────────────────────────────────────────────────────────────────────

bpy rubrics are ELIMINATED from this pipeline. They were gameable proxies
(dimension ratios, vertex counts, Z-distances, color channels) that passed for
wrong shapes and gave false confidence.

Visual quality is judged ENTIRELY by:
  1. SigLIP2 image-image similarity (render vs reference silhouette) — fast pre-filter
  2. Gemini VLM check against vlm_criteria — rich, per-phase hard gate

The rubric field in each phase must be an EMPTY LIST: "rubric": []
Do not generate bpy_check expressions. They will not be run.

Multi-view silhouette verification is mandatory. Every phase after scene_setup
must include at least one vlm_criteria item that names the required view(s):
front, side, rear, and/or 3/4. Do not rely on a single beauty camera view when
the blueprint provides multiple views.

Continuity verification is mandatory. Phases that add or reposition parts must
include criteria that explicitly reject floating, detached, intersecting in an
impossible way, or visibly gapped joints. Use the `connects_to` relationships
from the parts catalog.

Texture verification is mandatory. Material phases and final visual claims must
check tactile surface qualities, not just base colors. If the reference looks
plush or furry, require visible nap/fuzz/fabric softness via bevels, hair/curve
fibers, shader roughness, procedural noise/bump, or modeled wrinkles. If it is
wood, require grain/striping; if avocado skin, require pebbled texture.

Fine-detail retention is mandatory. Small but semantically important details in
the initial concept and blueprint must become explicit parts or explicit
surface-detail claims: tire tread/hubs, wheel count and wheel spacing,
headrests/seats, steering wheel, windshield thickness, headlights/tail lights,
pit ridges, upholstery seams, wood braces, muzzle openings, vents, scope lenses,
and glowing/transparent elements. Broad claims like "secondary details are
present" are not sufficient.

──────────────────────────────────────────────────────────────────────────────
DYNAMIC VERIFICATION STEP GRAPH
──────────────────────────────────────────────────────────────────────────────

In addition to the fixed phase scaffold, generate a subject-specific
`verification_steps` graph. This graph is the agentic runtime contract: it says
what checks matter for THIS subject and in what order.
Do not force every subject into the same verification nodes.
Use only checks justified by the attached references.

Each verification step must be narrow, evidence-backed, and repairable:
  • id: stable snake_case id
  • name: human-readable label
  • kind: one of multi_view_silhouette, continuity, texture, material,
    visibility, lighting, camera, part_atomicity
  • target_parts: exact names from `parts`
  • views: required render views, e.g. ["front", "side", "rear", "3/4"]
  • depends_on: prior step ids that must pass first
  • evidence: one or more of ["render", "multi_view_siglip", "vlm",
    "bpy_scene", "depth", "normal", "object_mask", "material_id"]
  • claims: concrete visual claims that fail loudly when the issue appears
  • max_retries: retry count for this specific node

Examples:
  {{
    "id": "shell_multi_view_silhouette",
    "name": "Shell multi-view silhouette",
    "kind": "multi_view_silhouette",
    "target_parts": ["Body"],
    "views": ["front", "side", "rear", "3/4"],
    "depends_on": [],
    "evidence": ["render", "multi_view_siglip", "vlm"],
    "claims": [
      "The Body matches the blueprint silhouette in front, side, rear, and 3/4 views.",
      "The shell opening remains visible from the front and 3/4 views."
    ],
    "max_retries": 3
  }}
  {{
    "id": "pit_atomicity",
    "name": "Pit is one mesh",
    "kind": "part_atomicity",
    "target_parts": ["Pit"],
    "views": [],
    "depends_on": ["shell_multi_view_silhouette"],
    "evidence": ["bpy_scene", "object_mask", "vlm"],
    "claims": [
      "Exactly one visible bpy object represents Pit.",
      "Concentric/radial seed lines are modeled as faces, vertices, material slots, bump, or displacement on Pit; there are no separate torus, cylinder, spoke, or curve objects for pit markings."
    ],
    "max_retries": 3
  }}
  {{
    "id": "support_continuity",
    "name": "Support continuity",
    "kind": "continuity",
    "target_parts": ["Leg_FL", "Leg_FR", "Leg_BL", "Leg_BR", "Crossbar_Front"],
    "views": ["front", "side"],
    "depends_on": ["shell_multi_view_silhouette"],
    "evidence": ["render", "vlm", "bpy_scene"],
    "claims": [
      "Every leg visibly touches the shell underside with no air gap.",
      "Crossbars visibly touch neighboring legs and do not float."
    ],
    "max_retries": 3
  }}
  {{
    "id": "upholstery_texture",
    "name": "Upholstery texture",
    "kind": "texture",
    "target_parts": ["InteriorCushion"],
    "views": ["front", "3/4"],
    "depends_on": ["shell_multi_view_silhouette"],
    "evidence": ["render", "vlm", "material_id"],
    "claims": [
      "The cushion reads as plush/furry fabric, with visible nap, wrinkles, fibers, or bump texture."
    ],
    "max_retries": 3
  }}

PHASE PLAN — 8 phases:

  Phase 1 scene_setup       — clear scene; rubric: []
  Phase 2 primary_mass      — Body built; rubric: []
  Phase 3 secondary_masses  — all secondary objects built; rubric: []
  Phase 3b joint_coherence  — all parts placed; rubric: []
  Phase 4 geometry_quality  — smooth shading applied; rubric: []
  Phase 5 material_slots    — materials assigned; rubric: []
  Phase 6 material_colors   — colors and tactile surface texture set; rubric: []
  Phase 7 lights_and_camera — lights and camera configured; rubric: []

──────────────────────────────────────────────────────────────────────────────
REFERENCE RUBRIC EXAMPLES — always empty:

Every phase:  "rubric": []

──────────────────────────────────────────────────────────────────────────────
PER-PHASE VLM CRITERIA — art-teacher viewport render checks

Each phase (except phase 1) gets 2-4 vlm_criteria grounded in the reference images.
These are checked by a vision model after each phase.

Rules:
  • Describe what the rendered viewport should VISUALLY LOOK LIKE — not bpy values.
  • Ground criteria in what you observed in the reference: specific shapes, relative
    sizes, positions, colors.
  • If a part should be visible INSIDE another (open shell), say so explicitly.
  • Name the view for silhouette checks: "front view", "side view", "rear view",
    or "3/4 view".
  • For connected parts, explicitly say they touch with no visible gap and no
    floating pieces.
  • For textured materials, describe the visible texture signal: fuzzy nap,
    fabric wrinkles, pebbled skin, wood grain, ribbing, rough matte finish, etc.
  • For atomic parts, explicitly reject separate helper geometry for markings:
    "Pit remains one mesh object; rings/radials are embedded surface detail,
     not separate torus or cylinder objects."
  • Reject primitive-kit geometry when the blueprint shows smooth shaped mesh:
    "the body/wheels/seats are shaped meshes aligned to the wireframe, not
     blocky cubes/cylinders assembled in a CSG-like manner."

GOOD examples (grounded in reference image observation):
  Phase 2: "The body is a rounded open-front shell, roughly as wide as it is tall,
            clearly hollow — the interior cavity is visible from the front"
  Phase 3: "Three distinct masses are visible: the outer shell, a cushion/surface
            inside it, and a small round element (pit) inside resting on the back"
  Phase 3b: "In front and side views, every leg visibly touches the underside of
             the shell and the crossbars touch both neighboring legs; no part floats"
  Phase 6: "Outer shell is dark green; inner surface is distinctly lighter green;
            pit element is clearly brown; legs are dark metallic"
  Phase 6: "The upholstery reads as plush/furry fabric rather than flat plastic:
            visible soft nap, subtle wrinkle/strand texture, high roughness, or
            fine curve fibers on the cushion/back"

BAD (hardcoded shape assumptions that may contradict the reference):
  "The body is a tall narrow teardrop shape"
  "The body is tall and clearly taller than wide"

──────────────────────────────────────────────────────────────────────────────
PHASE 8 — visual_appearance (final VLM check on rendered thumbnail)

⚠  FEATURE INVENTORY FIRST — before writing visual_claims, list every observable
feature in the reference image: textures, colors, markings, fine details, visible
interior elements, structural relationships. Each listed feature MUST become at
least one visual claim. Do not summarise multiple features into one vague claim.

15-25 LOCALIZED visual claims (WHERE + WHAT format), derived from reference images.
For complex subjects (trees, characters, vehicles) use 20-25. Simple subjects: 15.

FIVE-CATEGORY COVERAGE — every Phase 8 visual_claims list must include at least
2 claims in EACH of the following spatial categories. Tag each claim's
visual_indicator with the category name so the verifier can audit coverage.

  L1 GLOBAL SILHOUETTE — overall shape/massing matches reference from multiple
     views; checking from a single camera angle is not sufficient.
     Example: "front view: subject silhouette matches the reference — same height-to-
     width ratio and dominant curvature; not a blob or block approximation."

  L2 PART PLACEMENT — parts occupy the correct spatial regions relative to each
     other; interior elements are inside the shell; supports are below the load.
     Example: "upper center: pit pillow is visible inside the shell cavity, not
     floating outside or obscured by the outer shell."

  L3 CONTINUITY / JOINTS — every connects_to pair visibly touches with no air gap,
     no impossible overlap, no floating piece.
     Example: "lower region: all four legs visibly contact the shell underside —
     no leg floats or has a visible gap at the attachment point."

  L4 SURFACE DETAIL — texture, material quality, and fine features on each part
     match the reference. Rejecting a correct color on a smooth surface when the
     reference shows bumps/grain/fabric IS the right call here.
     Example: "outer shell surface: pebbled bumpy texture visible as small irregular
     raised points across the entire shell exterior — not smooth, not painted."

  L5 PHYSICAL CONSISTENCY — no floating geometry, no parts clipping through each
     other impossibly, no missing mass that should be present.
     Example: "overall: no parts are visibly detached, floating mid-air, or
     intersecting through solid volumes they should not penetrate."

PER-PART COVERAGE — every part listed in `parts` must have at least one visual
claim in visual_claims. The claim must reference the part's texture_hint and
describe the most visually distinctive feature observed in the reference image.
A part with no claim is an unchecked part — it will never be verified.

TEXTURE CLAIMS MUST BE SPECIFIC — do not write "texture visible" or "material
present." Name the exact surface quality:
  • Avocado skin: "irregular small bumps/pebbles raised from the surface — not smooth"
  • Wood: "directional grain lines or striping pattern — not uniform flat color"
  • Fabric/plush: "soft nap, visible fiber direction, or gentle wrinkles — not hard plastic"
  • Metal: "sharp clean bevels, reflective highlights — not rounded or rubbery"
  • Bark: "directional ridges or furrow lines running vertically — not uniform cylinder"
  • Reflective water: "recognizable mirrored shapes of nearby objects are visible
    on the water surface, distorted by ripples — not just blue/teal color or
    painted white streaks"
  • Flower petals: "distinct petal shapes with pointed tips and visible seams between
    petals — not uniform spheres or smooth blobs"

For organic subjects (trees, plants, fur, fabric), the L4 texture claim MUST
distinguish the specific geometric pattern (petals, grain, fibers, ridges) from
a flat color match. A claim that passes on correct color but wrong geometry is
not a valid L4 claim.

TREE AND FOLIAGE QUALITY — tree claims must reject lollipop/sphere placeholders.
If the subject includes trees, maples, pines, forest, foliage, leaves, or garden
plants, visual_claims and verification_steps MUST require:
  • visible tapering trunk plus branching limbs or branch stubs supporting the
    foliage — not a lone cylinder with a sphere on top
  • many small leaf clusters, leaf planes, needles, or irregular canopy lobes
    with broken silhouette — not one smooth ball/blob canopy
  • bark/branch texture distinct from foliage material

WATER REFLECTION QUALITY — water claims must reject fake highlight marks. If the
subject includes water, pond, lake, river, wet ground, mirror, or reflections,
visual_claims and verification_steps MUST require:
  • clear mirrored silhouettes/colors of the main subject and nearby trees on the
    water plane, vertically aligned under the real objects
  • ripple distortion or wave normal detail that bends the reflected shapes
  • failure if the water is only a flat colored plane, transparent sheet, or a
    few unrelated white strokes with no mirrored subject/tree forms

FINE-DETAIL RETENTION — small but visually distinctive elements in the reference
must each have their own localized visibility claim (severity "error"). These are
never optional:
  • Vehicle interior: seats, headrests, steering wheel, windshield (separate claims)
  • Vehicle exterior: headlights/taillights with specific shape (separate claims)
  • Weapon: blade/guard junction, grip wrap pattern, pommel attachment
  • Tree/plant: individual blossom petal structure, branch taper direction
  • Any glowing/transparent element: distinct emissive or refractive quality

One claim per distinct part. Severity "error" = must fix; "warning" = log only.

──────────────────────────────────────────────────────────────────────────────
max_generations per phase:
  max_generations=1  — deterministic (scene_setup, lights_and_camera)
  max_generations=2  — modest ambiguity (secondary_masses, material_slots)
  max_generations=3  — high visual ambiguity (primary_mass, material_colors, joint_coherence)

build_hints: concrete, ordered bpy Python lines. MUST use exact object names from
the parts catalog and verification_steps.
ALL scale assignments must be followed by bpy.ops.object.transform_apply(scale=True).

Return ONLY valid JSON — no markdown fences, no prose. Schema:
{{
  "parts": [
    {{"name": "PartName", "connects_to": ["OtherPart"], "color_hint": "#FF8C00", "texture_hint": "fuzzy fabric", "atomic": true, "detail_policy": "surface detail is part of this mesh/material", "allowed_detail_objects": [], "note": "where in the reference image and what it touches"}}
  ],
  "phases": [
    {{
      "phase_num": 1,
      "name": "scene_setup",
      "description": "one-line description",
      "build_hints": ["concrete bpy line"],
      "verify_intro": "one-sentence summary of what the visual gate checks",
      "max_retries": 2,
      "max_generations": 1,
      "vlm_criteria": ["plain-English visual claim grounded in reference image (omit for phase 1)"],
      "rubric": []
    }}
  ],
  "verification_steps": [
    {{
      "id": "stable_snake_case_id",
      "name": "Subject-specific check name",
      "kind": "multi_view_silhouette",
      "target_parts": ["PartName"],
      "views": ["front", "side", "rear", "3/4"],
      "depends_on": [],
      "evidence": ["render", "multi_view_siglip", "vlm"],
      "claims": ["concrete pass/fail claim grounded in the reference"],
      "max_retries": 3
    }}
  ],
  "visual_claims": [
    {{
      "region": "where to look in the rendered image",
      "claim": "what should be visible there (from reference image)",
      "visual_indicator": "specific visual signal to confirm it",
      "severity": "error"
    }}
  ]
}}
"""


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text.strip())
    return text.strip()


def _repair_json(text: str) -> str:
    """Attempt to repair malformed JSON from the model.

    First tries json_repair (handles truncation, missing commas, trailing
    commas, etc.), then falls back to escaping literal newlines/tabs inside
    string values.
    """
    try:
        import json_repair  # type: ignore
        repaired = json_repair.repair_json(text, return_objects=False)
        if repaired and repaired != "{}":
            return repaired
    except Exception:
        pass

    # Fallback: escape literal newlines/tabs inside string values
    result = []
    in_string = False
    escape_next = False
    for ch in text:
        if escape_next:
            result.append(ch)
            escape_next = False
        elif ch == '\\':
            result.append(ch)
            escape_next = True
        elif ch == '"':
            result.append(ch)
            in_string = not in_string
        elif in_string and ch == '\n':
            result.append('\\n')
        elif in_string and ch == '\t':
            result.append('\\t')
        else:
            result.append(ch)
    return ''.join(result)


_VEHICLE_TERMS = re.compile(r"\b(car|vehicle|buggy|truck|rover|jeep|cart|van)\b", re.I)
_BLADE_WEAPON_TERMS = re.compile(
    r"\b(katana|sword|sabre|saber|blade|dao|wakizashi|tanto|knife|dagger)\b",
    re.I,
)


def _wheel_count_from_subject(subject: str) -> Optional[int]:
    match = re.search(r"\b(\d+)\s*[- ]?wheels?\b", subject, re.I)
    if match:
        return int(match.group(1))
    words = {
        "four": 4,
        "six": 6,
        "eight": 8,
    }
    for word, count in words.items():
        if re.search(rf"\b{word}\s+[- ]?wheels?\b", subject, re.I):
            return count
    return None


def _part_name_matches(part: PartSpec, terms: tuple[str, ...]) -> bool:
    haystack = " ".join([
        part.name,
        part.texture_hint,
        part.detail_policy,
        part.color_hint,
    ]).lower()
    return any(term in haystack for term in terms)


def _has_matching_part(parts: list[PartSpec], terms: tuple[str, ...]) -> bool:
    return any(_part_name_matches(part, terms) for part in parts)


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _append_visual_claim_once(claims: list[VisualClaim], claim: VisualClaim) -> None:
    key = (claim.region.lower(), claim.claim.lower())
    if not any((c.region.lower(), c.claim.lower()) == key for c in claims):
        claims.append(claim)


def _append_step_once(steps: list[VerificationStep], step: VerificationStep) -> None:
    if not any(existing.id == step.id for existing in steps):
        steps.append(step)



def _ensure_vehicle_detail_coverage(plan: BlenderPlan) -> BlenderPlan:
    """Add deterministic detail checks for vehicle-like subjects.

    Gemini plans can over-focus on the dominant silhouette. Vehicles are a
    useful failure mode: a body with wheels may pass broad visual checks while
    missing cockpit controls, seats, and lights. This backstop keeps those
    details in the acceptance contract without replacing reference-grounded
    planning when the model already listed them.
    """
    if not _VEHICLE_TERMS.search(plan.subject):
        return plan

    parts = plan.parts
    body_name = "Body"
    if parts:
        body_name = parts[0].name
        for part in parts:
            if _part_name_matches(part, ("body", "hull", "shell", "chassis")):
                body_name = part.name
                break

    def add_part_if_missing(name: str, terms: tuple[str, ...], connects_to: list[str], color: str, texture: str, detail: str = "") -> None:
        if not _has_matching_part(parts, terms):
            parts.append(PartSpec(
                name=name,
                connects_to=connects_to,
                color_hint=color,
                texture_hint=texture,
                atomic=True,
                detail_policy=detail or "shape and markings are modeled on this mesh/material; no loose placeholder object",
            ))

    add_part_if_missing("DriverSeat", ("driverseat", "driver_seat", "seat"), [body_name], "#6F8F32", "matte padded seat")
    if not any("passenger" in p.name.lower() for p in parts):
        parts.append(PartSpec(
            name="PassengerSeat",
            connects_to=[body_name],
            color_hint="#6F8F32",
            texture_hint="matte padded seat",
            atomic=True,
            detail_policy="seat cushion, back, and headrest should read as an intentional seat assembly",
        ))
    add_part_if_missing("SteeringWheel", ("steering", "wheel_control"), [body_name], "#1A1A1A", "dark hard plastic or metal ring")
    add_part_if_missing("Windshield", ("windshield", "windscreen", "window", "glass"), [body_name], "#9AD7C7", "transparent glass")
    add_part_if_missing("Headlight_L", ("headlight", "headlamp"), [body_name], "#F3FFE8", "bright front light")
    if not any(part.name.lower() == "headlight_r" for part in parts):
        parts.append(PartSpec("Headlight_R", [body_name], "#F3FFE8", "bright front light"))
    add_part_if_missing("TailLight_L", ("taillight", "tail_light", "rear_light"), [body_name], "#FF2222", "red rear light")
    if not any(part.name.lower() == "taillight_r" for part in parts):
        parts.append(PartSpec("TailLight_R", [body_name], "#FF2222", "red rear light"))

    wheel_count = _wheel_count_from_subject(plan.subject)
    if wheel_count == 6:
        wheel_names = ["Wheel_FL", "Wheel_FM", "Wheel_FR", "Wheel_BL", "Wheel_BM", "Wheel_BR"]
    elif wheel_count == 4:
        wheel_names = ["Wheel_FL", "Wheel_FR", "Wheel_BL", "Wheel_BR"]
    else:
        wheel_names = []
    existing_wheel_count = sum(1 for part in parts if "wheel" in part.name.lower() and "steering" not in part.name.lower())
    if wheel_names and existing_wheel_count < len(wheel_names):
        existing_names = {part.name for part in parts}
        for name in wheel_names:
            if name not in existing_names:
                parts.append(PartSpec(
                    name=name,
                    connects_to=[body_name],
                    color_hint="#1A1A1A",
                    texture_hint="ribbed rubber tire with visible hub",
                    atomic=True,
                    detail_policy="tire tread and hub rings are mesh/material detail on the wheel, not loose floating trim",
                ))

    detail_parts = [
        part.name for part in parts
        if _part_name_matches(part, (
            "seat", "headrest", "steering", "windshield", "windscreen",
            "headlight", "headlamp", "taillight", "tail_light", "rear_light",
            "mirror", "bumper", "exhaust", "wheel",
        ))
    ]

    for phase in plan.phases:
        if phase.name == "secondary_masses":
            _append_unique(
                phase.vlm_criteria,
                "3/4 view: cockpit details are present as intentional geometry, including seats/headrests, a steering wheel, and windshield glass; they are not omitted or reduced to vague blobs.",
            )
        elif phase.name == "joint_coherence":
            _append_unique(
                phase.vlm_criteria,
                "Side and 3/4 views: wheels, seats, steering wheel, windshield, lights, mirrors, and bumper attach to the body with no floating gaps or impossible intersections.",
            )
        elif phase.name in ("material_colors", "material_slots"):
            _append_unique(
                phase.vlm_criteria,
                "Vehicle detail materials are separated: dark tires, visible hubs, transparent windshield, bright front lights, red rear lights, and distinct seat material.",
            )

    if detail_parts:
        _append_step_once(plan.verification_steps, VerificationStep(
            id="vehicle_detail_visibility",
            name="Vehicle detail visibility",
            kind="visibility",
            target_parts=detail_parts,
            views=["front", "side", "rear", "3/4"],
            depends_on=[],
            evidence=["render", "vlm", "bpy_scene", "object_mask"],
            claims=[
                "Seats/headrests are visible in the cockpit and read as seats, not generic blocks.",
                "The steering wheel is visible near the windshield/driver area and reads as a wheel or ring control.",
                "Front headlights and rear tail lights are visible in the appropriate views with distinct materials or colors.",
                "The windshield is transparent or glass-like and attached to the front cockpit edge.",
                "The side view shows the requested wheel count and placement, with tires attached under the body.",
            ],
            max_retries=3,
        ))

    _append_visual_claim_once(plan.visual_claims, VisualClaim(
        region="cockpit area",
        claim="seats/headrests and steering wheel are visible and identifiable",
        visual_indicator="distinct seat backs/headrests behind the pit or dashboard, plus a small ring/control in front of the driver area",
        severity="error",
    ))
    _append_visual_claim_once(plan.visual_claims, VisualClaim(
        region="front of vehicle",
        claim="front lights and windshield are visible",
        visual_indicator="paired bright headlights on the nose and a transparent windshield panel above the hood",
        severity="error",
    ))
    _append_visual_claim_once(plan.visual_claims, VisualClaim(
        region="side view",
        claim="requested wheel count and placement are visible",
        visual_indicator="three wheel positions on the visible side for a six-wheel vehicle, with matching opposite-side wheel objects in scene data",
        severity="error" if wheel_count == 6 else "warning",
    ))
    _append_visual_claim_once(plan.visual_claims, VisualClaim(
        region="rear of vehicle",
        claim="rear lights or tail marker details are visible",
        visual_indicator="red tail light material on the rear surface, separate from the body color",
        severity="warning",
    ))

    return plan


def _ensure_blade_weapon_detail_coverage(plan: BlenderPlan) -> BlenderPlan:
    """Add deterministic continuity/detail checks for blade weapon subjects.

    Long weapons are a known blind spot for generic visual checks: a render can
    contain a blade, guard, and handle while the blade misses the guard aperture
    or grip wrap floats as unrelated slats. These checks make those attachment
    and surface-detail requirements explicit even when the live planner is
    unavailable and the workflow falls back to a generic scaffold.
    """
    if not _BLADE_WEAPON_TERMS.search(plan.subject):
        return plan

    parts = plan.parts

    def add_part_if_missing(
        name: str,
        terms: tuple[str, ...],
        connects_to: list[str],
        color: str,
        texture: str,
        *,
        atomic: bool = True,
        detail: str = "",
        allowed_detail_objects: list[str] | None = None,
    ) -> None:
        if not _has_matching_part(parts, terms):
            parts.append(PartSpec(
                name=name,
                connects_to=connects_to,
                color_hint=color,
                texture_hint=texture,
                atomic=atomic,
                detail_policy=detail or "shape and markings are integrated into this part; no loose placeholder geometry",
                allowed_detail_objects=allowed_detail_objects or [],
            ))

    body_name = "Body"
    if not parts:
        parts.append(PartSpec(
            name="Body",
            connects_to=["Secondary"],
            color_hint="#8E9696",
            texture_hint="curved satin steel blade with visible sharpened edge",
            atomic=False,
            detail_policy="blade curvature, bevels, cutting edge, fuller/hamon lines, and tip geometry must be aligned to the blade surface",
            allowed_detail_objects=[
                "bright_edge_segment_*",
                "wavy_hamon_temper_line_on_blade",
                "subtle_folded_steel_grain_*",
            ],
        ))

    add_part_if_missing(
        "Secondary",
        ("guard", "tsuba", "crossguard", "secondary"),
        ["Body", "Handle"],
        "#B9862D",
        "round metal guard with visible aperture and fittings",
        atomic=False,
        detail="guard decorations/openwork are embedded on the guard face and must not hide blade continuity",
        allowed_detail_objects=[
            "tsuba_*",
            "raised_gold_tsuba_rivet_*",
        ],
    )
    add_part_if_missing(
        "Handle",
        ("handle", "grip", "tsuka", "hilt"),
        ["Secondary", "Pommel"],
        "#5B2B85",
        "wrapped purple grip",
        atomic=False,
        detail="wrap conforms to the cylindrical grip surface; no comb-like slats or floating straps",
        allowed_detail_objects=[
            "conforming_*_wrap_*",
            "embedded_ray_skin_diamond_*",
            "flush_red_menuki_accent_*",
        ],
    )
    add_part_if_missing(
        "BladeTang",
        ("tang", "habaki", "collar", "seppa"),
        ["Body", "Secondary", "Handle"],
        "#C19138",
        "metal collar/tang visibly bridging blade, guard, and grip",
        atomic=True,
        detail="a visible neck or tang passes through the guard so the blade is not detached",
    )
    add_part_if_missing(
        "Pommel",
        ("pommel", "kashira", "endcap"),
        ["Handle"],
        "#B9862D",
        "metal end cap attached to the handle",
        atomic=True,
        detail="end cap touches the grip end with no gap",
    )

    for phase in plan.phases:
        if phase.name == "secondary_masses":
            _append_unique(
                phase.vlm_criteria,
                "Side and 3/4 views: blade, guard/tsuba, handle, collar/tang, and pommel are all present and aligned along one continuous weapon axis.",
            )
        elif phase.name in ("joint_coherence", "geometry_quality"):
            _append_unique(
                phase.vlm_criteria,
                "The blade visibly passes through or into the guard/collar; there is no vertical offset, floating gap, or broken guard/blade junction.",
            )
            _append_unique(
                phase.vlm_criteria,
                "Handle wrap conforms to the grip surface as bands or helical wraps; it is not a row of disconnected comb-like slats.",
            )
        elif phase.name in ("material_colors", "material_slots"):
            _append_unique(
                phase.vlm_criteria,
                "Blade steel, guard/collar metal, wrapped grip, and pommel have distinct materials and colors.",
            )

    target_parts = [
        part.name for part in parts
        if _part_name_matches(part, (
            "body", "blade", "guard", "tsuba", "secondary", "handle",
            "grip", "tsuka", "tang", "habaki", "collar", "pommel", "kashira",
        ))
    ]
    if target_parts:
        _append_step_once(plan.verification_steps, VerificationStep(
            id="blade_weapon_continuity",
            name="Blade weapon continuity",
            kind="continuity",
            target_parts=target_parts,
            views=["side", "front", "3/4"],
            depends_on=[],
            evidence=["render", "vlm", "bpy_scene", "object_mask"],
            claims=[
                "The blade centerline enters the guard/collar and remains coaxial with the handle.",
                "The guard touches both the blade/collar and the handle with no visible impossible gap.",
                "The grip wrap lies on the handle surface instead of protruding as floating slats.",
                "The pommel is attached to the handle end.",
            ],
            max_retries=3,
        ))

    _append_visual_claim_once(plan.visual_claims, VisualClaim(
        region="guard and blade junction",
        claim="blade, collar, and guard are visibly connected and aligned",
        visual_indicator="the blade neck passes through the guard/collar without a vertical gap or offset",
        severity="error",
    ))
    _append_visual_claim_once(plan.visual_claims, VisualClaim(
        region="handle grip",
        claim="wrap detail conforms to the cylindrical handle",
        visual_indicator="black/purple wrap bands follow the grip surface rather than forming detached teeth or slats",
        severity="error",
    ))
    _append_visual_claim_once(plan.visual_claims, VisualClaim(
        region="overall side silhouette",
        claim="weapon reads as one continuous katana-like object",
        visual_indicator="handle, guard, collar, blade, curved tip, and pommel align along one continuous silhouette",
        severity="error",
    ))

    return plan


_TREE_TERMS = re.compile(r"(tree|maple|pine|foliage|leaf|leaves|forest|plant|garden)", re.I)
_WATER_TERMS = re.compile(r"(water|pond|lake|river|reflection|reflective|mirror)", re.I)


def _ensure_environment_detail_coverage(plan: BlenderPlan) -> BlenderPlan:
    """Add hard negative checks for common environment false positives.

    Broad VLM/SigLIP checks often accept a scene that contains the right colored
    blobs: red spheres can pass as "fall trees" and teal planes can pass as
    "water." These backstops make tree morphology and actual reflected shapes
    explicit whenever the subject or part catalog indicates they matter.
    """
    names_and_hints = " ".join(
        [plan.subject]
        + [
            f"{part.name} {part.texture_hint} {part.detail_policy}"
            for part in plan.parts
        ]
    )
    has_trees = bool(_TREE_TERMS.search(names_and_hints))
    has_water = bool(_WATER_TERMS.search(names_and_hints))

    tree_parts = [
        part.name for part in plan.parts
        if _TREE_TERMS.search(f"{part.name} {part.texture_hint} {part.detail_policy}")
    ]
    water_parts = [
        part.name for part in plan.parts
        if _WATER_TERMS.search(f"{part.name} {part.texture_hint} {part.detail_policy}")
    ]

    if has_trees and tree_parts:
        for phase in plan.phases:
            if phase.name in ("secondary_masses", "geometry_quality", "material_colors"):
                _append_unique(
                    phase.vlm_criteria,
                    "Trees must read as trees: visible tapering trunks plus branching limbs or branch stubs supporting irregular leaf/needle clusters; reject lollipop placeholders, single sphere/blob canopies, or lone cylinders with colored balls.",
                )
        _append_step_once(plan.verification_steps, VerificationStep(
            id="tree_morphology_not_blobs",
            name="Tree morphology rejects blob canopies",
            kind="geometry_quality",
            target_parts=tree_parts,
            views=["front", "side", "3/4"],
            depends_on=[],
            evidence=["render", "vlm", "object_mask"],
            claims=[
                "Each foreground tree has a visible tapering trunk and branching limbs or branch stubs supporting the canopy.",
                "Foliage is made of many small leaf clusters, leaf planes, needle tiers, or irregular canopy lobes with a broken silhouette.",
                "No required tree is represented as a single smooth sphere/blob sitting on a simple cylinder.",
                "Bark/branch material is visually distinct from foliage material.",
            ],
            max_retries=3,
        ))
        _append_visual_claim_once(plan.visual_claims, VisualClaim(
            region="foreground and background trees",
            claim="trees have tapering trunks, visible branch structure, and irregular clustered foliage rather than sphere/blob placeholders",
            visual_indicator="many small leaf or needle clusters create a broken canopy silhouette; branch/trunk forms support the foliage; not a smooth ball on a cylinder",
            severity="error",
        ))

    if has_water and water_parts:
        for phase in plan.phases:
            if phase.name in ("material_colors", "lights_and_camera"):
                _append_unique(
                    phase.vlm_criteria,
                    "Water must show real reflections: recognizable mirrored pavilion/tree shapes aligned below the source objects and distorted by ripple/wave detail; reject flat teal planes or unrelated white streak marks.",
                )
        _append_step_once(plan.verification_steps, VerificationStep(
            id="water_reflection_actual_mirrors",
            name="Water reflection contains mirrored scene shapes",
            kind="material",
            target_parts=water_parts,
            views=["front", "3/4"],
            depends_on=[],
            evidence=["render", "vlm", "material_id"],
            claims=[
                "The water contains recognizable mirrored silhouettes or color bands from the pavilion and nearby trees.",
                "Reflected shapes are vertically aligned under the real objects and visibly distorted by ripple/wave detail.",
                "The water is not merely a flat blue/teal plane, transparent sheet, or a few painted white highlight strokes.",
            ],
            max_retries=3,
        ))
        _append_visual_claim_once(plan.visual_claims, VisualClaim(
            region="water surface below the pavilion and trees",
            claim="water shows recognizable distorted mirror reflections of the pavilion and trees, not just flat color or painted streaks",
            visual_indicator="gold/dark roof and red/yellow/green tree shapes appear inverted or stretched on the pond surface and align below the real objects",
            severity="error",
        ))

    return plan


def _ensure_subject_detail_coverage(plan: BlenderPlan) -> BlenderPlan:
    plan = _ensure_vehicle_detail_coverage(plan)
    plan = _ensure_blade_weapon_detail_coverage(plan)
    plan = _ensure_environment_detail_coverage(plan)
    return plan


def _parse_plan(subject: str, raw_json: str) -> BlenderPlan:
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise TypeError(f"plan root must be a JSON object, got {type(data).__name__}")
    parts = [
        PartSpec(
            name=pt["name"],
            connects_to=pt.get("connects_to", []),
            color_hint=pt.get("color_hint", ""),
            texture_hint=pt.get("texture_hint", ""),
            atomic=pt.get("atomic", True),
            detail_policy=pt.get("detail_policy", ""),
            allowed_detail_objects=pt.get("allowed_detail_objects", []),
        )
        for pt in data.get("parts", [])
    ]
    phases = []
    for p in data["phases"]:
        phases.append(BuildPhase(
            phase_num=p["phase_num"],
            name=p["name"],
            description=p["description"],
            build_hints=p.get("build_hints", []),
            rubric=[],
            max_retries=p.get("max_retries", 3),
            max_generations=p.get("max_generations", 1),
            verify_intro=p.get("verify_intro", ""),
            vlm_criteria=p.get("vlm_criteria", []),
        ))
    visual_claims = [
        VisualClaim(
            region=v["region"],
            claim=v["claim"],
            visual_indicator=v["visual_indicator"],
            severity=v.get("severity", "error"),
        )
        for v in data.get("visual_claims", [])
    ]
    verification_steps = [
        VerificationStep(
            id=s["id"],
            name=s["name"],
            kind=s["kind"],
            target_parts=s.get("target_parts", []),
            views=s.get("views", []),
            depends_on=s.get("depends_on", []),
            evidence=s.get("evidence", []),
            claims=s.get("claims", []),
            max_retries=s.get("max_retries", 3),
        )
        for s in data.get("verification_steps", [])
    ]
    plan = BlenderPlan(
        subject=subject,
        phases=phases,
        parts=parts,
        visual_claims=visual_claims,
        verification_steps=verification_steps,
    )
    return _ensure_subject_detail_coverage(plan)


def generate_plan(
    subject: str,
    env_file: Path,
    text_model: str = "gemini-2.5-flash",
    reference_images: "list[Path]" = (),
) -> "BlenderPlan":
    """Call Gemini to generate a subject-specific progressive build plan.

    When reference_images are provided (silhouette block-out, blueprint views),
    they are passed as multimodal context so proportions and part shapes are
    grounded in actual visual references rather than the subject string alone.
    """
    prompt = _PLAN_PROMPT.format(subject=subject)
    if reference_images:
        from blender_vision_critic.gemini_client import call_gemini_text_with_images
        preamble = (
            "══════════════════════════════════════════════\n"
            "REFERENCE IMAGES ARE ATTACHED — READ THEM FIRST\n"
            "══════════════════════════════════════════════\n"
            "Image 1: initial concept render (palette, material, tactile texture, fine detail)\n"
            "Image 2: silhouette block-out (primitive masses, clay shading only)\n"
            "Image 3: multi-view blueprint/wireframe (side, 3/4, front, rear layout)\n\n"
            "MANDATORY before writing any JSON:\n"
            "  • Describe the Body's silhouette shape in words.\n"
            "  • State whether the body is OPEN (hollow, you can see inside)\n"
            "    or CLOSED (solid shell, no visible interior).\n"
            "  • Estimate the X:Z proportion ratio from the silhouette.\n"
            "  • Identify where each part sits relative to the whole.\n\n"
            "All build_hints, vlm_criteria, and verification_steps MUST match\n"
            "what you observe in these images. Use Image 1 for final material\n"
            "colors, tactile texture, and fine semantic details; never treat\n"
            "clay grey in Images 2-3 as final material evidence. The subject\n"
            "name is just a label.\n"
            "DO NOT apply name-based shape assumptions.\n\n"
        )
        raw = call_gemini_text_with_images(
            prompt=preamble + prompt,
            image_paths=list(reference_images),
            model=text_model,
            env_file=env_file,
        )
    else:
        from blender_vision_critic.gemini_client import call_gemini_text
        raw = call_gemini_text(prompt=prompt, model=text_model, env_file=env_file)
    stripped = _strip_fences(raw)
    try:
        return _parse_plan(subject, stripped)
    except json.JSONDecodeError:
        try:
            return _parse_plan(subject, _repair_json(stripped))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RuntimeError(
                f"Plan generation returned unparseable JSON: {exc}\n\nRaw (first 600 chars):\n{raw[:600]}"
            ) from exc
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            f"Plan generation returned unparseable JSON: {exc}\n\nRaw (first 600 chars):\n{raw[:600]}"
        ) from exc


# ---------------------------------------------------------------------------
# Fallback plan for dry-run / offline use
# ---------------------------------------------------------------------------

def fallback_plan(subject: str) -> BlenderPlan:
    """Generic 7-phase plan used when dry_run=True or Gemini is unavailable."""
    plan = BlenderPlan(
        subject=subject,
        phases=[
            BuildPhase(
                phase_num=1,
                name="scene_setup",
                description="Clear all mesh and light objects for a clean start",
                build_hints=[
                    "bpy.ops.object.select_all(action='SELECT')",
                    "bpy.ops.object.delete()",
                ],
                verify_intro="Scene is empty of meshes and lights",
                max_retries=2,
                rubric=[],
            ),
            BuildPhase(
                phase_num=2,
                name="primary_mass",
                description="Add the dominant silhouette-defining mesh from the reference views",
                build_hints=[
                    "Create 'Body' as the dominant silhouette-defining mesh, using the reference views to choose its long axis and proportions",
                    "Do not assume the largest circular or decorative detail is the body; preserve the full subject silhouette from side, front, rear, and 3/4 views",
                    "bpy.ops.object.transform_apply(scale=True)",
                ],
                verify_intro="Primary mass matches the dominant reference silhouette",
                max_retries=3,
                vlm_criteria=[
                    "Side, front, rear, and 3/4 views: Body follows the dominant silhouette and proportions from the reference rather than a generic sphere, cube, or decorative sub-part.",
                    "Body is oriented along the subject's observed main axis; long, flat, or radial subjects are not forced into a vertical stacked layout.",
                ],
                rubric=[],
            ),
            BuildPhase(
                phase_num=3,
                name="secondary_masses",
                description="Add secondary parts at their observed positions around the primary mesh",
                build_hints=[
                    "Create secondary parts using the exact part names from the parts catalog when present; otherwise use 'Secondary' only as a temporary placeholder",
                    "Place secondary parts according to the reference views and adjacency, not by a fixed Z-above-Body rule",
                    "Connected parts must visibly touch the primary mesh or their catalog neighbors with no floating gaps",
                ],
                verify_intro="Secondary masses follow reference-grounded placement and adjacency",
                max_retries=3,
                vlm_criteria=[
                    "Front, side, and 3/4 views: each secondary part sits where it appears in the reference and does not drift into a generic top/bottom hierarchy.",
                    "All connected parts visibly touch their neighbors with no floating pieces, impossible intersections, or broken joints.",
                ],
                rubric=[],
            ),
            BuildPhase(
                phase_num=4,
                name="geometry_quality",
                description="Apply smooth shading; confirm vertex counts are adequate",
                build_hints=[
                    "Select all mesh objects and run bpy.ops.object.shade_smooth()",
                    "Ensure each main mesh has at least 100 vertices",
                ],
                verify_intro="All meshes use smooth shading and have sufficient vertex density",
                max_retries=2,
                vlm_criteria=[
                    "The model reads as coherent shaped meshes aligned to the reference views, not a collection of unrelated primitive placeholders.",
                    "Surface breaks, bevels, openings, and tips or edges are integrated into the intended catalog parts.",
                ],
                rubric=[],
            ),
            BuildPhase(
                phase_num=5,
                name="material_slots",
                description="Assign materials — every mesh object must have a material slot",
                build_hints=[
                    "Create named materials for each distinct part",
                    "Assign via obj.data.materials.append(mat) for each mesh",
                ],
                verify_intro="Every mesh has a non-None material in slot 0",
                max_retries=3,
                rubric=[],
            ),
            BuildPhase(
                phase_num=6,
                name="material_colors",
                description="Tune Principled BSDF base colors to match the subject's palette",
                build_hints=[
                    "Access color via mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value",
                    "Channel indices: R=0, G=1, B=2",
                    "Set roughness to 0.5-0.8 for most surfaces",
                ],
                verify_intro="Primary material base color is non-black and uses nodes",
                max_retries=3,
                rubric=[],
            ),
            BuildPhase(
                phase_num=7,
                name="lights_and_camera",
                description="Add key light + fill, position camera with 35-85mm lens",
                build_hints=[
                    "Add a SUN or SPOT type key light at energy >= 3.0",
                    "Add an AREA fill light at energy >= 100",
                    "Camera lens: bpy.context.scene.camera.data.lens = 50",
                    "bpy.context.scene.camera must be set",
                ],
                verify_intro="At least 2 lights exist; camera is set with a normal focal length",
                max_retries=3,
                rubric=[],
            ),
        ],
        verification_steps=[
            VerificationStep(
                id="subject_multi_view_silhouette",
                name="Subject multi-view silhouette",
                kind="multi_view_silhouette",
                target_parts=["Body"],
                views=["front", "side", "rear", "3/4"],
                depends_on=[],
                evidence=["render", "multi_view_siglip", "vlm"],
                claims=[
                    "The main subject matches the reference silhouette from front, side, rear, and 3/4 views.",
                    "The primary mass is not only correct from a single beauty camera.",
                ],
                max_retries=3,
            ),
            VerificationStep(
                id="part_continuity",
                name="Part continuity",
                kind="continuity",
                target_parts=["Body", "Secondary"],
                views=["front", "side", "3/4"],
                depends_on=["subject_multi_view_silhouette"],
                evidence=["render", "vlm", "bpy_scene"],
                claims=[
                    "Connected parts visibly touch with no floating pieces or impossible gaps.",
                    "Supports, appendages, or secondary masses remain attached in front and side views.",
                ],
                max_retries=3,
            ),
            VerificationStep(
                id="dominant_surface_texture",
                name="Dominant surface texture",
                kind="texture",
                target_parts=["Body", "Secondary"],
                views=["front", "3/4"],
                depends_on=["subject_multi_view_silhouette"],
                evidence=["render", "vlm", "material_id"],
                claims=[
                    "Dominant materials show the tactile texture implied by the reference, not just flat base colors.",
                    "Fabric, fur, wood, skin, or other surface detail is visible where the reference shows it.",
                ],
                max_retries=3,
            ),
        ],
        visual_claims=[
            VisualClaim(
                region="center of image",
                claim="the main subject is visible and identifiable",
                visual_indicator="a distinct 3D object occupying the central region, not just a flat color or empty background",
                severity="error",
            ),
            VisualClaim(
                region="overall image",
                claim="subject occupies 35-70% of the image area (not too small, not clipped)",
                visual_indicator="object edges visible on all sides with some dark background showing around them",
                severity="warning",
            ),
            VisualClaim(
                region="overall image",
                claim="at least two visually distinct colors or materials visible",
                visual_indicator="recognizable color variation between parts — not a flat single-material clay render",
                severity="warning",
            ),
        ],
    )
    return _ensure_subject_detail_coverage(plan)
