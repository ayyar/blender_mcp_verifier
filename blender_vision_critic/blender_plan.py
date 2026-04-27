"""Subject-aware Blender build plan with progressive visual verification.

Each BuildPhase targets one discrete scene element and carries concrete build
hints plus per-phase VLM criteria. The active workflow relies on rendered
evidence: multi-view silhouette checks, localized visual claims, texture
claims, and continuity/attachment claims. The `rubric` field remains in the
schema for compatibility but generated online plans leave it empty.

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
    max_generations: int = 1  # variants to generate; best rubric score wins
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

Reference silhouette and blueprint images are attached. They are the ONLY
source of truth for shape, proportions, topology, surface texture, and visible
part continuity. The subject name is a label, not a description. Before writing
build_hints or visual criteria, answer:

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

──────────────────────────────────────────────────────────────────────────────
STEP 0 — PARTS CATALOG

List every discrete mesh object the scene needs. Each part gets a unique bpy
object name (Python-safe, no spaces). State adjacency, observed color, and
observed surface texture. Include a short "note" describing WHERE the part
lives in the reference image and which parts it visibly touches.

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

Phase 2 rubric for an open shell — confirm shell has a real opening:
  import bmesh as _bm2
  _o2 = bpy.data.objects.get('Body')
  if _o2:
      _b2 = _bm2.new(); _b2.from_mesh(_o2.data); _b2.edges.ensure_lookup_table()
      _r2 = sum(1 for e in _b2.edges if not e.is_manifold); _b2.free(); _r2
  else: 0
  operator ">=" expected "20"   (boundary = open rim; adjust for your mesh density)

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

6-10 LOCALIZED visual claims describing what should be VISIBLE in the final render
and companion orthographic views. WHERE + WHAT format. Derive descriptions from
the reference images, not the name.

Required final-claim coverage:
  • at least two silhouette claims covering different views from the blueprint
    (for example front + side, or side + rear)
  • at least one texture/tactile claim for the dominant material
  • at least one continuity/attachment claim for each important support or joint
  • at least one localized visibility claim for each visually important part
  • for any atomic decorated part, at least one claim that says the decoration
    reads as surface detail on that part, not separate floating trim

One claim per distinct part. Severity "error" = must fix; "warning" = log only.

──────────────────────────────────────────────────────────────────────────────
max_generations per phase:
  max_generations=1  — deterministic (scene_setup, lights_and_camera)
  max_generations=2  — modest ambiguity (secondary_masses, material_slots)
  max_generations=3  — high visual ambiguity (primary_mass, material_colors, joint_coherence)

build_hints: concrete, ordered bpy Python lines. MUST use exact object names from bpy_checks.
ALL scale assignments must be followed by bpy.ops.object.transform_apply(scale=True)
so that obj.dimensions reflects the true size when rubric checks run.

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
      "verify_intro": "one-sentence summary of what rubric checks",
      "max_retries": 2,
      "max_generations": 1,
      "vlm_criteria": ["plain-English visual claim grounded in reference image (omit for phase 1)"],
      "rubric": [
        {{
          "claim": "human-readable claim",
          "bpy_check": "one-line Python expression (or multi-line for joint checks)",
          "operator": "==",
          "expected": "0",
          "severity": "error"
        }}
      ]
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
    """Escape literal newlines/tabs inside JSON string values."""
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


def _parse_plan(subject: str, raw_json: str) -> BlenderPlan:
    data = json.loads(raw_json)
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
        rubric = [
            RubricItem(
                claim=r["claim"],
                bpy_check=r["bpy_check"],
                operator=r["operator"],
                expected=r["expected"],
                severity=r.get("severity", "error"),
            )
            for r in p.get("rubric", [])
        ]
        phases.append(BuildPhase(
            phase_num=p["phase_num"],
            name=p["name"],
            description=p["description"],
            build_hints=p.get("build_hints", []),
            rubric=rubric,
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
    return BlenderPlan(
        subject=subject,
        phases=phases,
        parts=parts,
        visual_claims=visual_claims,
        verification_steps=verification_steps,
    )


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
            "Image 1: silhouette block-out (primitive masses, clay shading)\n"
            "Image 2: multi-view blueprint (front, side, rear, 3/4)\n\n"
            "MANDATORY before writing any JSON:\n"
            "  • Describe the Body's silhouette shape in words.\n"
            "  • State whether the body is OPEN (hollow, you can see inside)\n"
            "    or CLOSED (solid shell, no visible interior).\n"
            "  • Estimate the X:Z proportion ratio from the silhouette.\n"
            "  • Identify where each part sits relative to the whole.\n\n"
            "All build_hints, vlm_criteria, and verification_steps MUST match\n"
            "what you observe in these images. The subject name is just a label.\n"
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
    return BlenderPlan(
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
                rubric=[
                    RubricItem(
                        claim="No mesh objects remain in scene",
                        bpy_check="len([o for o in bpy.context.scene.objects if o.type=='MESH'])",
                        operator="==", expected="0", severity="error",
                    ),
                    RubricItem(
                        claim="No light objects remain in scene",
                        bpy_check="len([o for o in bpy.context.scene.objects if o.type=='LIGHT'])",
                        operator="==", expected="0", severity="warning",
                    ),
                ],
            ),
            BuildPhase(
                phase_num=2,
                name="primary_mass",
                description="Add main body primitive — largest silhouette-defining shape",
                build_hints=[
                    "Add a UV sphere or cube as 'Body'; position at world origin",
                    "Scale to match subject's rough proportions",
                    "bpy.ops.object.transform_apply(scale=True)",
                ],
                verify_intro="Primary mass exists with reasonable minimum dimensions",
                max_retries=3,
                rubric=[
                    RubricItem(
                        claim="Object 'Body' exists in scene",
                        bpy_check="bpy.data.objects.get('Body') is not None",
                        operator="==", expected="True", severity="error",
                    ),
                    RubricItem(
                        claim="Body spans at least 0.3 m in every axis",
                        bpy_check="min(bpy.data.objects['Body'].dimensions) if bpy.data.objects.get('Body') else 0.0",
                        operator=">=", expected="0.3", severity="warning",
                    ),
                ],
            ),
            BuildPhase(
                phase_num=3,
                name="secondary_masses",
                description="Add secondary elements — backrest, appendages, or sub-volumes",
                build_hints=[
                    "Name the secondary object 'Secondary'",
                    "Position it relative to Body so their centres differ by > 0.3 m in Z",
                ],
                verify_intro="Secondary mass is above the primary mass in Z",
                max_retries=3,
                rubric=[
                    RubricItem(
                        claim="Object 'Secondary' exists",
                        bpy_check="bpy.data.objects.get('Secondary') is not None",
                        operator="==", expected="True", severity="error",
                    ),
                    RubricItem(
                        claim="Secondary is above Body in Z by at least 0.3 m",
                        bpy_check="(bpy.data.objects['Secondary'].location.z - bpy.data.objects['Body'].location.z) if (bpy.data.objects.get('Secondary') and bpy.data.objects.get('Body')) else -99.0",
                        operator=">", expected="0.3", severity="error",
                    ),
                ],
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
                rubric=[
                    RubricItem(
                        claim="Body mesh has >= 100 vertices",
                        bpy_check="len(bpy.data.objects['Body'].data.vertices) if bpy.data.objects.get('Body') else 0",
                        operator=">=", expected="100", severity="warning",
                    ),
                    RubricItem(
                        claim="Body mesh uses smooth shading on all polygons",
                        bpy_check="all(p.use_smooth for p in bpy.data.objects['Body'].data.polygons) if bpy.data.objects.get('Body') else False",
                        operator="==", expected="True", severity="warning",
                    ),
                ],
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
                rubric=[
                    RubricItem(
                        claim="Every mesh object has at least one material slot with a material",
                        bpy_check="all(len(o.material_slots) > 0 and o.material_slots[0].material is not None for o in bpy.context.scene.objects if o.type == 'MESH')",
                        operator="==", expected="True", severity="error",
                    ),
                ],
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
                rubric=[
                    RubricItem(
                        claim="Body material uses node tree (not solid flat color)",
                        bpy_check="(bpy.data.objects['Body'].material_slots[0].material.use_nodes) if (bpy.data.objects.get('Body') and len(bpy.data.objects['Body'].material_slots) > 0 and bpy.data.objects['Body'].material_slots[0].material) else False",
                        operator="==", expected="True", severity="error",
                    ),
                    RubricItem(
                        claim="Body material base color has at least one channel > 0.1 (not pitch black)",
                        bpy_check="max(bpy.data.objects['Body'].material_slots[0].material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value[:3]) if (bpy.data.objects.get('Body') and len(bpy.data.objects['Body'].material_slots) > 0 and bpy.data.objects['Body'].material_slots[0].material and bpy.data.objects['Body'].material_slots[0].material.use_nodes) else 0.0",
                        operator=">", expected="0.1", severity="error",
                    ),
                ],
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
                rubric=[
                    RubricItem(
                        claim="At least 2 light objects in scene",
                        bpy_check="len([o for o in bpy.context.scene.objects if o.type == 'LIGHT'])",
                        operator=">=", expected="2", severity="error",
                    ),
                    RubricItem(
                        claim="Strongest light has energy > 1.0",
                        bpy_check="max((o.data.energy for o in bpy.context.scene.objects if o.type == 'LIGHT'), default=0.0)",
                        operator=">", expected="1.0", severity="error",
                    ),
                    RubricItem(
                        claim="Scene camera is set",
                        bpy_check="bpy.context.scene.camera is not None",
                        operator="==", expected="True", severity="error",
                    ),
                    RubricItem(
                        claim="Camera focal length is in 28-100mm range (natural perspective)",
                        bpy_check="bpy.context.scene.camera.data.lens if bpy.context.scene.camera else 0.0",
                        operator=">=", expected="28.0", severity="warning",
                    ),
                    RubricItem(
                        claim="Camera is elevated (Z > 1.0 m) for a 3/4 view",
                        bpy_check="bpy.context.scene.camera.location.z if bpy.context.scene.camera else 0.0",
                        operator=">", expected="1.0", severity="warning",
                    ),
                ],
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
