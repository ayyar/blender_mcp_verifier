"""LLM-as-a-Verifier inspired stage-image verification helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from blender_vision_critic.gemini_client import get_genai_client, load_image_for_google
from blender_vision_critic.models import Stage


DEFAULT_GRANULARITY = 10
DEFAULT_N_VERIFICATIONS = 1
VISIBLE_GEOMETRY_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
# The blueprint reduction stage asks for this exact 2x2 layout:
# top-left side, top-right 3/4, bottom-left front, bottom-right rear.
BLUEPRINT_VIEW_ORDER = ("side", "3/4", "front", "rear")
BLUEPRINT_VIEW_FILENAMES = {
    "front": "blueprint_front.png",
    "side": "blueprint_side.png",
    "rear": "blueprint_rear.png",
    "3/4": "blueprint_three_quarter.png",
}

# Lazy-loaded SigLIP2 model cache — loaded once per process.
_MODEL_CACHE: dict = {}
_SIGLIP2_MODEL = "google/siglip2-base-patch16-224"


def _load_siglip2():
    if _SIGLIP2_MODEL not in _MODEL_CACHE:
        from transformers import AutoModel, AutoProcessor
        model = AutoModel.from_pretrained(_SIGLIP2_MODEL)
        processor = AutoProcessor.from_pretrained(_SIGLIP2_MODEL)
        model.eval()
        _MODEL_CACHE[_SIGLIP2_MODEL] = (model, processor)
    return _MODEL_CACHE[_SIGLIP2_MODEL]


def compare_to_reference(
    render_path: Path,
    reference_path: Path,
    min_similarity: float = 0.4,
) -> dict:
    """SigLIP2 image-image cosine similarity between a render and the reference silhouette.

    Fast structural pre-filter run before every VLM call. A score below min_similarity
    means the render is visually unrelated to the reference — retry immediately without
    spending a Gemini call.

    Score ranges (approximate):
      < 0.4  very different shape/composition
      0.4-0.6  rough structural resemblance
      > 0.6  clearly similar

    Returns:
        {"similarity": float, "passed": bool, "model": str}
        {"similarity": None, "passed": None, "error": str}  # if unavailable
    """
    try:
        import torch
        from PIL import Image as _PILImage
        model, processor = _load_siglip2()

        img_render = _PILImage.open(render_path).convert("RGB")
        img_ref = _PILImage.open(reference_path).convert("RGB")

        with torch.no_grad():
            inputs = processor(images=[img_render, img_ref], return_tensors="pt", padding=True)
            feats = model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            similarity = float(feats[0] @ feats[1])

        return {
            "similarity": round(similarity, 4),
            "passed": similarity >= min_similarity,
            "model": _SIGLIP2_MODEL,
        }
    except Exception as exc:
        return {"similarity": None, "passed": None, "error": str(exc)}


def split_blueprint_sheet(
    blueprint_path: Path,
    output_dir: Path | None = None,
    *,
    view_order: tuple[str, str, str, str] = BLUEPRINT_VIEW_ORDER,
    trim_fraction: float = 0.015,
) -> dict[str, Path]:
    """Split a 2x2 blueprint sheet into named per-view reference images.

    The reduction stage asks the image model for a clean tiled sheet in row-major
    order: side, 3/4, front, then rear. This helper turns that sheet into the
    files consumed by compare_view_set so each Blender camera view is scored
    independently instead of comparing one render to the whole sheet.

    Args:
        blueprint_path: Path to 04_blueprint_views.png.
        output_dir: Directory for split files. Defaults to blueprint_path.parent.
        view_order: Row-major names for the four quadrants.
        trim_fraction: Fraction of each quadrant edge to trim to remove divider
            lines and grid gutters. Set to 0 to keep exact quadrants.

    Returns:
        {"front": Path(...), "side": Path(...), "rear": Path(...), "3/4": Path(...)}
    """
    if len(view_order) != 4:
        raise ValueError("view_order must contain exactly four view names")

    output_dir = output_dir or blueprint_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from PIL import Image as _PILImage
    except Exception as exc:
        raise RuntimeError("Pillow is required to split blueprint sheets") from exc

    image = _PILImage.open(blueprint_path).convert("RGB")
    width, height = image.size
    half_width = width // 2
    half_height = height // 2
    trim_x = max(0, int(half_width * trim_fraction))
    trim_y = max(0, int(half_height * trim_fraction))

    boxes = [
        (0, 0, half_width, half_height),
        (half_width, 0, width, half_height),
        (0, half_height, half_width, height),
        (half_width, half_height, width, height),
    ]
    paths: dict[str, Path] = {}
    for view, (left, top, right, bottom) in zip(view_order, boxes):
        crop = image.crop((
            left + trim_x,
            top + trim_y,
            right - trim_x,
            bottom - trim_y,
        ))
        filename = BLUEPRINT_VIEW_FILENAMES.get(view, f"blueprint_{view.replace('/', '_')}.png")
        path = output_dir / filename
        crop.save(path)
        paths[view] = path

    return paths


def compare_view_set(
    render_paths: dict[str, Path],
    reference_paths: dict[str, Path],
    min_similarity: float = 0.4,
    *,
    compare_fn=None,
) -> dict:
    """Compare matching named views and fail if any required view fails.

    This is the structural gate for blueprint-derived checks: front, side, rear,
    and 3/4 renders should be compared independently instead of letting one
    favorable beauty camera hide bad silhouette or continuity problems.

    Args:
        render_paths: Map like {"front": Path(...), "side": Path(...)}.
        reference_paths: Matching map of reference images for those views.
        min_similarity: Per-view pass threshold.
        compare_fn: Test seam; defaults to compare_to_reference.

    Returns:
        {
          "passed": bool,
          "mean_similarity": float | None,
          "views": {"front": {"similarity": ..., "passed": ...}, ...},
          "missing_views": ["rear"],
        }
    """
    compare = compare_fn or compare_to_reference
    required_views = sorted(reference_paths)
    missing_views = [view for view in required_views if view not in render_paths]
    views: dict[str, dict] = {}
    similarities: list[float] = []

    for view in required_views:
        if view in missing_views:
            views[view] = {"similarity": None, "passed": False, "error": "missing render"}
            continue
        result = compare(
            render_path=render_paths[view],
            reference_path=reference_paths[view],
            min_similarity=min_similarity,
        )
        views[view] = result
        if isinstance(result.get("similarity"), (int, float)):
            similarities.append(float(result["similarity"]))

    explicit_failures = [
        view for view, result in views.items()
        if result.get("passed") is False
    ]
    unavailable = [
        view for view, result in views.items()
        if result.get("passed") is None
    ]
    return {
        "passed": not missing_views and not explicit_failures and len(unavailable) < len(required_views),
        "mean_similarity": (sum(similarities) / len(similarities)) if similarities else None,
        "views": views,
        "missing_views": missing_views,
        "failed_views": sorted(set(explicit_failures + missing_views)),
        "unavailable_views": unavailable,
    }


def stage_claims(stage: Stage, subject: str, criteria_count: int = 3) -> list[str]:
    criteria_by_stage = {
        "01_silhouette_blocks": [
            f"The image is a clean primitive-mass block-out for a {subject}.",
            "The image preserves the dominant silhouette and rough proportions of the input subject.",
            "The image shows only large construction masses, with no text, title, labels, annotations, or decorative clutter.",
            "The block-out is simple enough to model from a small number of shaped meshes, bevels, and cuts.",
        ],
        "02_extreme_low_poly_wireframe": [
            f"The image is an extreme low-poly wireframe reference for a {subject}.",
            "The image preserves the subject silhouette and primary design lines from the input.",
            "Visible mesh edges sit on flat shaded faces; the result is not a photoreal render or painted illustration.",
            "The image contains no text, title, labels, or annotations.",
        ],
        "03_medium_low_poly_wireframe": [
            f"The image is a medium low-poly modeling reference for a {subject}.",
            "The wireframe shows secondary topology such as bevel zones, openings, panel breaks, support attachment points, or surface-detail zones.",
            "The subject proportions and camera-relative pose remain consistent with the input.",
            "The image contains no text, title, labels, or annotations.",
        ],
        "04_blueprint_views": [
            f"The image is a four-quadrant Blender blueprint sheet for a {subject}.",
            "The quadrants are in the required order: top-left side view, top-right 3/4 view, bottom-left front view, bottom-right rear view.",
            "Each quadrant shows a complete, distinct view of the same object; side/front/rear views are not swapped or duplicated.",
            "The sheet contains no title, view labels, arrows, callouts, source filenames, or other text annotations.",
            "The wireframe reveals topology loops, bevel zones, openings, attachment points, and surface-detail zones usable for mesh alignment.",
        ],
        "05_build_from_primitives": [
            f"The image shows a temporary block-out scaffold for a {subject}, not a final mesh target.",
            "Major masses are aligned to the blueprint silhouette and proportions.",
            "The image avoids arbitrary primitive-kit clutter, loose decorative slats, floating trim, and unrelated helper objects.",
            "The scaffold remains useful as a starting point for coherent shaped meshes.",
            "The image contains no text, title, labels, or annotations.",
        ],
        "06_build_with_bevels_and_cuts": [
            f"The image shows a coherent low-poly mesh pass for a {subject}.",
            "Bevels, loop cuts, openings, panel/material slots, and surface details are integrated into shaped catalog parts.",
            "The model does not read as unrelated cubes, cylinders, torus rings, or loose helper objects.",
            "The mesh pass remains aligned to the blueprint silhouette and important attachment points.",
            "The image contains no text, title, labels, or annotations.",
        ],
        "07_final_low_poly_target": [
            f"The image is a final low-poly target reference for a {subject}.",
            "The target reads as coherent shaped meshes aligned to the blueprint views, not a stacked primitive-kit assembly.",
            "Markings, seams, grooves, and panel lines are embedded as mesh/material detail rather than separate floating trim.",
            "The final target preserves the subject silhouette, proportions, important parts, and simplified materials.",
            "The image contains no text, title, labels, or annotations.",
        ],
    }
    if stage.name in criteria_by_stage:
        return criteria_by_stage[stage.name]

    criteria = [
        f"The image is a useful modeling reference for a {subject}.",
        "The image follows the requested stage style or abstraction level.",
        "The image preserves the main subject silhouette and proportions.",
        "The image keeps geometry visually separable for Blender construction.",
        "The image avoids distracting text, background clutter, and invented subjects.",
    ]
    return criteria[:criteria_count]


def _part_value(part, field: str, default=None):
    if isinstance(part, dict):
        return part.get(field, default)
    return getattr(part, field, default)


def check_scene_part_integrity(
    objects: list[dict],
    parts: list,
    *,
    ignore_names: set[str] | None = None,
) -> dict:
    """Detect visible geometry that is not part of the generated parts catalog.

    This catches the common "looks right but is topologically wrong" failure:
    rings, spokes, seams, bumps, or other detail objects get added as separate
    meshes/curves even though the reference shows them as surface detail on one
    part. Visual scoring can pass those renders; scene integrity must fail them.

    Args:
        objects: Scene-object summaries with at least name/type/visible fields.
        parts: PartSpec instances or dicts from the handoff manifest.
        ignore_names: Optional visible geometry names to ignore, e.g. floor.

    Returns:
        {
          "passed": bool,
          "expected_parts": [...],
          "missing_parts": [...],
          "extraneous_objects": [...],
          "atomic_detail_violations": {"Pit": [...]},
        }
    """
    ignored = set(ignore_names or ())
    expected: set[str] = set()
    allowed: set[str] = set()
    atomic_parts: set[str] = set()

    for part in parts:
        name = _part_value(part, "name")
        if not name:
            continue
        expected.add(name)
        allowed.add(name)
        allowed.update(_part_value(part, "allowed_detail_objects", []) or [])
        if _part_value(part, "atomic", True):
            atomic_parts.add(name)

    visible_geometry = []
    for obj in objects:
        name = str(obj.get("name", ""))
        if not name or name in ignored:
            continue
        if obj.get("type") not in VISIBLE_GEOMETRY_TYPES:
            continue
        if obj.get("visible") is False or obj.get("hide_viewport") is True:
            continue
        visible_geometry.append(name)

    visible_set = set(visible_geometry)
    missing_parts = sorted(expected - visible_set)
    extraneous_objects = sorted(name for name in visible_geometry if name not in allowed)

    atomic_detail_violations: dict[str, list[str]] = {}
    for part_name in sorted(atomic_parts):
        prefix = f"{part_name}_"
        related = [
            name for name in extraneous_objects
            if name.startswith(prefix) or part_name.lower() in name.lower()
        ]
        if related:
            atomic_detail_violations[part_name] = related

    return {
        "passed": not missing_parts and not extraneous_objects and not atomic_detail_violations,
        "expected_parts": sorted(expected),
        "missing_parts": missing_parts,
        "extraneous_objects": extraneous_objects,
        "atomic_detail_violations": atomic_detail_violations,
    }


def _clean_json_text(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    return text


def _build_verify_prompt(
    claims: list[str],
    granularity: int,
    *,
    use_cot: bool,
    has_reference: bool,
) -> str:
    """Build the verification prompt, optionally with CoT reasoning steps."""
    if has_reference:
        preamble = (
            "You are given two images: [A] the concept reference and [B] the Blender render.\n"
            "Score each claim by comparing the render B to the reference A.\n"
            "If the reference clearly shows something that the render lacks, score that claim low."
        )
    else:
        preamble = "Verify the render against these claims."

    claims_json = json.dumps(claims, indent=2)

    if use_cot:
        scoring_instruction = (
            f"For each claim, reason step-by-step before scoring:\n"
            f"  OBSERVE: Describe exactly what you see in the relevant region of the render.\n"
            f"  COMPARE: What does this claim require? How does what you see match or differ"
            + (" from the reference?" if has_reference else "?") + "\n"
            f"  SCORE: Give an integer 0-{granularity}.\n"
            f"Be strict: seeing the right color on a smooth surface when the claim requires\n"
            f"visible texture should score 2-4, not 8-10."
        )
    else:
        scoring_instruction = (
            f"Use a {granularity}-point integer score for each claim, where 0 is complete\n"
            f"failure and {granularity} is complete success. Keep evidence compact and visual."
        )

    return f"""{preamble}

Claims to verify:
{claims_json}

{scoring_instruction}

Return only compact JSON with this schema:
{{
  "passed": true,
  "claims": [
    {{"claim": "...", "passed": true, "score": 0, "confidence": 0.0, "evidence": "..."}}
  ],
  "summary": "..."
}}""".strip()


def verify_image_claims(
    *,
    image_path: Path,
    claims: list[str],
    output_path: Path,
    verify_model: str,
    env_file: Path,
    granularity: int = DEFAULT_GRANULARITY,
    n_verifications: int = DEFAULT_N_VERIFICATIONS,
    reference_path: Optional[Path] = None,
    use_cot: bool = False,
    min_score_threshold: float = 0.6,
) -> dict:
    """Score a rendered image against a list of visual claims using a VLM.

    Args:
        image_path: Path to the rendered PNG to evaluate.
        claims: List of claim strings (WHERE + WHAT format).
        output_path: Where to write the JSON result.
        verify_model: Gemini model name.
        env_file: Path to .env with API key.
        granularity: Score scale (default 10).
        n_verifications: Number of independent scoring runs; results are aggregated.
        reference_path: Optional path to the concept reference image. When provided,
            the VLM compares the render against the reference for delta scoring instead
            of scoring the render in isolation.
        use_cot: When True, the VLM is prompted to OBSERVE → COMPARE → SCORE for each
            claim before giving a number. Catches self-contradictions like "I see a smooth
            surface" followed by a high score on a texture claim.
        min_score_threshold: Mean score required to pass (default 0.6; use 0.75 for
            Phase 8 final checks where CoT + reference comparison make scores reliable).
    """
    client = get_genai_client(env_file)
    image = load_image_for_google(image_path)
    reference_image = load_image_for_google(reference_path) if reference_path else None

    prompt = _build_verify_prompt(
        claims,
        granularity,
        use_cot=use_cot,
        has_reference=reference_image is not None,
    )

    runs = []
    for rep in range(n_verifications):
        if reference_image is not None:
            # [A] reference, [B] render — order matches the prompt wording.
            contents = [prompt, reference_image, image]
        else:
            contents = [prompt, image]

        response = client.models.generate_content(
            model=verify_model,
            contents=contents,
        )
        text = "\n".join(part.text for part in response.parts if part.text).strip()
        try:
            result = json.loads(_clean_json_text(text))
        except json.JSONDecodeError:
            result = {"passed": False, "raw_response": text}
        result["rep"] = rep
        runs.append(result)

    aggregate = aggregate_verification_runs(
        runs, granularity=granularity, min_score_threshold=min_score_threshold
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    return aggregate


def final_visual_claim_strings(handoff: dict) -> list[str]:
    """Return strict Phase 8 verifier claims from a handoff manifest.

    The handoff stores localized claims as structured dictionaries. This helper
    is the canonical conversion used by the final render gate so agents do not
    accidentally replace Phase 8 with broad structural checks.
    """
    claims: list[str] = []
    for item in handoff.get("visual_claims", []):
        if isinstance(item, str):
            text = item.strip()
            if text:
                claims.append(text)
            continue
        if not isinstance(item, dict):
            continue
        region = str(item.get("region", "")).strip()
        claim = str(item.get("claim", "")).strip()
        indicator = str(item.get("visual_indicator", "")).strip()
        if not claim:
            continue
        if region and indicator:
            claims.append(f"{region}: {claim}. Look for: {indicator}")
        elif region:
            claims.append(f"{region}: {claim}")
        elif indicator:
            claims.append(f"{claim}. Look for: {indicator}")
        else:
            claims.append(claim)
    return claims


def verify_final_handoff_render(
    *,
    handoff_path: Path,
    render_path: Path,
    output_path: Path | None = None,
    verify_model: str = "gemini-2.5-flash",
    env_file: Path = Path(".env"),
    min_score_threshold: float = 0.75,
    verify_fn=verify_image_claims,
) -> dict:
    """Run the mandatory Phase 8 visual gate for a Blender handoff render.

    This is intentionally stricter than the SigLIP2 structural pre-filter. A
    broad similarity score cannot verify subject-specific claims such as "tree
    foliage is not a blob" or "water has actual mirrored pavilion shapes."
    """
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    claims = final_visual_claim_strings(handoff)
    if not claims:
        raise ValueError(f"{handoff_path} has no visual_claims to verify")

    if output_path is None:
        output_path = handoff_path.parent / "08_visual_verification.json"

    reference_path = None
    raw_reference = handoff.get("reference_image")
    if raw_reference:
        candidate = Path(raw_reference)
        if not candidate.is_absolute():
            candidate = handoff_path.parent / candidate
        if candidate.exists():
            reference_path = candidate
    if reference_path is None:
        candidate = handoff_path.parent / "01_initial_reference.png"
        if candidate.exists():
            reference_path = candidate

    return verify_fn(
        image_path=render_path,
        claims=claims,
        output_path=output_path,
        verify_model=verify_model,
        env_file=env_file,
        reference_path=reference_path,
        use_cot=True,
        min_score_threshold=min_score_threshold,
    )


def query_feature_gaps(
    *,
    render_path: Path,
    reference_path: Path,
    subject: str,
    verify_model: str,
    env_file: Path,
    max_gaps: int = 5,
) -> list[str]:
    """Ask the VLM what features visible in the reference are missing or degraded in the render.

    Returns a list of up to max_gaps specific gap descriptions. Each item is a
    concrete string suitable for appending to vlm_criteria on the next retry, e.g.:
      "outer surface shows pebbled/bumpy skin texture — currently appears smooth"
      "open cockpit cavity with seats visible from above — currently a closed solid"

    These adaptive claims focus retry compute on the actual failure modes for this
    specific generation, making each retry smarter than the last.
    """
    client = get_genai_client(env_file)
    reference_image = load_image_for_google(reference_path)
    render_image = load_image_for_google(render_path)

    prompt = (
        f"You are evaluating a Blender 3D model of: {subject}\n\n"
        f"Image [A] is the concept reference. Image [B] is the current render.\n\n"
        f"List the {max_gaps} most important features that are clearly visible in the "
        f"reference [A] but are absent, wrong, degraded, or insufficiently detailed in "
        f"the render [B].\n\n"
        f"For each gap, be specific:\n"
        f"  - What feature is missing or wrong (e.g. 'pebbled skin texture', 'open cockpit interior')\n"
        f"  - Where it should appear (region of the render)\n"
        f"  - What is there instead (e.g. 'smooth surface', 'closed solid')\n\n"
        f"Return only a JSON array of strings, each a self-contained claim suitable for "
        f"a verification rubric. Example:\n"
        f'["outer shell shows pebbled bumpy texture visible as small irregular raised points — currently smooth", '
        f'"cockpit cavity is open with seats and steering wheel visible — currently a closed solid"]\n\n'
        f"Return only the JSON array, no prose."
    )

    try:
        response = client.models.generate_content(
            model=verify_model,
            contents=[prompt, reference_image, render_image],
        )
        text = "\n".join(part.text for part in response.parts if part.text).strip()
        gaps = json.loads(_clean_json_text(text))
        if isinstance(gaps, list):
            return [str(g) for g in gaps[:max_gaps]]
    except Exception:
        pass
    return []


def aggregate_verification_runs(
    runs: list[dict],
    *,
    granularity: int,
    min_score_threshold: float = 0.6,
) -> dict:
    if not runs:
        return {"passed": False, "runs": [], "mean_score": None}
    scores = []
    failed_claims = []
    for run in runs:
        for claim in run.get("claims", []):
            if not isinstance(claim, dict):
                continue
            raw_score = claim.get("score")
            if raw_score is None:
                raw_score = claim.get("confidence", 0.0) * granularity
            try:
                score = float(raw_score) / granularity
            except (TypeError, ValueError, ZeroDivisionError):
                score = 0.0
            if not claim.get("passed", False):
                score *= 0.5
                failed_claims.append(claim)
            scores.append(score)
    mean_score = sum(scores) / len(scores) if scores else None
    return {
        "passed": bool(
            mean_score is not None
            and mean_score >= min_score_threshold
            and not failed_claims
        ),
        "mean_score": mean_score,
        "min_score_threshold": min_score_threshold,
        "failed_claims": failed_claims,
        "runs": runs,
    }


def verification_score(verification_path: Optional[str]) -> Optional[float]:
    if not verification_path:
        return None
    path = Path(verification_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if isinstance(payload.get("mean_score"), (int, float)):
        return float(payload["mean_score"])
    claims = payload.get("claims")
    if not isinstance(claims, list) or not claims:
        return None
    scores = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        confidence = claim.get("confidence", 0.0)
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            score = 0.0
        if not claim.get("passed", False):
            score *= 0.5
        scores.append(score)
    if not scores:
        return None
    return sum(scores) / len(scores)
