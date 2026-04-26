"""LLM-as-a-Verifier inspired stage-image verification helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from blender_vision_critic.gemini_client import get_genai_client, load_image_for_google
from blender_vision_critic.models import Stage


DEFAULT_GRANULARITY = 10
DEFAULT_N_VERIFICATIONS = 1


def stage_claims(stage: Stage, subject: str, criteria_count: int = 3) -> list[str]:
    criteria = [
        f"The image is a useful modeling reference for a {subject}.",
        "The image follows the requested stage style or abstraction level.",
        "The image preserves the main subject silhouette and proportions.",
        "The image keeps geometry visually separable for Blender construction.",
        "The image avoids distracting text, background clutter, and invented subjects.",
    ]
    return criteria[:criteria_count]


def _clean_json_text(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    return text


def verify_image_claims(
    *,
    image_path: Path,
    claims: list[str],
    output_path: Path,
    verify_model: str,
    env_file: Path,
    granularity: int = DEFAULT_GRANULARITY,
    n_verifications: int = DEFAULT_N_VERIFICATIONS,
) -> dict:
    client = get_genai_client(env_file)
    image = load_image_for_google(image_path)
    runs = []
    for rep in range(n_verifications):
        prompt = f"""
Verify the image against these decomposed claims:
{json.dumps(claims, indent=2)}

Use a {granularity}-point integer score for each claim, where 0 is complete
failure and {granularity} is complete success. Keep evidence compact and visual.

Return only compact JSON with this schema:
{{
  "passed": true,
  "claims": [
    {{"claim": "...", "passed": true, "score": 0, "confidence": 0.0, "evidence": "..."}}
  ],
  "summary": "..."
}}
""".strip()
        response = client.models.generate_content(
            model=verify_model,
            contents=[prompt, image],
        )
        text = "\n".join(part.text for part in response.parts if part.text).strip()
        try:
            result = json.loads(_clean_json_text(text))
        except json.JSONDecodeError:
            result = {"passed": False, "raw_response": text}
        result["rep"] = rep
        runs.append(result)

    aggregate = aggregate_verification_runs(runs, granularity=granularity)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    return aggregate


def aggregate_verification_runs(runs: list[dict], *, granularity: int) -> dict:
    if not runs:
        return {"passed": False, "runs": [], "mean_score": None}
    scores = []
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
            scores.append(score)
    mean_score = sum(scores) / len(scores) if scores else None
    return {
        "passed": bool(mean_score is not None and mean_score >= 0.6),
        "mean_score": mean_score,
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
