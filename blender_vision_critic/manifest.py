"""Manifest and prompt-plan writing helpers."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from blender_vision_critic.models import Stage, StageResult
from blender_vision_critic.verifier import verification_score


def write_prompt_plan(stages: list[Stage], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "wireframe_plan.json"
    payload = {"stages": [asdict(stage) for stage in stages]}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def build_manifest(config, results: list[StageResult]) -> dict:
    ok_count = sum(1 for result in results if result.status == "ok")
    planned_count = sum(1 for result in results if result.status == "planned")
    error_count = sum(1 for result in results if result.status == "error")
    scores = [
        score
        for score in (verification_score(result.verification_path) for result in results)
        if score is not None
    ]
    return {
        "pipeline": "NanoBananaWireframePipeline",
        "beam_like_shape": [
            "CreateStages",
            "MapStageDoFn",
            "ReduceManifestDoFn",
        ],
        "subject": config.subject,
        "mode": config.mode,
        "model": config.model,
        "verify_model": config.verify_model,
        "stage_count": len(results),
        "ok_count": ok_count,
        "planned_count": planned_count,
        "error_count": error_count,
        "mean_verification_score": sum(scores) / len(scores) if scores else None,
        "results": [asdict(result) for result in results],
    }


def write_manifest(config, results: list[StageResult]) -> tuple[dict, Path]:
    manifest = build_manifest(config, results)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output_dir / "pipeline_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest, manifest_path
