"""Beam-like local pipeline for staged Nano Banana reference generation."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from blender_vision_critic import gemini_client
from blender_vision_critic.config import PipelineConfig
from blender_vision_critic.manifest import write_manifest, write_prompt_plan
from blender_vision_critic.models import Stage, StageResult
from blender_vision_critic.stages import iter_stages, select_stages
from blender_vision_critic.verifier import stage_claims, verify_image_claims


class PCollection:
    """Tiny local stand-in for Beam's PCollection naming and data flow."""

    def __init__(self, name: str, elements: list):
        self.name = name
        self.elements = elements

    def apply(self, label: str, transform: "PTransform") -> "PCollection":
        return transform.expand(label, self)


class PTransform:
    def expand(self, label: str, pcoll: PCollection) -> PCollection:
        raise NotImplementedError


class Pipeline:
    def __init__(self, name: str, log: Callable[[str], None] = print):
        self.name = name
        self.log = log

    def create(self, label: str, elements: list) -> PCollection:
        self.log(f"[Create:{label}] {len(elements)} element(s)")
        return PCollection(label, elements)


class MapStageDoFn(PTransform):
    """Beam-like map transform: one Stage in, one StageResult out."""

    def __init__(
        self,
        config: PipelineConfig,
        image_path: Optional[Path],
        log: Callable[[str], None],
    ):
        self.config = config
        self.image_path = image_path
        self.log = log

    def expand(self, label: str, pcoll: PCollection) -> PCollection:
        results = []
        for stage in pcoll.elements:
            results.append(self.process(stage))
        return PCollection(label, results)

    def process(self, stage: Stage) -> StageResult:
        output_path = self.config.output_dir / f"{stage.name}.png"
        notes_path = output_path.with_suffix(".txt")
        verification_path = self.config.output_dir / f"{stage.name}.verification.json"
        try:
            if self.config.dry_run:
                return StageResult(
                    name=stage.name,
                    prompt=stage.prompt,
                    image_path=None,
                    notes_path=None,
                    verification_path=None,
                    status="planned",
                )
            if self.image_path is None:
                raise RuntimeError("MapStageDoFn requires an input image path.")
            self.log(f"[MapStageDoFn] {stage.name} -> {output_path}")
            gemini_client.call_gemini_image_edit_with_client(
                image_path=self.image_path,
                prompt=stage.prompt,
                output_path=output_path,
                model=self.config.model,
                env_file=self.config.env_file,
            )
            wrote_verification = None
            if self.config.verify_stages:
                self.log(f"[MapStageDoFn] verify {stage.name} -> {verification_path}")
                verify_image_claims(
                    image_path=output_path,
                    claims=stage_claims(
                        stage,
                        self.config.subject,
                        criteria_count=self.config.criteria_count,
                    ),
                    output_path=verification_path,
                    verify_model=self.config.verify_model,
                    env_file=self.config.env_file,
                    granularity=self.config.granularity,
                    n_verifications=self.config.n_verifications,
                )
                wrote_verification = str(verification_path)
            return StageResult(
                name=stage.name,
                prompt=stage.prompt,
                image_path=str(output_path),
                notes_path=str(notes_path) if notes_path.exists() else None,
                verification_path=wrote_verification,
                status="ok",
            )
        except Exception as exc:
            return StageResult(
                name=stage.name,
                prompt=stage.prompt,
                image_path=str(output_path) if output_path.exists() else None,
                notes_path=str(notes_path) if notes_path.exists() else None,
                verification_path=(
                    str(verification_path) if verification_path.exists() else None
                ),
                status="error",
                error=str(exc),
            )


class ReduceManifestDoFn(PTransform):
    """Beam-like reduce transform: all StageResult records into one manifest."""

    def __init__(self, config: PipelineConfig, log: Callable[[str], None]):
        self.config = config
        self.log = log

    def expand(self, label: str, pcoll: PCollection) -> PCollection:
        manifest, manifest_path = write_manifest(self.config, pcoll.elements)
        self.log(f"[ReduceManifestDoFn] wrote {manifest_path}")
        return PCollection(label, [manifest])


def run_wireframe_beam_pipeline(
    config: PipelineConfig,
    image_path: Path,
    log: Callable[[str], None] = print,
) -> dict:
    all_stages = list(iter_stages(config.subject, config.mode))
    stages = select_stages(
        all_stages,
        stage_names=config.stages,
        max_stages=config.max_stages,
    )
    plan_path = write_prompt_plan(stages, config.output_dir)
    log(f"Wrote prompt plan: {plan_path}")
    pipeline = Pipeline("NanoBananaWireframePipeline", log=log)
    mapped = (
        pipeline.create("CreateStages", stages)
        .apply("MapStageDoFn", MapStageDoFn(config, image_path, log=log))
    )
    reduced = mapped.apply("ReduceManifestDoFn", ReduceManifestDoFn(config, log=log))
    return reduced.elements[0]
