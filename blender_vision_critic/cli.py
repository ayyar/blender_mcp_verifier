"""absl-py command-line interface for the Nano Banana pipeline."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path

from absl import app, flags

from blender_vision_critic.config import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_VERIFY_MODEL,
    FAST_MODEL,
    PipelineConfig,
    RunRequest,
)
from blender_vision_critic.examples import (
    effective_make_output_dir,
    run_make_workflow,
    run_neon_cat_example,
    run_prompt_generation,
)
from blender_vision_critic.gemini_client import load_env_file_if_needed
from blender_vision_critic.gui import run_pipeline_gui
from blender_vision_critic.pipeline import run_wireframe_beam_pipeline
from blender_vision_critic.rich_progress import PipelineProgress
from blender_vision_critic.stages import iter_stages, select_stages

FLAGS = flags.FLAGS

flags.DEFINE_enum(
    "example",
    None,
    ["neon-cat"],
    "Run a built-in smoke test instead of the wireframe pipeline.",
)
flags.DEFINE_string(
    "subject",
    "object",
    'Subject name used in prompts, e.g. "red sports car".',
)
flags.DEFINE_string(
    "output_dir",
    str(DEFAULT_OUTPUT_DIR),
    "Directory for generated prompts and images.",
)
flags.DEFINE_enum(
    "mode",
    "both",
    ["reduce", "build", "both", "segmented"],
    "Generate reduction stages, build-up stages, or both. "
    "'segmented' prepends part-segmentation and joint-reference stages (01s, 02s) "
    "before the standard reduction+build set; costs 2 extra Gemini calls but gives "
    "bpy-ready part names and joint diagrams.",
)
flags.DEFINE_string(
    "model",
    DEFAULT_MODEL,
    f"Gemini image model. Use {FAST_MODEL!r} for cheaper/faster original Nano Banana.",
)
flags.DEFINE_bool(
    "dry_run",
    False,
    "Write only wireframe_plan.json; do not call Gemini.",
)
flags.DEFINE_string(
    "env_file",
    ".env",
    "Fallback .env file to read for GEMINI_API_KEY or GOOGLE_API_KEY.",
)
flags.DEFINE_string(
    "verify_model",
    DEFAULT_VERIFY_MODEL,
    "Gemini model used for image verification in examples.",
)
flags.DEFINE_bool(
    "verify_stages",
    False,
    "Run a verifier pass for each generated stage and aggregate scores.",
)
flags.DEFINE_string(
    "stages",
    None,
    "Comma-separated stage names to run, e.g. 01_silhouette_blocks,04_blueprint_views.",
)
flags.DEFINE_integer(
    "max_stages",
    None,
    "Run only the first N selected stages.",
    lower_bound=1,
)
flags.DEFINE_bool(
    "ui",
    False,
    "Open a small Tkinter GUI for choosing and running stages.",
)
flags.DEFINE_bool(
    "leave_ui_running",
    False,
    "After a CLI run, open/leave the GUI running. Default is false.",
)
flags.DEFINE_integer(
    "criteria_count",
    3,
    "Number of decomposed verifier criteria to use per stage.",
    lower_bound=1,
    upper_bound=5,
)
flags.DEFINE_integer(
    "granularity",
    10,
    "Verifier score granularity per criterion.",
    lower_bound=2,
)
flags.DEFINE_integer(
    "n_verifications",
    1,
    "Repeated verifier samples per stage criterion set.",
    lower_bound=1,
)
flags.DEFINE_string(
    "prompt",
    None,
    "Generate a single image from this text prompt instead of running stage decomposition.",
)
flags.DEFINE_string(
    "output_name",
    "01_generated.png",
    "Output filename for --prompt generation.",
)
flags.DEFINE_string(
    "verify_claims",
    None,
    "Semicolon-separated image claims to verify after --prompt generation.",
)
flags.DEFINE_string(
    "make",
    None,
    'Opinionated one-command workflow for a subject, e.g. --make="green neon cat".',
)
flags.DEFINE_bool(
    "blender_handoff",
    True,
    "Write a Blender MCP handoff manifest for --make runs.",
)


def request_from_flags(argv: list[str]) -> RunRequest:
    image = Path(argv[1]).expanduser() if len(argv) > 1 else None
    config = PipelineConfig(
        subject=FLAGS.subject,
        output_dir=Path(FLAGS.output_dir).expanduser(),
        mode=FLAGS.mode,
        model=FLAGS.model,
        dry_run=FLAGS.dry_run,
        env_file=Path(FLAGS.env_file).expanduser(),
        verify_model=FLAGS.verify_model,
        verify_stages=FLAGS.verify_stages,
        stages=FLAGS.stages,
        max_stages=FLAGS.max_stages,
        criteria_count=FLAGS.criteria_count,
        granularity=FLAGS.granularity,
        n_verifications=FLAGS.n_verifications,
        prompt=FLAGS.prompt,
        output_name=FLAGS.output_name,
        verify_claims=FLAGS.verify_claims,
        make=FLAGS.make,
        blender_handoff=FLAGS.blender_handoff,
    )
    return RunRequest(
        image=image,
        example=FLAGS.example,
        ui=FLAGS.ui,
        leave_ui_running=FLAGS.leave_ui_running,
        pipeline=config,
    )


def run(request: RunRequest) -> None:
    if request.ui:
        run_pipeline_gui(request)
        return

    if request.example == "neon-cat":
        run_neon_cat_example(request.pipeline)
        if request.leave_ui_running:
            run_pipeline_gui(request)
        return

    if request.pipeline.make:
        config = request.pipeline
        # --make only runs generate_reference + generate_plan, not the wireframe stages.
        # Show the two pipeline steps; Blender build phases are appended after.
        prog = PipelineProgress(f'make "{config.make}"', granularity=config.granularity)
        prog.reset(["generate_reference", "generate_plan"])
        log_fn, cb = prog.as_callbacks()
        try:
            run_make_workflow(config, log=log_fn, progress_callback=cb)
            handoff_path = effective_make_output_dir(config) / "03_blender_handoff.json"
            if handoff_path.exists():
                handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
                prog.append_blender_steps(handoff.get("recommended_blender_mcp_steps", []))
        finally:
            if hasattr(prog, "stop"):
                prog.stop()
        if request.leave_ui_running:
            run_pipeline_gui(request)
        return

    if request.pipeline.prompt:
        run_prompt_generation(request.pipeline)
        if request.leave_ui_running:
            run_pipeline_gui(request)
        return

    if request.image is None:
        raise SystemExit(
            "Provide an image path, use --make, use --prompt, or use --example=neon-cat."
        )

    image_path = request.image.expanduser().resolve()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is not None and not mime_type.startswith("image/"):
        raise SystemExit(f"Input does not look like an image: {image_path}")

    load_env_file_if_needed(request.pipeline.env_file)
    config = request.pipeline
    all_stages = select_stages(
        list(iter_stages(config.subject, config.mode)),
        stage_names=config.stages,
        max_stages=config.max_stages,
    )
    prog = PipelineProgress(config.subject, granularity=config.granularity)
    prog.reset([s.name for s in all_stages])
    log_fn, cb = prog.as_callbacks()
    try:
        manifest = run_wireframe_beam_pipeline(config, image_path, log=log_fn, progress_callback=cb)
    finally:
        if hasattr(prog, "stop"):
            prog.stop()
    print(json.dumps(manifest, indent=2))
    if request.leave_ui_running:
        run_pipeline_gui(request)


def main(argv: list[str]) -> None:
    if len(argv) > 2:
        raise app.UsageError("Expected at most one positional image path.")
    run(request_from_flags(argv))


def entrypoint() -> None:
    app.run(main)


if __name__ == "__main__":
    entrypoint()
