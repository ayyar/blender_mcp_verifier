"""Small end-to-end smoke examples for the Nano Banana API boundary."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Callable, Optional

from blender_vision_critic import blender_plan as bp
from blender_vision_critic.gemini_client import (
    call_gemini_image_edit_with_client,
    call_gemini_text_to_image,
)
from blender_vision_critic.verifier import verify_image_claims


def default_make_prompt(subject: str) -> str:
    return (
        f"Create a clean square concept image of {subject}. The subject should be "
        "the obvious main focus, visually clear, suitable as a reference for a "
        "simplified Blender scene, on a plain dark background. No text."
    )


def default_make_claims(subject: str) -> list[str]:
    return [
        f"The image clearly depicts {subject}.",
        "The subject is the main focus of the image.",
        "The image has no visible text.",
    ]


def effective_make_output_dir(args) -> Path:
    from blender_vision_critic.config import DEFAULT_OUTPUT_DIR
    if args.output_dir != DEFAULT_OUTPUT_DIR:
        return args.output_dir
    slug = re.sub(r"[^a-z0-9]+", "_", args.make.strip().lower()).strip("_")
    return Path(f"{slug}_outputs")


def _write_handoff(
    plan: "bp.BlenderPlan",
    image_path: Path,
    handoff_path: Path,
    manifest: dict,
) -> None:
    payload = plan.to_dict()
    payload["reference_image"] = str(image_path)
    # backward-compat key used by the CLI progress tree
    payload["recommended_blender_mcp_steps"] = plan.mcp_step_labels()
    handoff_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    manifest["blender_handoff_path"] = str(handoff_path)


def run_make_workflow(
    args,
    log: Callable[[str], None] = print,
    progress_callback: Optional[Callable] = None,
) -> None:
    def _notify(name: str, status: str, result=None) -> None:
        if progress_callback is not None:
            progress_callback(name, status, result)

    subject = args.make.strip()
    if not subject:
        raise SystemExit("--make must not be empty.")

    output_dir = effective_make_output_dir(args)
    if not args.dry_run and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "01_initial_reference.png"
    manifest_path = output_dir / "make_manifest.json"
    verification_path = output_dir / "02_initial_reference_verification.json"
    blender_handoff_path = output_dir / "03_blender_handoff.json"
    prompt = default_make_prompt(subject)
    claims = default_make_claims(subject)

    manifest = {
        "pipeline": "NanoBananaMakeWorkflow",
        "subject": subject,
        "prompt": prompt,
        "model": args.model,
        "image_path": str(image_path),
        "verification_path": None,
        "blender_handoff_path": None,
        "dry_run": args.dry_run,
        "next_steps": [
            "Use the reference images (initial + silhouette + blueprint) as visual guidance.",
            "Use Blender MCP to build a primitive block-out.",
            "Verify Blender scene data before using full screenshot/VLM checks.",
        ],
    }

    if args.dry_run:
        _notify("generate_reference", "planned", None)
        _notify("generate_silhouettes", "planned", None)
        _notify("generate_plan", "planned", None)
        if args.blender_handoff:
            plan = bp.fallback_plan(subject)
            _write_handoff(plan, image_path, blender_handoff_path, manifest)
        manifest["status"] = "planned"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        log(json.dumps(manifest, indent=2))
        return

    _notify("generate_reference", "running", None)
    log(f"Generating {image_path} with {args.model}...")
    call_gemini_text_to_image(
        prompt=prompt,
        output_path=image_path,
        model=args.model,
        env_file=args.env_file,
    )
    _notify("generate_reference", "ok", None)

    # Run silhouette block-out and multi-view blueprint stages so the plan
    # generator sees actual shape references, not just the subject string.
    reference_images: list[Path] = []
    _notify("generate_silhouettes", "running", None)
    try:
        from blender_vision_critic.stages.reduction import reduction_stages
        from blender_vision_critic.pipeline import MapStageDoFn, Pipeline
        from blender_vision_critic.config import PipelineConfig
        _red = reduction_stages(subject)
        _ref_stages = [_red[0], _red[3]]  # 01_silhouette_blocks, 04_blueprint_views
        _cfg = PipelineConfig(
            subject=subject,
            output_dir=output_dir,
            model=args.model,
            env_file=args.env_file,
        )
        _pl = Pipeline("MakeReferenceStages", log=log)
        _res = _pl.create("ReferenceStages", _ref_stages).apply(
            "MapStageDoFn",
            MapStageDoFn(_cfg, image_path, log=log, progress_callback=progress_callback),
        )
        reference_images = [image_path] + [
            Path(r.image_path) for r in _res.elements
            if r.status == "ok" and r.image_path
        ]
        manifest["reference_image_paths"] = [str(p) for p in reference_images]
        _notify("generate_silhouettes", "ok", None)
    except Exception as _exc:
        log(f"Warning: silhouette stage failed ({_exc}); continuing with text-only plan")
        _notify("generate_silhouettes", "error", None)

    if args.verify_claims is not None:
        claims = [claim.strip() for claim in args.verify_claims.split(";") if claim.strip()]
    if getattr(args, "verify_stages", False) and claims:
        log(f"Verifying {image_path.name} with {args.verify_model}...")
        verify_image_claims(
            image_path=image_path,
            claims=claims,
            output_path=verification_path,
            verify_model=args.verify_model,
            env_file=args.env_file,
            granularity=args.granularity,
            n_verifications=args.n_verifications,
        )
        manifest["verification_path"] = str(verification_path)

    if args.blender_handoff:
        _notify("generate_plan", "running", None)
        log(f"Generating Blender build plan for '{subject}' with {args.verify_model}...")
        plan = bp.generate_plan(
            subject=subject,
            env_file=args.env_file,
            text_model=args.verify_model,
            reference_images=reference_images,
        )
        _write_handoff(plan, image_path, blender_handoff_path, manifest)
        _notify("generate_plan", "ok", None)

    manifest["status"] = "ok"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(json.dumps(manifest, indent=2))


def run_prompt_generation(args) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / args.output_name
    manifest_path = output_dir / "prompt_generation_manifest.json"

    prompt = args.prompt.strip()
    if not prompt:
        raise SystemExit("--prompt must not be empty.")

    print(f"Generating {output_path} with {args.model}...")
    call_gemini_text_to_image(
        prompt=prompt,
        output_path=output_path,
        model=args.model,
        env_file=args.env_file,
    )

    manifest = {
        "pipeline": "NanoBananaPromptGeneration",
        "prompt": prompt,
        "model": args.model,
        "image_path": str(output_path),
        "verification_path": None,
    }

    if args.verify_claims:
        claims = [claim.strip() for claim in args.verify_claims.split(";") if claim.strip()]
        verification_path = output_dir / "02_prompt_verification.json"
        print(f"Verifying {output_path.name} with {args.verify_model}...")
        verify_image_claims(
            image_path=output_path,
            claims=claims,
            output_path=verification_path,
            verify_model=args.verify_model,
            env_file=args.env_file,
            granularity=args.granularity,
            n_verifications=args.n_verifications,
        )
        manifest["verification_path"] = str(verification_path)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def run_neon_cat_example(args) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    first = output_dir / "01_pink_neon_cat.png"
    second = output_dir / "02_pink_neon_cat_holding_red_ball.png"
    verification = output_dir / "03_verification.json"

    prompt_1 = (
        "Create a clean square image of a cute pink neon cat. The cat should be "
        "the obvious main subject, glowing with bright pink neon edges, on a "
        "dark simple background. No text."
    )
    prompt_2 = (
        "Edit this image so the same pink neon cat is clearly holding a bright "
        "red ball with its front paws. Preserve the cat's pink neon style and "
        "dark simple background. No text."
    )
    claims = [
        "The image contains a cat.",
        "The cat is pink or has clear pink neon styling.",
        "The cat is holding a red ball.",
    ]

    print(f"Generating {first} with {args.model}...")
    call_gemini_text_to_image(
        prompt=prompt_1,
        output_path=first,
        model=args.model,
        env_file=args.env_file,
    )
    print(f"Editing {first.name} into {second.name} with {args.model}...")
    call_gemini_image_edit_with_client(
        image_path=first,
        prompt=prompt_2,
        output_path=second,
        model=args.model,
        env_file=args.env_file,
    )
    print(f"Verifying {second.name} with {args.verify_model}...")
    result = verify_image_claims(
        image_path=second,
        claims=claims,
        output_path=verification,
        verify_model=args.verify_model,
        env_file=args.env_file,
        granularity=args.granularity,
        n_verifications=args.n_verifications,
    )
    print(json.dumps(result, indent=2))
