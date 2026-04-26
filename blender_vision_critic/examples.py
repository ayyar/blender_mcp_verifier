"""Small end-to-end smoke examples for the Nano Banana API boundary."""

from __future__ import annotations

import json
from pathlib import Path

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
    return args.output_dir


def run_make_workflow(args) -> None:
    subject = args.make.strip()
    if not subject:
        raise SystemExit("--make must not be empty.")

    output_dir = effective_make_output_dir(args)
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
            "Use the generated reference image as visual guidance.",
            "Use Blender MCP to build a primitive block-out.",
            "Verify Blender scene data before using full screenshot/VLM checks.",
        ],
    }

    if args.dry_run:
        manifest["status"] = "planned"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        return

    print(f"Generating {image_path} with {args.model}...")
    call_gemini_text_to_image(
        prompt=prompt,
        output_path=image_path,
        model=args.model,
        env_file=args.env_file,
    )

    if args.verify_claims is not None:
        claims = [claim.strip() for claim in args.verify_claims.split(";") if claim.strip()]
    if claims:
        print(f"Verifying {image_path.name} with {args.verify_model}...")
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
        blender_handoff = {
            "subject": subject,
            "reference_image": str(image_path),
            "recommended_blender_mcp_steps": [
                "Inspect current scene with get_objects_summary and get_blendfile_summary_datablocks.",
                "Clear or archive existing scene objects if the user asked for a fresh scene.",
                "Build simple primitive masses matching the subject.",
                "Add neon/emissive materials if the subject calls for them.",
                "Set camera and lights, render a thumbnail, then verify scene summary and visual output.",
            ],
            "verification_claims": claims,
        }
        blender_handoff_path.write_text(
            json.dumps(blender_handoff, indent=2) + "\n", encoding="utf-8"
        )
        manifest["blender_handoff_path"] = str(blender_handoff_path)

    manifest["status"] = "ok"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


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
