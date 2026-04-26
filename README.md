# Blender Vision Critic

This repo is an early prototype for efficient verifier and reference-generation tools for Blender agents.

The core idea is to avoid sending every Blender screenshot to a large VLM. Blender already has stronger ground-truth signals: scene graphs, transforms, mesh data, material graphs, render passes, object masks, depth, normals, and camera projections. A good critic should use those first, then escalate to local CV or VLM calls only when needed.

## Quickstart

There is one thing to remember.

In Codex, say:

```text
$blender-vision-critic make a green neon cat
```

That is the product experience. One sentence. The skill handles the rest:

1. Generate an initial Nano Banana reference.
2. Write a manifest of what happened.
3. Create a Blender MCP handoff.
4. Build or update the Blender scene.
5. Inspect, render, verify, and report the artifacts.

For a dry run that does not call Gemini:

```text
$blender-vision-critic plan making a green neon cat without API calls
```

At the command line, the same idea is:

```bash
python3 scripts/nano_banana_wireframe_pipeline.py \
  --make "green neon cat"
```

Dry run:

```bash
python3 scripts/nano_banana_wireframe_pipeline.py \
  --make "green neon cat" \
  --dry_run
```

The default output folder is:

```text
output/
  01_initial_reference.png
  02_initial_reference_verification.json
  03_blender_handoff.json
  make_manifest.json
```

## Contents

- `prompt.txt`: original design prompt.
- `solution.md`: architecture notes for Blender-grounded verification.
- `blender_vision_critic/`: Gemini/Nano Banana helper package for staged low-poly reference generation, optional stage verification, a Beam-like map/reduce runner, and a small GUI.
- `scripts/nano_banana_wireframe_pipeline.py`: thin wrapper for installed/package-aware environments.

## Setup

Use Python 3.9+.

For dry runs, only `absl-py` is required:

```bash
python3 -m blender_vision_critic.cli --help
```

The package also exposes a `nano-banana-wireframe` console script after installation.

For Gemini/Nano Banana API calls:

```bash
python3 -m pip install google-genai pillow
```

Set an API key in the environment:

```bash
export GEMINI_API_KEY="..."
```

Or put it in `.env`:

```bash
GEMINI_API_KEY=...
```

The script reads `.env` only if `GEMINI_API_KEY` or `GOOGLE_API_KEY` is not already set.

## Nano Banana Pipeline

The script turns a reference image into staged modeling references:

- silhouette/block-out sheet
- extreme low-poly wireframe
- medium low-poly wireframe
- multi-view blueprint
- primitive build-up pass
- bevel/cut build-up pass
- final low-poly target

For the one-command path, use `--make`:

```bash
python3 scripts/nano_banana_wireframe_pipeline.py \
  --make "green neon cat"
```

This writes the default output directory:

```text
output/
  01_initial_reference.png
  02_initial_reference_verification.json
  03_blender_handoff.json
  make_manifest.json
```

Use `--dry_run` to inspect the planned prompt and handoff without calling Gemini:

```bash
python3 scripts/nano_banana_wireframe_pipeline.py \
  --make "green neon cat" \
  --dry_run
```

Generate one image directly from text:

```bash
python3 scripts/nano_banana_wireframe_pipeline.py \
  --prompt "Create a clean square image of a cute red non-cat creature. It should be clearly not a cat." \
  --output_dir red_non_cat_outputs \
  --output_name 01_red_non_cat.png
```

Generate and verify semicolon-separated claims:

```bash
python3 scripts/nano_banana_wireframe_pipeline.py \
  --prompt "Create a clean square image of a cute red non-cat creature. It should be clearly not a cat." \
  --output_dir red_non_cat_outputs \
  --output_name 01_red_non_cat.png \
  --verify_claims "The image is mostly red;The subject is not a cat;The image has no text"
```

Run a prompt-only dry run:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car" \
  --dry_run
```

Run the image-generation pipeline:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car"
```

Run only reduction stages:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car" \
  --mode reduce
```

Run only the first two selected stages:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car" \
  --max_stages 2
```

Run exact stages:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car" \
  --stages 01_silhouette_blocks,04_blueprint_views
```

Use the faster original Nano Banana model:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car" \
  --model gemini-2.5-flash-image
```

## Beam-Like Map/Reduce Shape

The script is intentionally named like a tiny local Apache Beam-style pipeline:

```text
Pipeline("NanoBananaWireframePipeline")
  -> CreateStages
  -> MapStageDoFn
  -> ReduceManifestDoFn
```

The map phase runs each selected stage and writes one image per stage. The reduce phase writes:

```text
output/pipeline_manifest.json
```

The manifest records:

- pipeline name
- selected stages
- model names
- per-stage image paths
- per-stage verification paths when enabled
- aggregate success/error counts
- mean verification score when verifier outputs are available

## Stage Verification

Add `--verify_stages` to run a Gemini vision verifier after each generated stage:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car" \
  --verify_stages
```

The current verifier is lightweight but exposes LLM-as-a-Verifier-style controls: `--criteria_count`, `--n_verifications`, and `--granularity`. It checks decomposed criteria such as modeling usefulness, requested stage abstraction, silhouette/proportions, geometry separability, and visual artifacts. Future Blender-native verification should use actual scene data, depth, normals, object masks, material values, and render passes.

## GUI

Open the Tkinter GUI:

```bash
python3 -m blender_vision_critic.cli --ui
```

The GUI exposes the same pipeline controls:

- input image
- subject
- output directory
- mode
- image model
- verifier model
- `.env` path
- exact stage names
- max stages
- dry run
- per-stage verification

By default, command-line runs exit when complete. To open or leave the GUI running after a command-line run:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car" \
  --leave_ui_running
```

## Hello World Example

Run the built-in image/edit/verify smoke test:

```bash
python3 -m blender_vision_critic.cli \
  --example neon-cat \
  --output_dir neon_cat_outputs
```

It performs:

1. Generate a pink neon cat.
2. Edit it so the cat holds a red ball.
3. Verify the final image against explicit claims.

Outputs:

```text
neon_cat_outputs/01_pink_neon_cat.png
neon_cat_outputs/02_pink_neon_cat_holding_red_ball.png
neon_cat_outputs/03_verification.json
```

## Verification Direction

The intended Blender critic should become a cascade:

```text
claim/spec
  -> Blender structured scene query
  -> geometry/math checks
  -> depth/normal/object-mask/PBR evidence
  -> deterministic CV metrics
  -> local specialist model if needed
  -> remote VLM only for unresolved semantic/style checks
```

For LLM-as-a-Verifier-style scoring, map the knobs as:

- `criteria`: decomposed visual/geometry/material checks
- `n_verifications`: repeated verifier samples for ambiguous criteria
- `granularity`: score resolution per criterion
- `evidence`: RGB, depth, normals, masks, PBR debug maps, and scene JSON

## Notes

- Do not commit API keys.
- Generated images may include SynthID watermarking because they come from Gemini image models.
- The Nano Banana script creates reference images. It does not create Blender mesh geometry yet.
