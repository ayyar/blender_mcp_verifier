# Blender Vision Critic

Build-and-verify tooling for Blender agents.

The repo generates visual references and a Blender handoff manifest. An agent
then builds the scene in Blender, checkpoints progress, and verifies the result
with subject-specific evidence: multi-view silhouettes, part continuity,
texture/material checks, and localized visual claims.

## Quickstart

```bash
cd /home/ayyar/src/blender_vision_critic
python3 -m pip install -e ".[api,ui]"
```

Set one API key:

```bash
export GEMINI_API_KEY="..."
# or put GEMINI_API_KEY=... in .env
```

Start Blender with the MCP add-on connected.

## Use

### Claude Code

```
/make_blender an avocado chair
```

That's it. The slash command handles the full workflow: reference image → build plan → Blender build → verify → report.

### Codex

```
$blender-vision-critic make an avocado chair
```

Dry run (no API calls):

```
$blender-vision-critic plan making an avocado chair without API calls
```

### Command line

```bash
python3 -m blender_vision_critic.cli --make "an avocado chair"
```

Dry run:

```bash
python3 -m blender_vision_critic.cli --make "an avocado chair" --dry_run
```

## Prerequisites

- Python 3.9+
- Blender running with the MCP add-on enabled and connected
- `GEMINI_API_KEY` or `GOOGLE_API_KEY` in the environment or `.env`

## What Happens

1. Generate references:
   - `01_initial_reference.png`
   - `01_silhouette_blocks.png`
   - `04_blueprint_views.png`

2. Write `03_blender_handoff.json`.

   Important fields:
   - `parts`: exact bpy object names, adjacency, color hints, texture hints
   - `phases`: fixed build scaffold
   - `verification_steps`: dynamic subject-specific verification graph
   - `visual_claims`: final localized VLM claims

3. Build in Blender from the handoff.

4. Verify with layered evidence:
   - multi-view SigLIP2 similarity for front/side/rear/3/4 silhouette checks
   - VLM checks for localized visual claims
   - Blender scene data for object presence, transforms, materials, and contacts

The fixed `phases` list gives the broad order. The dynamic
`verification_steps` graph is the real acceptance contract for the subject.

A single beauty render is not enough. If the blueprint has multiple views, the
agent verifies multiple views. If the reference is furry, plush, pebbled, or
wooden, the material must show that texture. If parts touch in the reference,
the model must not leave visible gaps or floating supports.

## Output files

```
<subject>_outputs/
  01_initial_reference.png       reference image
  01_silhouette_blocks.png       primitive mass reference
  04_blueprint_views.png         front/side/rear/3/4 blueprint
  03_blender_handoff.json        parts + phases + verification_steps + visual_claims
  make_manifest.json             pipeline summary
  08_visual_verification.json    final VLM scores (after build)

/tmp/blender_ckpts/
  phase_01.blend                 checkpoint after each phase passes
  phase_02.blend
  ...
```

## Development

```bash
# Compile check
python3 -m compileall blender_vision_critic tests

# Unit tests — never call Gemini or Blender
python3 -m unittest discover -s tests -v

# CLI help
python3 -m blender_vision_critic.cli --help
```

## Architecture

```
blender_vision_critic/
  blender_plan.py     BlenderPlan, BuildPhase, VerificationStep, VisualClaim, PartSpec
                      generate_plan() → Gemini text → subject-specific JSON plan
                      fallback_plan() → offline plan for dry runs
  examples.py         run_make_workflow: reference image + plan generation
  pipeline.py         Beam-like MapStageDoFn / ReduceManifestDoFn for wireframe stages
  stages/             Image-generation stage prompts
    reduction.py      reduction_stages (silhouette + blueprint references)
    build_up.py       build_up_stages (05-07)
    selection.py      iter_stages — modes: reduce / build / both / segmented
  verifier.py         verify_image_claims + multi-view SigLIP helpers
  gemini_client.py    call_gemini_text_to_image, call_gemini_image_edit, call_gemini_text
  rich_progress.py    live Rich terminal progress tree

.claude/commands/make_blender.md   /make_blender slash command definition
```

## Notes

- Do not commit API keys. Use `.env` in repo root.
- Generated images may include SynthID watermarking (Gemini image models).
- Blender scene edits run through MCP — Blender must be open with the MCP add-on connected.
