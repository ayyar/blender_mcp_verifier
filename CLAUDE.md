# Blender Vision Critic

## How to run (Claude Code)

```
/make_blender an avocado chair
```

That's the entry point. Type it in any Claude Code session from this repo. Claude generates a reference image, writes a subject-specific 8-phase build plan, builds the scene in Blender part-by-part, verifies each phase, and reports results.

For complex multi-part subjects (cars, characters) where part labeling matters:

```
/make_blender a red sports car --mode segmented
```

This prepends two extra image-generation stages that produce a flat-color part-segmentation diagram (each color region = one bpy mesh object with a labeled name) and a joint-reference diagram showing where parts connect and which way the normals face.

## Prerequisites

- Blender running with the MCP add-on enabled and connected
- `GEMINI_API_KEY` or `GOOGLE_API_KEY` in `.env` in this directory
- Python deps: `pip install google-genai pillow rich absl-py`

## What `/make_blender` does

1. **Reference image** — calls Gemini image model to generate a concept reference in `<subject>_outputs/01_initial_reference.png`
2. **Build plan** — calls Gemini text model to write a subject-specific 8-phase plan into `03_blender_handoff.json` (schema_version 2):
   - `parts` — catalog of every expected mesh object with exact bpy names and adjacency
   - `phases` — 8 progressive build+verify phases (existence → ratios → Z-relationships → joint normals → vertex density → material colors → lighting → camera)
   - `visual_claims` — localized VLM claims for Phase 8 (WHERE + WHAT, not abstract)
3. **Blender build** — for each phase: generate `max_generations` variants, score each against the phase's bpy rubric, checkpoint the winner, retry any remaining failures
4. **Verify** — Phase 8 runs localized visual claims against a rendered thumbnail via `verify_image_claims`
5. **Report** — phase-by-phase pass/fail, render path, remaining issues

## Dry run (no API key needed)

```
/make_blender green neon cat --dry_run
```

Or directly:

```bash
python3 -m blender_vision_critic.cli --make "green neon cat" --dry_run
```

## Key files

| File | Purpose |
|------|---------|
| `CLAUDE.md` | This file |
| `AGENTS.md` | Full agent behaviour spec |
| `.claude/commands/make_blender.md` | `/make_blender` slash command — execution loop with checkpoints, multi-generation selection, VLM visual check |
| `blender_vision_critic/blender_plan.py` | `BlenderPlan`, `BuildPhase`, `RubricItem`, `VisualClaim`, `PartSpec`; `generate_plan()` calls Gemini text model; `fallback_plan()` for dry runs |
| `blender_vision_critic/examples.py` | `run_make_workflow` — generates reference image then calls `generate_plan` |
| `blender_vision_critic/pipeline.py` | Beam-like map/reduce for the wireframe stage pipeline |
| `blender_vision_critic/stages/` | Image-generation stage prompts; `reduction_stages`, `build_up_stages`, `segmentation_stages` |
| `blender_vision_critic/verifier.py` | `verify_image_claims` — LLM-as-a-Verifier scoring |
| `blender_vision_critic/rich_progress.py` | Live Rich terminal progress tree |

## Development

```bash
# Compile check
python3 -m compileall blender_vision_critic tests

# Unit tests (no API calls)
python3 -m unittest discover -s tests -v

# CLI help
python3 -m blender_vision_critic.cli --help
```
