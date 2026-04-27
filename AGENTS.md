# AGENTS.md

## Trigger

When the user says anything like:

- "make a green neon cat"
- "build a red sports car in Blender"
- "create a low-poly banana scene"
- `/make_blender <subject>`

treat it as a complete request. Do not ask the user to enumerate stages or choose options.

**Preferred entry point** for users is the slash command:

```
/make_blender green neon cat
```

This loads `.claude/commands/make_blender.md`, which contains the step-by-step workflow.

## Default workflow

1. Run the pipeline to generate a reference image and handoff manifest:
   ```bash
   cd /home/ayyar/src/blender_vision_critic
   python3 -m blender_vision_critic.cli --make "<subject>"
   ```
   The terminal shows a live Rich progress tree. Output goes to `<subject>_outputs/` (e.g. `green_neon_cat_outputs/`).

2. Read `<subject>_outputs/03_blender_handoff.json`.

   Required fields:
   - `parts`: exact bpy object names, adjacency, color hints, texture hints
   - `phases`: fixed build scaffold
   - `verification_steps`: dynamic subject-specific verification graph
   - `visual_claims`: final localized VLM claims

3. Execute each Blender MCP step in order:
   - Inspect scene: `get_objects_summary`, `get_blendfile_summary_datablocks`
   - Clear/archive existing objects if building fresh
   - Block-out primitives matching the reference image silhouette
   - Add materials (emission/neon if the subject calls for it)
   - Set camera and lights
   - Render: `render_thumbnail_to_path` or `render_viewport_to_path`

4. Verify using `verification_steps`.

   The fixed `phases` list gives broad build order. The dynamic
   `verification_steps` graph is the subject-specific acceptance contract.
   Run a dynamic step as soon as its dependencies and target parts exist.

   Step kinds:
   - `multi_view_silhouette`: render required views and compare each view
   - `continuity`: connected parts must visibly touch; no floating/detached pieces
   - `texture`: tactile material detail must be visible, not just base color
   - `material`: palette and material separation
   - `visibility`: important parts are not hidden by camera, rim, or lighting
   - `lighting` / `camera`: final render is readable

   Failures block progress. Repair the targeted part and retry up to the step's
   `max_retries`.

5. Report artifact paths, dynamic step pass/fail, visual claim pass/fail, and
   any remaining targeted fixes.

## Dry run

When no API key is available or the user wants to see the plan without generating images:

```bash
python3 -m blender_vision_critic.cli --make "green neon cat" --dry_run
```

## Repo purpose

Efficient verifier tooling for Blender agents. The verification cascade:

1. Structured Blender data first (scene graph, meshes, transforms, materials, camera, lights)
2. Cheap render evidence next (depth/Z, normals, object masks, clay, wireframe, multi-view thumbnails)
3. Deterministic geometry/CV metrics for measurable claims
4. Local specialist models or remote VLMs only for semantic/style checks

Do not accept a scene from a single beauty render when the handoff asks for
front/side/rear/3/4 evidence. Do not accept flat material color when the
reference shows fur, plush upholstery, pebbled skin, fabric wrinkles, or wood
grain. Do not accept detached supports or floating parts.

## Important files

- `CLAUDE.md`: quickstart and prerequisites
- `.claude/commands/make_blender.md`: the `/make_blender` slash command definition
- `solution.md`: verifier architecture design memo
- `blender_vision_critic/pipeline.py`: Beam-like map/reduce pipeline (`Pipeline`, `PCollection`, `PTransform`, `MapStageDoFn`, `ReduceManifestDoFn`)
- `blender_vision_critic/rich_progress.py`: live Rich terminal progress display
- `blender_vision_critic/examples.py`: `run_make_workflow` — generates reference image and handoff manifest
- `blender_vision_critic/blender_plan.py`: `parts`, `phases`, `verification_steps`, `visual_claims`
- `blender_vision_critic/verifier.py`: LLM-as-a-Verifier scoring and multi-view similarity helpers
- `blender_vision_critic/stages/`: reduction and build-up stage prompt definitions
- `tests/`: unit tests — never call Gemini or any remote API in tests

## Development notes

- Extend `blender_vision_critic/` modules in small testable increments; keep `scripts/nano_banana_wireframe_pipeline.py` as a thin wrapper.
- Preserve Beam-like naming: `Pipeline`, `PCollection`, `PTransform`, `MapStageDoFn`, `ReduceManifestDoFn`.
- API-key loading is dependency-free: reads `.env` only as fallback when `GEMINI_API_KEY`/`GOOGLE_API_KEY` is not in the environment.
- Do not commit API keys. Do not call Gemini in tests. Mock `blender_vision_critic.gemini_client` seams.
- Progress callbacks use signature `(name: str, status: str, result: StageResult | None)` — do not add side-effectful print() calls inside pipeline stages.
- Generated images and manifests go to `output/` by default (gitignored), or a caller-specified directory.
- Do not treat Nano Banana outputs as geometry ground truth — they are visual references for Blender construction and verification only.

## Current limitations

- The pipeline generates reference images; it does not yet generate Blender meshes directly.
- Blender MCP build steps are executed by the agent reading `03_blender_handoff.json` — the Rich progress tree shows them as pending nodes but does not poll the Blender agent's progress.
- Stage verification uses Gemini vision over generated images; Blender-native verification (depth, normals, object masks) is future work.
