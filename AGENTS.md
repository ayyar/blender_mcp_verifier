# AGENTS.md

## Agent Quickstart

If the user says something like:

```text
$blender-vision-critic make a green neon cat
```

Treat it as the complete request. Do not ask the user to choose every stage.

Default behavior:

1. Use `--make "<subject>"` for the initial Nano Banana reference workflow.
2. Read `make_manifest.json` and `03_blender_handoff.json`.
3. Use Blender MCP to build or update the scene.
4. Verify with Blender scene data and a render.
5. Report the artifact paths and any failed criteria.

Command shape:

```bash
cd /home/ayyar/src/blender_vision_critic
python3 scripts/nano_banana_wireframe_pipeline.py --make "green neon cat"
```

Dry-run shape when API calls are not wanted or no API key is available:

```bash
python3 scripts/nano_banana_wireframe_pipeline.py \
  --make "green neon cat" \
  --dry_run
```

## Repo Purpose

This repo explores efficient verifier tooling for Blender agents.

The main direction is a Blender-grounded verifier cascade:

1. Use structured Blender data first: scene graph, meshes, transforms, materials, camera, lights, object visibility, dependency graph.
2. Use cheap render evidence next: depth/Z, normals, object masks, material/PBR debug views, clay renders, wireframe views, multi-view thumbnails.
3. Use deterministic geometry/CV metrics for measurable claims.
4. Use local specialist models or remote VLMs only for semantic/style checks that cannot be answered cheaply.

## Important Files

- `solution.md`: design memo for the verifier architecture.
- `scripts/nano_banana_wireframe_pipeline.py`: thin executable CLI wrapper for installed/package-aware environments.
- `blender_vision_critic/`: importable package for pipeline, stages, Gemini API seams, verifier scoring, GUI, and manifests.
- `blender_vision_critic/stages/`: stage prompt definitions and stage selection helpers.
- `tests/`: unit tests using `absl.testing.absltest`. Tests must not call Gemini or any paid remote API.
- `README.md`: user-facing run instructions.
- `prompt.txt`: original prompt that motivated the work.

## Development Notes

- Prefer extending the importable `blender_vision_critic/` modules in small, testable increments. Keep `scripts/nano_banana_wireframe_pipeline.py` as a thin wrapper.
- Preserve the Beam-like naming for the staged pipeline:
  - `Pipeline`
  - `PCollection`
  - `PTransform`
  - `MapStageDoFn`
  - `ReduceManifestDoFn`
- Keep API-key loading dependency-free. The script should read `.env` only as a fallback when `GEMINI_API_KEY` or `GOOGLE_API_KEY` is not already in the environment.
- Do not commit real API keys, generated secrets, or private `.env` contents.
- Do not make Gemini API calls in tests. Mock `blender_vision_critic.gemini_client` and `blender_vision_critic.pipeline.verify_image_claims` seams.
- Generated images and output manifests should normally go into the default gitignored `output/` directory or caller-provided output directories.
- Do not treat Nano Banana outputs as geometry ground truth. They are visual references for later Blender construction and verification.
- CLI flags are defined with `absl-py` in `blender_vision_critic/cli.py`. Keep absl at the CLI boundary and pass `PipelineConfig` into package code.
- Prefer `python3 -m blender_vision_critic.cli ...` for local source-tree CLI runs. The `nano-banana-wireframe` console script is available after package installation.

## Commands

Check the CLI:

```bash
python3 -m blender_vision_critic.cli --help
```

Run a dry pipeline without API calls:

```bash
python3 -m blender_vision_critic.cli reference.png \
  --subject "red sports car" \
  --dry_run
```

Compile-check after edits:

```bash
python3 -m py_compile scripts/nano_banana_wireframe_pipeline.py
python3 -m compileall blender_vision_critic tests
```

Run unit tests without Gemini API calls:

```bash
python3 -m unittest discover -s tests -v
```

Open the GUI:

```bash
python3 -m blender_vision_critic.cli --ui
```

## Implementation Guidance

- For Blender verification work, add narrow tools that return JSON plus optional small images.
- Favor decomposed criteria over one coarse score.
- When adapting LLM-as-a-Verifier ideas, expose controls for:
  - criteria count/decomposition
  - repeated verifications
  - scoring granularity
  - evidence channels
- For image evidence, prefer cropped or diagnostic buffers over full screenshots.
- For PBR checks, inspect material graph values directly before using a VLM.

## Current Limitations

- The prototype does not yet generate Blender meshes.
- The GUI is a small Tkinter control panel, not a full asset browser.
- Stage verification currently uses Gemini vision over generated images; Blender-native verification is still future work.
