---
allowed-tools: Bash(python3 *), mcp__blender__execute_blender_code, mcp__blender__get_objects_summary, mcp__blender__get_blendfile_summary_datablocks, mcp__blender__get_screenshot_of_area_as_image, mcp__blender__render_viewport_to_path, mcp__blender__render_thumbnail_to_path, mcp__blender__jump_to_view3d_object_by_name, mcp__blender__get_object_detail_summary
description: Generate a Nano Banana reference image then build and verify the scene in Blender. Usage: /make_blender <subject>
---

## Subject

$ARGUMENTS

## Step 1 — Generate reference images + build plan

```bash
cd /home/ayyar/src/blender_vision_critic
python3 -m blender_vision_critic.cli --make "$ARGUMENTS"
```

For multi-part subjects (car, chair, character) where part labeling matters, use segmented mode:

```bash
python3 -m blender_vision_critic.cli --make "$ARGUMENTS" --mode segmented
```

This runs three image-generation stages before writing the build plan:
1. **`01_initial_reference.png`** — concept art reference (text → image)
2. **`01_silhouette_blocks.png`** — primitive mass block-out derived from the reference (image → image edit)
3. **`04_blueprint_views.png`** — multi-angle blueprint in fixed 2x2 order: side, 3/4, front, rear (image → image edit)

The build plan (`generate_plan`) receives all three images as multimodal context, so
proportions, part counts, and rubric thresholds are grounded in actual silhouettes
rather than just the subject string.

It generates `03_blender_handoff.json` (schema_version 2) with:
- `parts` — catalog of every expected mesh object with exact bpy names, adjacency, and texture hints
- `phases` — 8 progressive build+verify phases, each with `max_generations` and `max_retries`
- `verification_steps` — dynamic subject-specific verification graph derived from the reference images
- `visual_claims` — localized VLM claims for Phase 8

## Step 2 — Read the handoff

Read `<subject_slug>_outputs/03_blender_handoff.json`.

## Step 2.5 — Validate the handoff and split blueprint views before building

Before touching Blender, confirm the plan is complete. Run this in Bash:

```bash
python3 - <<'EOF'
import json, sys
from pathlib import Path

slug = "$ARGUMENTS".strip().lower()
import re; slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
path = Path(f"{slug}_outputs/03_blender_handoff.json")

if not path.exists():
    sys.exit(f"ERROR: {path} not found — re-run: python3 -m blender_vision_critic.cli --make \"$ARGUMENTS\"")

h = json.loads(path.read_text())
errs = []
if len(h.get("phases", [])) < 7:
    errs.append(f"Expected ≥7 phases, got {len(h.get('phases', []))}")
if not h.get("visual_claims"):
    errs.append("Missing visual_claims")
if not h.get("parts"):
    errs.append("Missing parts catalog")
if not h.get("verification_steps"):
    errs.append("Missing dynamic verification_steps graph")

if errs:
    print("INVALID HANDOFF:")
    for e in errs: print(" -", e)
    sys.exit("Re-run the CLI to regenerate the plan.")

from blender_vision_critic.verifier import split_blueprint_sheet
blueprint_path = path.parent / "04_blueprint_views.png"
if not blueprint_path.exists():
    sys.exit(f"ERROR: {blueprint_path} not found — re-run the CLI to regenerate references.")

blueprint_views = split_blueprint_sheet(blueprint_path)
print(f"OK: {len(h['phases'])} phases, {len(h['verification_steps'])} dynamic steps, {len(h['visual_claims'])} visual claims, {len(h['parts'])} parts")
print("Blueprint views:")
for view, view_path in blueprint_views.items():
    print(f" - {view}: {view_path}")
EOF
```

If validation fails, re-run `python3 -m blender_vision_critic.cli --make "$ARGUMENTS"` then re-read the handoff.

## Step 3 — Inspect the current Blender scene

```
get_objects_summary
get_blendfile_summary_datablocks
```

## Step 4 — Build with checkpoints and multi-generation selection

**Philosophy: build ONE part at a time. Multiple independent variants per phase with
automatic best-score selection beats hoping the first attempt is right.**

### Checkpoint setup

At the start of the build, create the checkpoint directory and install a preview camera so per-phase renders work even before Phase 7:

```python
import bpy, os, mathutils

os.makedirs("/tmp/blender_ckpts", exist_ok=True)

# Preview camera — Phase 7 will replace/refine this
bpy.ops.object.camera_add(location=(5, -5, 4))
cam = bpy.context.object
cam.name = "PreviewCamera"
direction = mathutils.Vector((0, 0, 0)) - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
bpy.context.scene.camera = cam

result = {"ckpt_dir": "/tmp/blender_ckpts", "preview_camera": "PreviewCamera"}
```

### Per-phase loop (repeat for each phase in order)

**bpy rubrics are eliminated.** The quality gates are:
1. **Multi-view SigLIP2 similarity** — fast, cheap, reference-image-grounded (run first)
2. **Gemini VLM check** — rich, explains what's wrong (run only if SigLIP2 passes or is unavailable)

Both are **hard gates**: failure at either triggers a retry. There is no "visual warning".

---

### Dynamic verification graph

Use `handoff["verification_steps"]` to decide what evidence to collect and what
to repair. The fixed phase list is only the broad execution scaffold; the
dynamic graph is the subject-specific contract.

Each step has:
- `kind`: `multi_view_silhouette`, `continuity`, `texture`, `material`, `visibility`, `lighting`, or `camera`
- `target_parts`: exact object names to inspect
- `views`: required views to render
- `depends_on`: earlier dynamic step ids that must pass first
- `evidence`: expected evidence sources, such as `multi_view_siglip`, `vlm`, `bpy_scene`, `depth`, `normal`, or `material_id`
- `claims`: concrete pass/fail claims grounded in the references

Run dynamic steps as soon as their dependencies and target parts exist. If a
dynamic step fails, repair the targeted parts before advancing, even when the
coarser phase would otherwise appear complete.

Examples:
- `multi_view_silhouette`: render the required `views`, run `compare_view_set`, and ask the VLM about the listed silhouette claims.
- `continuity`: inspect object transforms/contact in Blender and verify front/side renders show no floating or detached pieces.
- `texture`: verify material nodes and rendered evidence show tactile texture, not just a correct base color.

**4a. Generate a variant** (reload prev checkpoint for gen > 1)

```python
bpy.ops.wm.open_mainfile(filepath="/tmp/blender_ckpts/phase_{prev:02d}.blend")
result = {"loaded": "phase_{prev:02d}.blend"}
```

Build using `build_hints`. Between generations, **deliberately vary** the approach:
- Gen 1: follow `build_hints` literally
- Gen 2: different primitive type, different proportions, or alternate placement
- Gen 3: bolder interpretation — larger scale, more subdivisions, stronger colors

**4b. Checkpoint + render thumbnail** (skip render for phase 1)

```python
bpy.ops.wm.save_as_mainfile(filepath="/tmp/blender_ckpts/phase_{N:02d}.blend")
result = {"saved": "phase_{N:02d}.blend"}
```

```
render_thumbnail_to_path("<subject_slug>_outputs/<NN>_phase{N:02d}_{name}.png")
```

Use zero-padded phase offset (`04` for phase 1, `05` for phase 2, etc.).

**4c. Multi-view SigLIP2 similarity pre-filter** (all phases except phase 1)

Render every view needed by the phase criteria, not just the beauty camera. At
minimum, use front and 3/4 during construction; for supports, openings, and rear
silhouette, add side and rear views. One good view cannot compensate for a bad
side/rear silhouette.

The split blueprint files from Step 2.5 are the reference contract. Do not
compare a single Blender render against the full `04_blueprint_views.png` sheet;
that hides bad alignment because the sheet contains four different silhouettes.
For every `multi_view_silhouette` step, create matching Blender cameras/renders
for the required `views` list and compare each view independently.
Use the blueprint wireframe as mesh-alignment guidance: by joint refinement, the
model should be shaped with mesh edits, bevels, loops, material slots, and
texture/displacement. A final model that reads as stacked primitive CSG blocks
or loose decorative trim fails even if the single beauty render is recognizable.

```python
from blender_vision_critic.verifier import compare_view_set
from pathlib import Path
import json

render_paths = {
    "front": Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/<NN>_phase<N>_<name>_front.png"),
    "side": Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/<NN>_phase<N>_<name>_side.png"),
    "rear": Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/<NN>_phase<N>_<name>_rear.png"),
    "3/4": Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/<NN>_phase<N>_<name>_three_quarter.png"),
}
reference_paths = {
    "front": Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/blueprint_front.png"),
    "side": Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/blueprint_side.png"),
    "rear": Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/blueprint_rear.png"),
    "3/4": Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/blueprint_three_quarter.png"),
}

sim = compare_view_set(render_paths=render_paths, reference_paths=reference_paths)
print(json.dumps(sim, indent=2))
```

- If `sim["passed"] == False`: at least one required view is structurally wrong or missing. **Treat as phase failure immediately** — go to retry/next generation without running the VLM.
- If all views are unavailable because the local model is missing: skip to VLM check.

**4d. VLM render check** (hard gate — all phases except phase 1)

Run only if SigLIP2 passed (or was unavailable).

For **phases 1–6** use standard scoring (no reference comparison — blueprint is grey clay,
not a material/texture reference):

```python
from blender_vision_critic.verifier import verify_image_claims
from pathlib import Path
import json

render_path = Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/<NN>_phase<N>_<name>.png")
vlm_claims = <phase["vlm_criteria"]>

if vlm_claims and render_path.exists():
    vlm_result = verify_image_claims(
        image_path=render_path,
        claims=vlm_claims,
        output_path=Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/phase<N>_vlm.json"),
        verify_model="gemini-2.5-flash",
        env_file=Path("/home/ayyar/src/blender_vision_critic/.env"),
        use_cot=True,
    )
    print(json.dumps({"vlm_passed": vlm_result["passed"], "vlm_score": vlm_result["mean_score"],
                      "summary": vlm_result["runs"][0].get("summary","") if vlm_result["runs"] else ""}, indent=2))
```

For **phases 6–7** (material_colors and lights_and_camera), also pass the concept reference:

```python
    vlm_result = verify_image_claims(
        image_path=render_path,
        claims=vlm_claims,
        output_path=...,
        verify_model="gemini-2.5-flash",
        env_file=Path("/home/ayyar/src/blender_vision_critic/.env"),
        reference_path=Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/01_initial_reference.png"),
        use_cot=True,
    )
```

- `vlm_passed=False` → **phase failure**. Always retry regardless of anything else.
- Read the VLM `summary` — it says exactly what looks wrong. Use it to guide the next generation.

**4e. Retry on failure — adaptive claims** (up to `max_retries`)

On every VLM failure, **before rebuilding**, run `query_feature_gaps` to get specific
feedback from comparing the failed render to the concept reference:

```python
from blender_vision_critic.verifier import query_feature_gaps
from pathlib import Path

reference_path = Path("/home/ayyar/src/blender_vision_critic/<subject_slug>_outputs/01_initial_reference.png")

if reference_path.exists() and render_path.exists():
    gaps = query_feature_gaps(
        render_path=render_path,
        reference_path=reference_path,
        subject="<subject>",
        verify_model="gemini-2.5-flash",
        env_file=Path("/home/ayyar/src/blender_vision_critic/.env"),
    )
    if gaps:
        print("Adaptive claims for retry:", json.dumps(gaps, indent=2))
        # Append these gap items to vlm_claims so the retry is scored against them too.
        vlm_claims = list(vlm_claims) + gaps
```

Use the gap list to guide exactly what to fix, then rebuild with those specific issues
as additional acceptance criteria for the retry.

| Failure | Fix |
|---------|-----|
| Wrong shape/proportions | rebuild with corrected scale; or try a different primitive |
| Part not inside shell | adjust location to move inside Body bounds |
| Parts floating/detached | move closer along the relevant axis |
| Wrong color | `mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (R,G,B,1)` |
| Flat texture where reference is tactile | add procedural noise/bump, fabric wrinkles, curve fibers/hair, pebbles, or wood grain |
| No smooth shading | `bpy.ops.object.shade_smooth()` with object active |

After retry: re-checkpoint, re-render, re-run SigLIP2 + VLM (with the augmented claims).

### Phase quality gate reference

| Phase | What to build | SigLIP2 | VLM criterion |
|-------|--------------|---------|---------------|
| 1 | clear scene | (skip) | (skip) |
| 2 | Body shell | multi-view vs blueprint | front/side/rear/3/4 silhouette matches reference; opening visible |
| 3 | Interior/Pit/Legs | multi-view vs blueprint | all parts placed: interior inside shell, pit visible, legs below |
| 3b | joint refinement | multi-view vs blueprint | all connected parts visibly touch; no floating pieces or impossible gaps |
| 4 | smooth shading | multi-view vs blueprint | smooth organic curves, no faceting; silhouette still matches each view |
| 5 | material slots | multi-view vs blueprint | distinct shading per part visible |
| 6 | material colors + texture | reference + blueprint | palette and tactile surface match: plush/furry fabric, pebbled skin, wood grain, etc. |
| 7 | lights + camera | reference + blueprint | well-lit, clear highlights, correct 3/4 camera angle; details not hidden |

## Step 5 — Camera positioning

After all phases pass:
- Position camera for best 3/4 view: `location=(5, -4, 3.5)`, aimed at subject center
- Set focal length: `bpy.context.scene.camera.data.lens = 50`
- Orbit verification: render from front AND 3/4 view to catch issues invisible from one angle

## Step 6 — Phase 8: render + localized VLM visual check

The bpy phases are structural gates — not the final word on appearance.

1. **Render**: `render_thumbnail_to_path` — read the PNG visually first
2. **Run localized VLM claims** from `visual_claims` in the handoff.

   Each claim has `region` + `claim` + `visual_indicator`. Format as verifier claims:
   `"In the {region}: {claim}. Visual indicator: {visual_indicator}"`

   Run via `verify_image_claims` in Python against the rendered PNG.
   Phase 8 uses reference comparison + CoT reasoning + a stricter 0.75 threshold:

   ```python
   from blender_vision_critic.verifier import verify_image_claims, query_feature_gaps
   from pathlib import Path
   import json

   subject_slug = "<subject_slug>"
   subject = "<subject>"
   render_path = Path(f"/tmp/render_thumbnail.png")
   reference_path = Path(f"/home/ayyar/src/blender_vision_critic/{subject_slug}_outputs/01_initial_reference.png")

   claims = [v["region"] + ": " + v["claim"] + ". Look for: " + v["visual_indicator"]
             for v in handoff["visual_claims"]]

   result = verify_image_claims(
       image_path=render_path,
       claims=claims,
       output_path=Path(f"/home/ayyar/src/blender_vision_critic/{subject_slug}_outputs/08_visual_verification.json"),
       verify_model="gemini-2.5-flash",
       env_file=Path("/home/ayyar/src/blender_vision_critic/.env"),
       reference_path=reference_path if reference_path.exists() else None,
       use_cot=True,
       min_score_threshold=0.75,
   )
   print(json.dumps({"passed": result["passed"], "mean_score": result["mean_score"],
                     "failed_claims": len(result.get("failed_claims", []))}, indent=2))
   ```

3. **On Phase 8 failure** — run the gap query to get specific adaptive claims, then fix and re-verify:

   ```python
   if not result["passed"] and reference_path.exists():
       gaps = query_feature_gaps(
           render_path=render_path,
           reference_path=reference_path,
           subject=subject,
           verify_model="gemini-2.5-flash",
           env_file=Path("/home/ayyar/src/blender_vision_critic/.env"),
       )
       print("Top gaps identified:", json.dumps(gaps, indent=2))
       # Fix each gap, re-render, then re-run verify_image_claims with claims + gaps appended.
   ```

   - Part not visible → orbit camera, scale part up, or brighten material
   - Subject too small → move camera closer or increase focal length
   - Colors muddled → increase saturation of BSDF base colors
   - Texture missing → add visible material detail before accepting the phase
   - Detached/floating support → move endpoints until the connection is visibly continuous in front and side views

## Step 7 — Report

- Phase-by-phase: name, generations tried, winner score, retries used, final pass/fail
- Parts built vs `parts` catalog — any missing?
- Visual claims: pass/fail per claim with evidence
- Final render path
- Remaining issues + targeted fixes
