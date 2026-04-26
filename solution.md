# Efficient Agentic Verifiers for Blender VLM Workflows

## What Blender currently exposes

The live Blender scene is the default scene in the Geometry Nodes workspace:

- Render engine: `BLENDER_EEVEE`
- Objects: `Cube`, `Camera`, `Light`
- Active object: `Cube`
- Visible viewport: solid-shaded cube on the grid, camera at left, light above/right
- Available workspaces include Layout, Modeling, Geometry Nodes, Shading, Scripting, Rendering, Compositing, UV Editing, Texture Paint, Sculpting, and Animation

The important point is that a verifier should not start with screenshots. Blender already has structured ground truth: scene graph, mesh data, transforms, materials, modifiers, camera, lights, dependency graph, and render passes.

## Short answer

Do not build the primary critic around screenshot plus VLM. Use a cascade:

1. **Blender structured checks**
   Query `bpy` directly for objects, transforms, bounding boxes, materials, modifiers, geometry nodes, mesh stats, camera framing, lights, collections, constraints, visibility, and dependency-graph evaluated geometry.

2. **Cheap synthetic render buffers**
   Render low-resolution non-photoreal buffers: object ID, material ID, depth/Z, normals, position, cryptomatte, mask-only silhouettes, wireframe, clay render, and multi-view thumbnails.

3. **Classical CV and geometry tests**
   Run connected components, silhouette coverage, bounding-box overlap, contour checks, color histograms, edge density, symmetry, collision/intersection tests, scale tests, and topology checks.

4. **Small local specialist models**
   Use local segmentation/detection/embedding models only when structured checks are insufficient. Examples: SAM 3/SAM 2 for segmentation, Grounding DINO/YOLO-World for open-vocabulary detection, CLIP/SigLIP/DFN embeddings for style or semantic retrieval, OCR for text.

5. **VLM escalation**
   Send an image to a remote or large VLM only for failures that require subjective or semantic judgment: "does this look like a cozy cafe?", "is the composition pleasing?", "does the final asset match the user intent?" Even then, send cropped, low-resolution, annotated evidence rather than the full screenshot.

This gives you agentic verification without making every check a VLM call.

## Gemma 4 + SAM 3D?

I would not make that the core plan.

As of the official Google Gemma docs I checked, the public documented Gemma family is Gemma 3, Gemma 3n, PaliGemma 2, CodeGemma, ShieldGemma, and related variants. I would avoid anchoring the architecture on "Gemma 4" unless you have actual weights, licenses, runtime benchmarks, and a stable local serving path in your environment.

SAM 3D is also not the right default tool for Blender verification. SAM 3D reconstructs 3D geometry from natural images. In Blender, you already have the real 3D geometry. Using SAM 3D to reconstruct a scene from a screenshot throws away ground truth and then tries to recover it. That is useful for verifying image-only external references or imported photos, not for verifying Blender scenes.

SAM-style segmentation can still be useful in the cascade:

- Use SAM 3/SAM 2 for mask extraction from rendered views when you need image-space masks.
- Prefer Blender object-index/cryptomatte masks when the target object exists in the scene.
- Use SAM 3D only when the input is an external natural image and you need a rough 3D hypothesis.

## Better verifier design

### 1. Make the verifier question compiler explicit

Convert user intent into checkable claims:

- Object existence: "there is a cube", "there are three chairs"
- Spatial relation: "lamp is above table", "camera sees the object"
- Geometry: "the object is round", "mesh is manifold", "no obvious intersections"
- Material/color: "red glossy sphere", "wooden table"
- Composition: "subject centered", "fills 40-70% of frame"
- Lighting: "lit from left", "not underexposed"
- Style/semantic: "looks like a sci-fi control room"

Each claim should choose the cheapest verifier that can answer it.

### 2. Use Blender-native verifiers first

These are nearly free and do not require sending screenshots anywhere:

- Scene graph: names, object types, collection membership, hierarchy
- Transforms: location, rotation, scale, parent transforms
- Bounds: world-space AABB/OBB, dimensions, distances, relative positions
- Mesh stats: vertex count, face count, normals, non-manifold edges, holes
- Materials: material slots, base color, roughness, metallic, texture presence
- Modifiers/nodes: geometry node tree contents, modifier stack, unapplied transforms
- Camera: field of view, clipping, projected bounding boxes, object coverage
- Lights: type, energy, direction, shadows
- Visibility: hidden flags, viewport/render visibility, occlusion by ray casts

For many Blender prompts, this answers 70-90% of verification cheaply.

### 3. Render data buffers, not screenshots

When you need image-space evidence, render small buffers:

- `Z` depth
- `NORMAL`
- `POSITION`
- `OBJECT_INDEX`
- `MATERIAL_INDEX`
- `UV`
- `MIST`
- Cryptomatte object/material/asset masks
- Clay render with flat material
- Wireframe overlay
- Multi-view orthographic thumbnails

These buffers are compact and machine-readable. They also avoid leaking the full visual screenshot to an LLM.

### 4. Add deterministic image metrics

From masks and buffers, compute:

- Subject coverage percentage
- Centering and margins
- Occlusion ratio
- Visible object count
- Silhouette compactness/roundness
- Depth ordering
- Left/right/above/below relations in camera space
- Color/material distribution
- Edge density and clutter
- Multi-view consistency

These are ideal for an "agentic critic": the critic can ask targeted questions, call narrow tools, and return evidence with pass/fail plus confidence.

### 5. Use local small models selectively

Good local add-ons:

- **SAM 3/SAM 2**: segmentation masks when Blender IDs are unavailable or when checking imported raster references.
- **Grounding DINO / YOLO-World**: open-vocabulary object detection on final renders.
- **CLIP/SigLIP/DFN**: text-image similarity or style retrieval checks.
- **OCR**: text correctness in rendered labels/signs.
- **Tiny VLM**: only for local natural-language summaries of cropped evidence, not as the primary judge.

For limited VRAM, run these models one at a time, quantized where possible, and on small crops. Keep Blender buffers and classical checks CPU-side.

### 6. Remote VLM only as the last stage

Use a remote VLM when the claim is subjective or hard to formalize. Send:

- One or a few downscaled final renders
- Crops around disputed objects
- Object masks or colored outlines
- A JSON summary from Blender
- The specific claim to judge

Do not send a raw full screenshot by default. Send a compact evidence package.

## Recommended cascade

```text
User/spec claim
  -> structured Blender query
  -> geometry/math verifier
  -> low-res render pass or mask
  -> classical CV metric
  -> local specialist model if needed
  -> remote VLM only for unresolved semantic/style checks
```

Example:

```text
"A red sphere sits on top of a wooden table"

1. Query objects/materials:
   - sphere-like mesh exists?
   - table-like object exists?
   - sphere material red?
   - table material wood-like or named wood?

2. Geometry:
   - sphere bottom z approximately equals table top z?
   - sphere center xy inside table top bounds?

3. Render buffers:
   - object masks visible from camera?
   - sphere not heavily occluded?

4. Optional local detector/VLM:
   - only if names/material metadata are ambiguous.
```

## Practical implementation plan

Build a small verifier toolkit with tools like:

- `scene_summary()`
- `object_details(name)`
- `find_objects(query)`
- `evaluate_geometry()`
- `camera_projection(name)`
- `visibility_report(name, camera)`
- `render_pass(pass_type, resolution)`
- `mask_metrics(mask)`
- `compare_claim_to_scene(claim)`
- `escalate_to_vlm(evidence_package)`

Each tool should return JSON plus optional tiny images. The agent should reason over the JSON first.

## Nano Banana reference-generation helper

I added a prototype script at `scripts/nano_banana_wireframe_pipeline.py`.

Its role is not to verify Blender geometry directly. Its role is to turn an
input reference image into staged construction references that are easier for a
Blender agent to reproduce:

- silhouette/block-out sheet
- extreme low-poly wireframe
- medium low-poly wireframe
- multi-view blueprint
- primitive build-up pass
- bevel/cut build-up pass
- final low-poly target

Use it in dry-run mode to inspect the prompts without calling Google:

```bash
python scripts/nano_banana_wireframe_pipeline.py reference.png \
  --subject "red sports car" \
  --output-dir wireframe_outputs \
  --dry-run
```

Use it with the Gemini API after installing dependencies and setting an API key:

```bash
python -m pip install google-genai pillow
export GEMINI_API_KEY="..."
python scripts/nano_banana_wireframe_pipeline.py reference.png \
  --subject "red sports car" \
  --output-dir wireframe_outputs
```

The default model is `gemini-3.1-flash-image-preview` because Google's current
Nano Banana docs describe it as Nano Banana 2. For a cheaper/faster original
Nano Banana pass, use:

```bash
python scripts/nano_banana_wireframe_pipeline.py reference.png \
  --subject "red sports car" \
  --model gemini-2.5-flash-image
```

The intended loop is:

```text
reference image
  -> Nano Banana staged low-poly/wireframe references
  -> Blender script builds primitive block-out
  -> Blender structured checks compare proportions/masks
  -> next build-up stage
  -> final low-poly Blender scene
```

## Verdict

Use Gemma/Gemma-like local models as planners or text critics if they fit your VRAM, but do not depend on them for visual verification. Use SAM 3/SAM 2 for segmentation only when Blender-native masks are unavailable. Use SAM 3D for external image-to-3D problems, not routine Blender scene verification.

The winning setup is a **Blender-grounded cascade**: exact scene data first, synthetic buffers second, classical/local CV third, VLM last.

## Sources checked

- Blender exposes render passes such as Z/depth, normal, position, object index, material index, and cryptomatte via view-layer pass settings.
- Official Google Gemma docs currently document Gemma 3/Gemma 3n/PaliGemma 2 and related variants, not a stable official Gemma 4 path.
- Meta's SAM 3D Objects repository describes SAM 3D as reconstructing full 3D shape, texture, and layout from a single image.
- Meta's SAM 3D Body repository describes single-image full-body human mesh recovery.
