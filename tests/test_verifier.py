import json
import tempfile
from pathlib import Path

from absl.testing import absltest

from blender_vision_critic.models import Stage
from blender_vision_critic.verifier import (
    aggregate_verification_runs,
    check_scene_part_integrity,
    compare_view_set,
    final_visual_claim_strings,
    split_blueprint_sheet,
    stage_claims,
    verify_final_handoff_render,
    verification_score,
)


class VerifierTest(absltest.TestCase):
    def test_compare_view_set_fails_missing_view(self):
        result = compare_view_set(
            render_paths={"front": Path("front_render.png")},
            reference_paths={
                "front": Path("front_ref.png"),
                "side": Path("side_ref.png"),
            },
            compare_fn=lambda **_: {"similarity": 0.9, "passed": True},
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["missing_views"], ["side"])
        self.assertIn("side", result["failed_views"])

    def test_split_blueprint_sheet_writes_four_named_views(self):
        try:
            from PIL import Image
        except Exception:
            self.skipTest("Pillow not installed")

        colors = {
            "side": (255, 0, 0),
            "3/4": (0, 255, 0),
            "front": (0, 0, 255),
            "rear": (255, 255, 0),
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sheet = Image.new("RGB", (40, 40))
            sheet.paste(colors["side"], (0, 0, 20, 20))
            sheet.paste(colors["3/4"], (20, 0, 40, 20))
            sheet.paste(colors["front"], (0, 20, 20, 40))
            sheet.paste(colors["rear"], (20, 20, 40, 40))
            blueprint_path = tmp_path / "04_blueprint_views.png"
            sheet.save(blueprint_path)

            paths = split_blueprint_sheet(blueprint_path, trim_fraction=0)

            self.assertEqual(
                set(paths),
                {"front", "side", "rear", "3/4"},
            )
            self.assertEqual(paths["3/4"].name, "blueprint_three_quarter.png")
            for view, path in paths.items():
                self.assertTrue(path.exists())
                image = Image.open(path)
                self.assertEqual(image.size, (20, 20))
                self.assertEqual(image.getpixel((10, 10)), colors[view])

    def test_blueprint_stage_claims_require_layout_and_no_text(self):
        claims = stage_claims(
            Stage("04_blueprint_views", "prompt"),
            "avocado car",
            criteria_count=3,
        )

        self.assertTrue(any("top-left side view" in claim for claim in claims))
        self.assertTrue(any("not swapped or duplicated" in claim for claim in claims))
        self.assertTrue(any("no title" in claim.lower() for claim in claims))

    def test_final_target_stage_claims_reject_primitive_kit(self):
        claims = stage_claims(
            Stage("07_final_low_poly_target", "prompt"),
            "red sports car",
            criteria_count=3,
        )

        self.assertTrue(any("not a stacked primitive-kit assembly" in claim for claim in claims))
        self.assertTrue(any("floating trim" in claim for claim in claims))

    def test_compare_view_set_fails_any_bad_view(self):
        def fake_compare(*, render_path, reference_path, min_similarity):
            del reference_path, min_similarity
            if "side" in str(render_path):
                return {"similarity": 0.25, "passed": False}
            return {"similarity": 0.8, "passed": True}

        result = compare_view_set(
            render_paths={
                "front": Path("front_render.png"),
                "side": Path("side_render.png"),
            },
            reference_paths={
                "front": Path("front_ref.png"),
                "side": Path("side_ref.png"),
            },
            compare_fn=fake_compare,
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_views"], ["side"])

    def test_aggregate_verification_runs_uses_granular_scores(self):
        result = aggregate_verification_runs(
            [
                {
                    "claims": [
                        {"passed": True, "score": 8},
                        {"passed": False, "score": 4},
                    ]
                }
            ],
            granularity=10,
        )

        self.assertAlmostEqual(result["mean_score"], 0.5)
        self.assertFalse(result["passed"])
        self.assertLen(result["failed_claims"], 1)

    def test_aggregate_verification_runs_fails_any_failed_claim_even_with_high_mean(self):
        result = aggregate_verification_runs(
            [
                {
                    "claims": [
                        {"passed": True, "score": 10},
                        {"passed": False, "score": 9},
                        {"passed": True, "score": 10},
                    ]
                }
            ],
            granularity=10,
        )

        self.assertGreater(result["mean_score"], 0.8)
        self.assertFalse(result["passed"])
        self.assertLen(result["failed_claims"], 1)

    def test_verification_score_reads_new_aggregate_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "verification.json"
            path.write_text(json.dumps({"mean_score": 0.75}), encoding="utf-8")

            self.assertEqual(verification_score(str(path)), 0.75)

    def test_scene_part_integrity_rejects_extraneous_pit_toroids(self):
        result = check_scene_part_integrity(
            objects=[
                {"name": "Pit", "type": "MESH", "visible": True},
                {"name": "Pit_ring_01", "type": "MESH", "visible": True},
                {"name": "Pit_radial_spoke_01", "type": "CURVE", "visible": True},
                {"name": "KeyLight", "type": "LIGHT", "visible": True},
            ],
            parts=[
                {
                    "name": "Pit",
                    "atomic": True,
                    "allowed_detail_objects": [],
                }
            ],
        )

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["atomic_detail_violations"]["Pit"],
            ["Pit_radial_spoke_01", "Pit_ring_01"],
        )

    def test_scene_part_integrity_allows_declared_detail_objects(self):
        result = check_scene_part_integrity(
            objects=[
                {"name": "Seat", "type": "MESH", "visible": True},
                {"name": "Button_01", "type": "MESH", "visible": True},
            ],
            parts=[
                {
                    "name": "Seat",
                    "atomic": False,
                    "allowed_detail_objects": ["Button_01"],
                }
            ],
        )

        self.assertTrue(result["passed"])

    def test_final_visual_claim_strings_preserve_region_and_indicator(self):
        claims = final_visual_claim_strings({
            "visual_claims": [
                {
                    "region": "water surface",
                    "claim": "water shows mirrored pavilion shapes",
                    "visual_indicator": "inverted gold and dark roof colors aligned below the building",
                }
            ]
        })

        self.assertEqual(
            claims,
            [
                "water surface: water shows mirrored pavilion shapes. Look for: inverted gold and dark roof colors aligned below the building"
            ],
        )

    def test_verify_final_handoff_render_uses_strict_threshold_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            handoff_path = tmp_path / "03_blender_handoff.json"
            render_path = tmp_path / "08_final.png"
            reference_path = tmp_path / "01_initial_reference.png"
            render_path.write_bytes(b"fake")
            reference_path.write_bytes(b"fake-ref")
            handoff_path.write_text(
                json.dumps({
                    "visual_claims": [
                        {
                            "region": "trees",
                            "claim": "trees are not blob placeholders",
                            "visual_indicator": "branching limbs and clustered leaves",
                        }
                    ]
                }),
                encoding="utf-8",
            )
            calls = []

            def fake_verify(**kwargs):
                calls.append(kwargs)
                return {"passed": False, "mean_score": 0.5}

            result = verify_final_handoff_render(
                handoff_path=handoff_path,
                render_path=render_path,
                env_file=tmp_path / ".env",
                verify_fn=fake_verify,
            )

            self.assertFalse(result["passed"])
            self.assertLen(calls, 1)
            self.assertEqual(calls[0]["min_score_threshold"], 0.75)
            self.assertTrue(calls[0]["use_cot"])
            self.assertEqual(calls[0]["reference_path"], reference_path)
            self.assertIn("not blob placeholders", calls[0]["claims"][0])


if __name__ == "__main__":
    absltest.main()
