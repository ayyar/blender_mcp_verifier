import json
import tempfile
from pathlib import Path

from absl.testing import absltest

from blender_vision_critic.verifier import (
    aggregate_verification_runs,
    check_scene_part_integrity,
    compare_view_set,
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


if __name__ == "__main__":
    absltest.main()
