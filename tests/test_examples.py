import json
import tempfile
from pathlib import Path

from absl.testing import absltest

from blender_vision_critic.config import PipelineConfig
from blender_vision_critic.examples import run_make_workflow


class ExamplesTest(absltest.TestCase):
    def test_make_workflow_dry_run_writes_manifest_without_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = PipelineConfig(
                make="green neon cat",
                output_dir=Path(tmp),
                dry_run=True,
            )

            run_make_workflow(config)

            manifest_path = Path(tmp) / "make_manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["pipeline"], "NanoBananaMakeWorkflow")
            self.assertEqual(manifest["subject"], "green neon cat")
            self.assertEqual(manifest["status"], "planned")
            self.assertTrue(manifest["dry_run"])

    def test_make_workflow_dry_run_handoff_contains_dynamic_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = PipelineConfig(
                make="green neon cat",
                output_dir=Path(tmp),
                dry_run=True,
                blender_handoff=True,
            )

            run_make_workflow(config, log=lambda _: None)

            handoff_path = Path(tmp) / "03_blender_handoff.json"
            handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
            self.assertIn("verification_steps", handoff)
            step_kinds = {step["kind"] for step in handoff["verification_steps"]}
            self.assertIn("multi_view_silhouette", step_kinds)
            self.assertIn("continuity", step_kinds)
            self.assertIn("texture", step_kinds)


if __name__ == "__main__":
    absltest.main()
