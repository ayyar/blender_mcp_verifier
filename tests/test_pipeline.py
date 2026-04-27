import tempfile
from pathlib import Path
from unittest import mock

from absl.testing import absltest

from blender_vision_critic.config import PipelineConfig
from blender_vision_critic.pipeline import run_wireframe_beam_pipeline


class PipelineTest(absltest.TestCase):
    def test_dry_run_writes_plan_and_never_calls_gemini(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = PipelineConfig(
                subject="red sports car",
                output_dir=Path(tmp),
                dry_run=True,
                max_stages=2,
            )
            image = Path(tmp) / "input.png"
            image.write_bytes(b"not used in dry run")

            with mock.patch(
                "blender_vision_critic.gemini_client.call_gemini_image_edit_with_client"
            ) as call_image:
                manifest = run_wireframe_beam_pipeline(config, image, log=lambda _: None)

            self.assertFalse(call_image.called)
            self.assertEqual(manifest["stage_count"], 2)
            self.assertEqual(manifest["ok_count"], 0)
            self.assertEqual(manifest["planned_count"], 2)
            self.assertEqual(manifest["error_count"], 0)
            self.assertTrue((Path(tmp) / "wireframe_plan.json").exists())
            self.assertTrue((Path(tmp) / "pipeline_manifest.json").exists())

    def test_api_mode_uses_mocked_generation_and_verification_seams(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = PipelineConfig(
                subject="red sports car",
                output_dir=Path(tmp),
                dry_run=False,
                verify_stages=True,
                max_stages=1,
            )
            image = Path(tmp) / "input.png"
            image.write_bytes(b"fake")

            def fake_image_edit(*, output_path, **_kwargs):
                output_path.write_bytes(b"fake-png")

            def fake_verify(*, output_path, **_kwargs):
                output_path.write_text('{"mean_score": 0.8}\n', encoding="utf-8")
                return {"mean_score": 0.8}

            with mock.patch(
                "blender_vision_critic.gemini_client.call_gemini_image_edit_with_client",
                side_effect=fake_image_edit,
            ) as call_image, mock.patch(
                "blender_vision_critic.pipeline.verify_image_claims",
                side_effect=fake_verify,
            ) as call_verify:
                manifest = run_wireframe_beam_pipeline(config, image, log=lambda _: None)

            self.assertEqual(call_image.call_count, 1)
            self.assertEqual(call_verify.call_count, 1)
            self.assertEqual(manifest["ok_count"], 1)
            self.assertEqual(manifest["mean_verification_score"], 0.8)

    def test_blueprint_stage_writes_split_view_files(self):
        try:
            from PIL import Image
        except Exception:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory() as tmp:
            config = PipelineConfig(
                subject="red sports car",
                output_dir=Path(tmp),
                dry_run=False,
                verify_stages=False,
                stages="04_blueprint_views",
            )
            image = Path(tmp) / "input.png"
            image.write_bytes(b"fake")

            def fake_image_edit(*, output_path, **_kwargs):
                Image.new("RGB", (40, 40), (255, 255, 255)).save(output_path)

            with mock.patch(
                "blender_vision_critic.gemini_client.call_gemini_image_edit_with_client",
                side_effect=fake_image_edit,
            ):
                manifest = run_wireframe_beam_pipeline(config, image, log=lambda _: None)

            self.assertEqual(manifest["ok_count"], 1)
            for filename in (
                "blueprint_side.png",
                "blueprint_three_quarter.png",
                "blueprint_front.png",
                "blueprint_rear.png",
            ):
                self.assertTrue((Path(tmp) / filename).exists(), filename)


if __name__ == "__main__":
    absltest.main()
