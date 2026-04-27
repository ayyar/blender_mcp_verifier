from absl.testing import absltest

from blender_vision_critic.stages import iter_stages, read_stage_names, select_stages


class StageSelectionTest(absltest.TestCase):
    def test_iter_stages_both_preserves_expected_order(self):
        names = [stage.name for stage in iter_stages("red sports car", "both")]

        self.assertEqual(
            names,
            [
                "01_silhouette_blocks",
                "02_extreme_low_poly_wireframe",
                "03_medium_low_poly_wireframe",
                "04_blueprint_views",
                "05_build_from_primitives",
                "06_build_with_bevels_and_cuts",
                "07_final_low_poly_target",
            ],
        )

    def test_read_stage_names_trims_empty_items(self):
        self.assertEqual(read_stage_names(" a, ,b "), {"a", "b"})

    def test_select_stages_rejects_unknown_names(self):
        stages = list(iter_stages("red sports car", "reduce"))

        with self.assertRaises(SystemExit):
            select_stages(stages, stage_names="missing", max_stages=None)

    def test_blueprint_prompt_requires_exact_layout_without_text(self):
        stage = [
            stage for stage in iter_stages("red sports car", "reduce")
            if stage.name == "04_blueprint_views"
        ][0]

        self.assertIn("top-left: side view", stage.prompt)
        self.assertIn("bottom-left: front view", stage.prompt)
        self.assertIn("Do not duplicate a front view in the side slot", stage.prompt)
        self.assertIn("NO TEXT. NO LABELS. NO ANNOTATIONS. NO TITLE.", stage.prompt)

    def test_build_up_prompts_reject_final_primitive_kit(self):
        prompts = {stage.name: stage.prompt for stage in iter_stages("red sports car", "build")}

        self.assertIn("TEMPORARY Blender block-out", prompts["05_build_from_primitives"])
        self.assertIn("not the final mesh", prompts["05_build_from_primitives"])
        self.assertIn("not a collection of unrelated cubes", prompts["06_build_with_bevels_and_cuts"])
        self.assertIn("rather than separate floating trim", prompts["07_final_low_poly_target"])


if __name__ == "__main__":
    absltest.main()
