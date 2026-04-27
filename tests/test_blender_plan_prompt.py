from absl.testing import absltest

from blender_vision_critic import blender_plan


class BlenderPlanPromptTest(absltest.TestCase):
    def test_prompt_requires_dynamic_verification_step_graph(self):
        prompt = blender_plan._PLAN_PROMPT

        self.assertIn("DYNAMIC VERIFICATION STEP GRAPH", prompt)
        self.assertIn("verification_steps", prompt)
        self.assertIn("Do not force every subject into the same verification nodes", prompt)

    def test_prompt_requires_multi_view_silhouette_attention(self):
        prompt = blender_plan._PLAN_PROMPT

        self.assertIn("MULTI-VIEW SILHOUETTE", prompt)
        self.assertIn("FRONT, SIDE,\n     REAR, and 3/4", prompt)
        self.assertIn("Multi-view silhouette verification is mandatory", prompt)

    def test_prompt_requires_texture_and_continuity_claims(self):
        prompt = blender_plan._PLAN_PROMPT

        self.assertIn("Texture verification is mandatory", prompt)
        self.assertIn("furry", prompt)
        self.assertIn("Continuity verification is mandatory", prompt)
        self.assertIn("no visible gap", prompt)

    def test_prompt_requires_atomic_part_detail_policy(self):
        prompt = blender_plan._PLAN_PROMPT

        self.assertIn("Part atomicity is mandatory", prompt)
        self.assertIn("no separate ring or spoke objects", prompt)
        self.assertIn("part_atomicity", prompt)

    def test_parse_plan_preserves_texture_hints(self):
        plan = blender_plan._parse_plan(
            "fuzzy chair",
            """
            {
              "parts": [
                {
                  "name": "Seat",
                  "connects_to": ["Leg_FL"],
                  "color_hint": "#88AA44",
                  "texture_hint": "fuzzy upholstery",
                  "atomic": true,
                  "detail_policy": "tufting is mesh relief on Seat",
                  "allowed_detail_objects": []
                }
              ],
              "phases": [
                {
                  "phase_num": 1,
                  "name": "scene_setup",
                  "description": "clear scene",
                  "build_hints": [],
                  "verify_intro": "",
                  "max_retries": 1,
                  "max_generations": 1,
                  "vlm_criteria": [],
                  "rubric": []
                }
              ],
              "visual_claims": []
            }
            """,
        )

        self.assertEqual(plan.parts[0].texture_hint, "fuzzy upholstery")
        self.assertTrue(plan.parts[0].atomic)
        self.assertEqual(plan.parts[0].detail_policy, "tufting is mesh relief on Seat")
        self.assertEqual(plan.to_dict()["parts"][0]["texture_hint"], "fuzzy upholstery")
        self.assertEqual(
            plan.to_dict()["parts"][0]["detail_policy"],
            "tufting is mesh relief on Seat",
        )

    def test_parse_plan_preserves_dynamic_verification_steps(self):
        plan = blender_plan._parse_plan(
            "avocado chair",
            """
            {
              "parts": [
                {
                  "name": "Seat",
                  "connects_to": ["Leg_FL"],
                  "color_hint": "#88AA44",
                  "texture_hint": "fuzzy upholstery"
                }
              ],
              "phases": [
                {
                  "phase_num": 1,
                  "name": "scene_setup",
                  "description": "clear scene",
                  "build_hints": [],
                  "verify_intro": "",
                  "max_retries": 1,
                  "max_generations": 1,
                  "vlm_criteria": [],
                  "rubric": []
                }
              ],
              "verification_steps": [
                {
                  "id": "upholstery_texture",
                  "name": "Upholstery texture",
                  "kind": "texture",
                  "target_parts": ["Seat"],
                  "views": ["front", "3/4"],
                  "depends_on": ["shell_silhouette"],
                  "evidence": ["vlm", "render"],
                  "claims": ["Seat reads as fuzzy fabric, not flat plastic."],
                  "max_retries": 3
                }
              ],
              "visual_claims": []
            }
            """,
        )

        self.assertEqual(plan.verification_steps[0].id, "upholstery_texture")
        self.assertEqual(plan.verification_steps[0].kind, "texture")
        self.assertEqual(plan.verification_steps[0].target_parts, ["Seat"])
        self.assertIn("verification_steps", plan.to_dict())
        self.assertEqual(
            plan.to_dict()["verification_steps"][0]["views"],
            ["front", "3/4"],
        )


if __name__ == "__main__":
    absltest.main()
