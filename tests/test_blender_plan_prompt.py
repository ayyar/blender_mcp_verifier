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

    def test_prompt_rejects_blob_trees_and_fake_water_streaks(self):
        prompt = blender_plan._PLAN_PROMPT

        self.assertIn("TREE AND FOLIAGE QUALITY", prompt)
        self.assertIn("not a lone cylinder with a sphere on top", prompt)
        self.assertIn("WATER REFLECTION QUALITY", prompt)
        self.assertIn("few unrelated white strokes", prompt)

    def test_prompt_requires_atomic_part_detail_policy(self):
        prompt = blender_plan._PLAN_PROMPT

        self.assertIn("Part atomicity is mandatory", prompt)
        self.assertIn("no separate ring or spoke objects", prompt)
        self.assertIn("part_atomicity", prompt)

    def test_prompt_requires_vehicle_detail_parts(self):
        prompt = blender_plan._PLAN_PROMPT

        self.assertIn("Small semantic details are not optional", prompt)
        self.assertIn("driver/passenger seats and headrests", prompt)
        self.assertIn("steering wheel and steering column", prompt)
        self.assertIn("headlights, tail lights", prompt)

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

    def test_parse_plan_ignores_rubric_json_input(self):
        plan = blender_plan._parse_plan(
            "generic subject",
            """
            {
              "parts": [],
              "phases": [
                {
                  "phase_num": 2,
                  "name": "primary_mass",
                  "description": "bad proxy checks",
                  "build_hints": [],
                  "verify_intro": "",
                  "max_retries": 1,
                  "max_generations": 1,
                  "vlm_criteria": [],
                  "rubric": [
                    {
                      "claim": "Object exists",
                      "bpy_check": "bpy.data.objects.get('Body') is not None",
                      "operator": "==",
                      "expected": "True",
                      "severity": "error"
                    }
                  ]
                }
              ],
              "verification_steps": [],
              "visual_claims": []
            }
            """,
        )

        self.assertEqual(plan.phases[0].rubric, [])
        self.assertEqual(plan.to_dict()["phases"][0]["rubric"], [])

    def test_vehicle_plan_adds_missing_detail_coverage(self):
        plan = blender_plan._parse_plan(
            "avocado car with 6 wheels",
            """
            {
              "parts": [
                {
                  "name": "Body",
                  "connects_to": [],
                  "color_hint": "#448844",
                  "texture_hint": "pebbled skin"
                }
              ],
              "phases": [
                {
                  "phase_num": 3,
                  "name": "secondary_masses",
                  "description": "add details",
                  "build_hints": [],
                  "verify_intro": "",
                  "max_retries": 1,
                  "max_generations": 1,
                  "vlm_criteria": [],
                  "rubric": []
                }
              ],
              "verification_steps": [],
              "visual_claims": []
            }
            """,
        )

        part_names = {part.name for part in plan.parts}
        self.assertIn("DriverSeat", part_names)
        self.assertIn("PassengerSeat", part_names)
        self.assertIn("SteeringWheel", part_names)
        self.assertIn("Windshield", part_names)
        self.assertIn("Headlight_L", part_names)
        self.assertIn("TailLight_L", part_names)
        self.assertIn("Wheel_FM", part_names)
        self.assertIn("Wheel_BM", part_names)
        self.assertEqual(
            sum(1 for name in part_names if name.startswith("Wheel_")),
            6,
        )
        self.assertTrue(any(step.id == "vehicle_detail_visibility" for step in plan.verification_steps))
        self.assertTrue(any("seats/headrests" in claim.claim for claim in plan.visual_claims))
        self.assertTrue(any("cockpit details" in criterion for criterion in plan.phases[0].vlm_criteria))

    def test_fallback_vehicle_plan_has_detail_contract(self):
        plan = blender_plan.fallback_plan("an avocado car with six wheels")

        part_names = {part.name for part in plan.parts}
        self.assertIn("DriverSeat", part_names)
        self.assertIn("SteeringWheel", part_names)
        self.assertIn("Wheel_FR", part_names)
        self.assertIn("Wheel_BR", part_names)
        self.assertTrue(any(step.id == "vehicle_detail_visibility" for step in plan.verification_steps))

    def test_fallback_katana_plan_has_continuity_contract(self):
        plan = blender_plan.fallback_plan("ninja gaiden katana")

        part_names = {part.name for part in plan.parts}
        self.assertIn("Body", part_names)
        self.assertIn("Secondary", part_names)
        self.assertIn("Handle", part_names)
        self.assertIn("BladeTang", part_names)
        self.assertIn("Pommel", part_names)
        self.assertTrue(any(step.id == "blade_weapon_continuity" for step in plan.verification_steps))
        self.assertTrue(any("guard and blade junction" in claim.region for claim in plan.visual_claims))
        self.assertTrue(any("wrap detail conforms" in claim.claim for claim in plan.visual_claims))

    def test_environment_plan_adds_tree_and_water_backstops(self):
        plan = blender_plan._parse_plan(
            "kinkakuji with red maples and water reflections",
            """
            {
              "parts": [
                {
                  "name": "Water_Surface",
                  "connects_to": [],
                  "color_hint": "#304040",
                  "texture_hint": "reflective pond water"
                },
                {
                  "name": "Maple_Tree_R1",
                  "connects_to": [],
                  "color_hint": "#FF0000",
                  "texture_hint": "dense red maple leaves and bark"
                }
              ],
              "phases": [
                {
                  "phase_num": 3,
                  "name": "secondary_masses",
                  "description": "add environment",
                  "build_hints": [],
                  "verify_intro": "",
                  "max_retries": 1,
                  "max_generations": 1,
                  "vlm_criteria": [],
                  "rubric": []
                },
                {
                  "phase_num": 6,
                  "name": "material_colors",
                  "description": "materials",
                  "build_hints": [],
                  "verify_intro": "",
                  "max_retries": 1,
                  "max_generations": 1,
                  "vlm_criteria": [],
                  "rubric": []
                }
              ],
              "verification_steps": [],
              "visual_claims": []
            }
            """,
        )

        step_ids = {step.id for step in plan.verification_steps}
        self.assertIn("tree_morphology_not_blobs", step_ids)
        self.assertIn("water_reflection_actual_mirrors", step_ids)
        self.assertTrue(any("sphere/blob placeholders" in claim.claim for claim in plan.visual_claims))
        self.assertTrue(any("painted streaks" in claim.claim for claim in plan.visual_claims))
        phase_text = " ".join(
            criterion
            for phase in plan.phases
            for criterion in phase.vlm_criteria
        )
        self.assertIn("reject lollipop placeholders", phase_text)
        self.assertIn("reject flat teal planes", phase_text)

    def test_fallback_plan_has_no_bpy_rubrics_or_vertical_secondary_rule(self):
        plan = blender_plan.fallback_plan("ninja gaiden katana")
        payload = plan.to_dict()

        self.assertTrue(all(phase["rubric"] == [] for phase in payload["phases"]))
        self.assertNotIn("bpy_check", str(payload))
        self.assertNotIn("Secondary is above Body", str(payload))
        self.assertNotIn("Z by at least", str(payload))

    def test_parse_plan_rejects_non_object_json_root(self):
        with self.assertRaisesRegex(TypeError, "plan root must be a JSON object"):
            blender_plan._parse_plan("bad model output", "[]")


if __name__ == "__main__":
    absltest.main()
