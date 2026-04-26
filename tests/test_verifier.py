import json
import tempfile
from pathlib import Path

from absl.testing import absltest

from blender_vision_critic.verifier import (
    aggregate_verification_runs,
    verification_score,
)


class VerifierTest(absltest.TestCase):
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


if __name__ == "__main__":
    absltest.main()
