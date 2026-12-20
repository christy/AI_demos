import tempfile
import unittest
from pathlib import Path

from skill_router import build_prompt, evaluate, load_rows, predict, validate_skill_response


class SkillRouterTests(unittest.TestCase):
    def setUp(self):
        self.examples = [
            {
                "first_message_preview": "Find uncategorized expenses",
                "context_before_skill_text": "user: Find uncategorized expenses",
                "first_invoked_skill": "books_health",
            },
            {
                "first_message_preview": "Add a new customer record",
                "context_before_skill_text": "user: Add a new customer record",
                "first_invoked_skill": "crm_customers",
            },
        ]

    def test_predict_selects_the_closest_synthetic_example(self):
        self.assertEqual(predict("Find expenses without a category", self.examples), "books_health")

    def test_prompt_contains_candidate_descriptions_and_query(self):
        prompt = build_prompt(
            "Add a customer",
            self.examples,
            {"crm_customers": "Create or update a customer record."},
            example_limit=1,
        )
        self.assertIn("crm_customers: Create or update a customer record.", prompt)
        self.assertIn("Add a customer", prompt)
        self.assertNotIn("Selected skill: crm_customers", prompt)

    def test_evaluate_returns_accuracy_and_predictions(self):
        result = evaluate(self.examples, [self.examples[0]])
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["accuracy"], 1.0)

    def test_load_rows_rejects_missing_required_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.csv"
            path.write_text("first_message_preview\nhello\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_rows(path)

    def test_validate_skill_response_accepts_only_registry_names(self):
        registry = {"books_health": "Review books."}
        self.assertEqual(validate_skill_response(" books_health\n", registry), "books_health")
        for response in ("unknown_skill", "", None):
            with self.subTest(response=response), self.assertRaises(ValueError):
                validate_skill_response(response, registry)


if __name__ == "__main__":
    unittest.main()
