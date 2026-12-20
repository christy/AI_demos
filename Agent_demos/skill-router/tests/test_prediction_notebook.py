import contextlib
import io
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/3-routing-judge-prediction.ipynb"


class PredictionNotebookTests(unittest.TestCase):
    def test_synthetic_evaluation_with_mocked_model_and_plot(self):
        labels = [
            "books_health",
            "risk_money_review",
            "payroll_tax_setup",
            "books_health",
            "crm_customers",
        ]
        replies = [
            types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=label))]
            )
            for label in labels
        ]
        create = mock.Mock(side_effect=replies)
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
        )
        openai_module = types.ModuleType("openai")
        openai_module.OpenAI = mock.Mock(return_value=client)
        pyplot = mock.MagicMock()
        matplotlib_module = types.ModuleType("matplotlib")
        matplotlib_module.pyplot = pyplot
        seaborn = mock.MagicMock()
        modules = {
            "openai": openai_module,
            "matplotlib": matplotlib_module,
            "matplotlib.pyplot": pyplot,
            "seaborn": seaborn,
        }
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        scope = {"__name__": "__main__"}

        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL": "test-model"}),
            mock.patch.object(sys, "path", sys.path.copy()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)

        self.assertEqual(create.call_count, 5)
        self.assertEqual(create.call_args_list[0].kwargs["model"], "test-model")
        self.assertIn("Candidate skills:", create.call_args_list[0].kwargs["messages"][0]["content"])
        self.assertEqual(scope["score_predictions"](scope["results"], "llm")["accuracy"], 1.0)
        self.assertEqual(len(scope["results"]), 4)
        seaborn.heatmap.assert_called_once()
        self.assertEqual(
            seaborn.heatmap.call_args.args[0],
            scope["score_predictions"](scope["results"], "llm")["confusion_matrix"],
        )

        mixed = [
            {"expected": "a", "llm": "a"},
            {"expected": "a", "llm": "b"},
            {"expected": "b", "llm": "b"},
        ]
        scores = scope["score_predictions"](mixed, "llm")
        self.assertEqual(scores["labels"], ["a", "b"])
        self.assertEqual(scores["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertAlmostEqual(scores["accuracy"], 2 / 3)
        self.assertAlmostEqual(scores["weighted_precision"], 5 / 6)
        self.assertAlmostEqual(scores["weighted_recall"], 2 / 3)
        self.assertAlmostEqual(scores["weighted_f1"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
