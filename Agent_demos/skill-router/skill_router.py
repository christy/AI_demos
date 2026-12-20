"""Small, dependency-free skill-routing baseline for the public demo."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {
    "first_message_preview",
    "context_before_skill_text",
    "first_invoked_skill",
}


def load_rows(path: str | Path) -> list[dict[str, str]]:
    """Load a routing CSV and reject incomplete or unlabeled rows."""
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        rows = list(reader)

    for row_number, row in enumerate(rows, start=2):
        if not row["first_invoked_skill"].strip():
            raise ValueError(f"{path} row {row_number} has no skill label")
        if not (row["context_before_skill_text"] or row["first_message_preview"]).strip():
            raise ValueError(f"{path} row {row_number} has no conversation text")
    return rows


def load_registry(path: str | Path) -> dict[str, str]:
    """Return skill names and descriptions from the public registry snapshot."""
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    skills = registry.get("skills")
    if not isinstance(skills, list):
        raise ValueError(f"{path} must contain a 'skills' list")

    descriptions: dict[str, str] = {}
    for item in skills:
        if not isinstance(item, dict):
            raise ValueError(f"{path} contains a malformed skill entry")
        name, description = item.get("name"), item.get("short_description")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path} contains a skill without a name")
        if not isinstance(description, str):
            raise ValueError(f"{path} has no description for skill {name!r}")
        descriptions[name] = description
    return descriptions


def validate_skill_response(response: str | None, descriptions: dict[str, str]) -> str:
    """Validate a model response against the registry without changing the label."""
    if response is None or not response.strip():
        raise ValueError("The model returned an empty skill response")
    skill = response.strip()
    if skill not in descriptions:
        raise ValueError(f"The model returned an unknown skill: {skill!r}")
    return skill


def _text(row: dict[str, str]) -> str:
    return (row.get("context_before_skill_text") or row["first_message_preview"]).strip()


def _similarity(left: str, right: str) -> float:
    left_words = set(re.findall(r"[a-z0-9]+", left.lower()))
    right_words = set(re.findall(r"[a-z0-9]+", right.lower()))
    overlap = len(left_words & right_words) / len(left_words | right_words) if left_words | right_words else 0
    return (overlap + SequenceMatcher(None, left.lower(), right.lower()).ratio()) / 2


def predict(query: str, examples: list[dict[str, str]], neighbors: int = 3) -> str:
    """Predict a skill by voting over the most similar labeled examples."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if not examples:
        raise ValueError("at least one labeled example is required")
    if neighbors < 1:
        raise ValueError("neighbors must be positive")

    ranked = sorted(
        examples,
        key=lambda row: _similarity(query, _text(row)),
        reverse=True,
    )[:neighbors]
    votes = Counter(row["first_invoked_skill"] for row in ranked)
    class_scores = {
        skill: max(_similarity(query, _text(row)) for row in ranked if row["first_invoked_skill"] == skill)
        for skill in votes
    }
    return max(votes, key=lambda skill: (votes[skill], class_scores[skill], skill))


def build_prompt(
    query: str,
    examples: list[dict[str, str]],
    descriptions: dict[str, str],
    example_limit: int = 3,
) -> str:
    """Build a transparent few-shot prompt without making a model request."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if example_limit < 0:
        raise ValueError("example_limit must not be negative")

    candidate_lines = "\n".join(
        f"- {name}: {description}" if description else f"- {name}"
        for name, description in sorted(descriptions.items())
    )
    example_lines = []
    for row in examples[:example_limit]:
        example_lines.append(
            f"Conversation: {_text(row)}\nSelected skill: {row['first_invoked_skill']}"
        )
    examples_text = "\n\n".join(example_lines) or "(no examples)"
    return (
        "Choose the single best skill for the conversation. "
        "Return only its exact name.\n\n"
        f"Candidate skills:\n{candidate_lines}\n\n"
        f"Examples:\n{examples_text}\n\n"
        f"Conversation:\n{query}\n\nSelected skill:"
    )


def evaluate(
    examples: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    neighbors: int = 3,
) -> dict[str, Any]:
    """Return predictions and simple accuracy metrics for labeled test rows."""
    if not test_rows:
        raise ValueError("at least one test row is required")
    predictions = [
        predict(_text(row), examples, neighbors)
        for row in test_rows
    ]
    correct = sum(
        prediction == row["first_invoked_skill"]
        for prediction, row in zip(predictions, test_rows)
    )
    return {
        "total": len(test_rows),
        "correct": correct,
        "accuracy": correct / len(test_rows),
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/df_train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/df_test.csv"))
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()

    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    if args.show_prompt:
        registry_path = Path("notebooks/skills_manifest_v1.json")
        descriptions = load_registry(registry_path)
        print(build_prompt(_text(test_rows[0]), train_rows, descriptions))
        return

    result = evaluate(train_rows, test_rows)
    print(f"Accuracy: {result['correct']}/{result['total']} ({result['accuracy']:.1%})")
    for row, prediction in zip(test_rows, result["predictions"]):
        print(f"expected={row['first_invoked_skill']} predicted={prediction}")


if __name__ == "__main__":
    main()
