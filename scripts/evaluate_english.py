"""Evaluate English emotion predictions against GoEmotions gold labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


GO_EMOTIONS_LABELS = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
)


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gold = [{GO_EMOTIONS_LABELS[index] for index in row["goemotions_labels"]}
            for row in rows]
    predicted = [set(row["labels"]["en"]) for row in rows]
    true_positive = false_positive = false_negative = 0
    per_label_f1 = []
    for label in GO_EMOTIONS_LABELS:
        tp = sum(label in actual and label in guess for actual, guess in zip(gold, predicted))
        fp = sum(label not in actual and label in guess for actual, guess in zip(gold, predicted))
        fn = sum(label in actual and label not in guess for actual, guess in zip(gold, predicted))
        true_positive += tp
        false_positive += fp
        false_negative += fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_label_f1.append(2 * precision * recall / (precision + recall)
                            if precision + recall else 0.0)

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "n": len(rows),
        "mean_jaccard": sum(jaccard(actual, guess) for actual, guess in zip(gold, predicted)) / len(rows),
        "exact_label_set_agreement": sum(actual == guess for actual, guess in zip(gold, predicted)) / len(rows),
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "macro_f1": sum(per_label_f1) / len(per_label_f1),
        "gold_empty_count": sum(not labels for labels in gold),
        "predicted_empty_count": sum(not labels for labels in predicted),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/predictions_meta.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/english_metrics.json"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()]
    metrics = evaluate(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

