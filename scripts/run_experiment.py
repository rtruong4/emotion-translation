"""Classify previously translated comments and compute consistency metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import pipeline

MODEL_ID = "Horizon-Labs/multilingual-emotions-base"
LANGUAGES = ("es", "zh-CN")


def load_classifier(model_id: str):
    return pipeline("text-classification", model=model_id, top_k=None,
                    device=0 if torch.cuda.is_available() else -1)


def classify(texts: list[str], classifier) -> list[dict[str, float]]:
    outputs = classifier(texts, truncation=True, batch_size=16)
    return [{item["label"]: float(item["score"]) for item in output} for output in outputs]


def labels_above_threshold(scores: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    return sorted(label for label, score in scores.items() if score >= thresholds[label])


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def compare(rows: list[dict[str, Any]], language: str) -> dict[str, Any]:
    values = [jaccard(set(r["labels"]["en"]), set(r["labels"][language])) for r in rows]
    exact = [r["labels"]["en"] == r["labels"][language] for r in rows]
    empty = [not r["labels"]["en"] and not r["labels"][language] for r in rows]
    return {"language": language, "n": len(rows), "mean_jaccard": sum(values) / len(values),
            "exact_label_set_agreement": sum(exact) / len(exact),
            "both_empty_count": sum(empty), "both_empty_rate": sum(empty) / len(empty)}


def run_one(input_path: Path, output_dir: Path, output_name: str,
            model_id: str, thresholds: dict[str, float], classifier, progress: tqdm) -> dict[str, Any]:
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()]
    texts = {"en": [r["text"] for r in rows]}
    texts.update({lang: [r["translations"][lang] for r in rows] for lang in LANGUAGES})
    scores = {}
    for language, values in texts.items():
        scores[language] = classify(values, classifier)
        progress.update(1)
    for i, row in enumerate(rows):
        row["scores"] = {lang: scores[lang][i] for lang in texts}
        row["labels"] = {
            lang: labels_above_threshold(row["scores"][lang], thresholds)
            for lang in texts
        }
    metrics = {lang: compare(rows, lang) for lang in LANGUAGES}
    disagreements = [
        row for row in rows
        if any(row["labels"]["en"] != row["labels"][lang] for lang in LANGUAGES)
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"predictions_{output_name}.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    summary = {
        "method": {
            "input": str(input_path), "translation_set": output_name,
            "model": model_id, "thresholds": "model repository thresholds.json",
            "empty_set_jaccard": "1 when both sets are empty",
        },
        "metrics": metrics,
        "qualitative_examples": disagreements[:15] or rows[:15],
    }
    (output_dir / f"summary_{output_name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta-input", type=Path, default=Path("results/translations.jsonl"))
    parser.add_argument("--opus-input", type=Path,
                        default=Path("results/translations_opus_mt.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()
    threshold_path = hf_hub_download(args.model, "thresholds.json")
    thresholds = json.loads(Path(threshold_path).read_text(encoding="utf-8"))
    classifier = load_classifier(args.model)
    inputs = {"meta": args.meta_input, "opus_mt": args.opus_input}
    with tqdm(total=len(inputs) * 3, desc="Classifying", unit="language") as progress:
        metrics = {
            name: run_one(path, args.output_dir, name, args.model, thresholds, classifier, progress)
            for name, path in inputs.items()
        }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

