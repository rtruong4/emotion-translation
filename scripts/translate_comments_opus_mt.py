"""Translate the existing English sample with Helsinki-NLP OPUS-MT models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer


MODELS = {
    "es": ("Helsinki-NLP/opus-mt-en-es", None),
    "zh-CN": ("Helsinki-NLP/opus-mt-en-zh", ">>cmn_Hans<<"),
}


def translate(texts: list[str], model_id: str, target_prefix: str | None,
              batch_size: int, progress: tqdm) -> list[str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = MarianTokenizer.from_pretrained(model_id)
    model = MarianMTModel.from_pretrained(model_id).to(device)
    model.eval()
    outputs = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        if target_prefix:
            batch = [f"{target_prefix} {text}" for text in batch]
        encoded = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            generated = model.generate(**encoded, max_length=512)
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        progress.update(1)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/translations.jsonl"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/translations_opus_mt.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = [
        json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()
    ]
    texts = [row["text"] for row in rows]
    batches = (len(texts) + args.batch_size - 1) // args.batch_size
    with tqdm(total=len(MODELS) * batches, desc="OPUS-MT translating", unit="batch") as progress:
        translations = {
            language: translate(texts, model_id, prefix, args.batch_size, progress)
            for language, (model_id, prefix) in MODELS.items()
        }

    for index, row in enumerate(rows):
        row["translations"] = {
            language: translations[language][index] for language in MODELS
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} OPUS-MT translations to {args.output}")


if __name__ == "__main__":
    main()

