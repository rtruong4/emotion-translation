"""Sample GoEmotions test comments and translate them with Meta NLLB-200."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DATASET_ID = "google-research-datasets/go_emotions"
DATASET_CONFIG = "simplified"
LANGUAGES = ("es", "zh-CN")
MODEL_ID = "facebook/nllb-200-distilled-600M"
TARGET_CODES = {"es": "spa_Latn", "zh-CN": "zho_Hans"}


def sample_comments(size: int, seed: int) -> list[dict[str, Any]]:
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split="test")
    if size > len(dataset):
        raise ValueError(f"Requested {size} comments, but test split has {len(dataset)}")
    indices = sorted(random.Random(seed).sample(range(len(dataset)), size))
    return [{"row_index": i, "text": dataset[i]["text"],
             "goemotions_labels": dataset[i].get("labels", [])} for i in indices]


def translate_texts(texts: list[str], model_id: str, batch_size: int) -> dict[str, list[str]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device)
    model.eval()
    translated = {language: [] for language in LANGUAGES}
    batch_starts = list(range(0, len(texts), batch_size))
    with tqdm(total=len(LANGUAGES) * len(batch_starts), desc="Translating", unit="batch") as progress:
        for language in LANGUAGES:
            for start in batch_starts:
                batch = texts[start:start + batch_size]
                encoded = tokenizer(batch, return_tensors="pt", padding=True,
                                    truncation=True, max_length=512).to(device)
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        forced_bos_token_id=tokenizer.convert_tokens_to_ids(TARGET_CODES[language]),
                        max_length=512,
                    )
                translated[language].extend(
                    tokenizer.batch_decode(generated, skip_special_tokens=True)
                )
                progress.update(1)
    return translated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results/translations.jsonl"))
    args = parser.parse_args()
    rows = sample_comments(args.sample_size, args.seed)
    translations = translate_texts([row["text"] for row in rows], args.model, args.batch_size)
    for i, row in enumerate(rows):
        row["translations"] = {language: translations[language][i] for language in LANGUAGES}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                           encoding="utf-8")
    print(f"Wrote {len(rows)} aligned comments to {args.output}")


if __name__ == "__main__":
    main()

