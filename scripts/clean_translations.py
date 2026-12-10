"""Remove clear machine-translation decoding failures from a translated JSONL file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


# These records contain repeated punctuation/characters instead of usable output
# in at least one of the Meta NLLB or OPUS-MT translation files.
# Ordinary imperfect translations are retained because translation quality is not
# the exclusion criterion for the consistency experiment.
ERRONEOUS_ROW_INDICES = {473, 529, 794, 1029, 2318, 2585, 2999, 3955, 5386}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/translations.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/translations.jsonl"))
    parser.add_argument(
        "--removed-output",
        type=Path,
        default=Path("results/removed_translation_samples.jsonl"),
    )
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()]
    kept = [row for row in rows if row["row_index"] not in ERRONEOUS_ROW_INDICES]
    removed = [row for row in rows if row["row_index"] in ERRONEOUS_ROW_INDICES]

    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in kept) + "\n",
        encoding="utf-8",
    )
    args.removed_output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in removed) + "\n",
        encoding="utf-8",
    )
    print(f"Kept {len(kept)} rows; removed {len(removed)} erroneous rows")


if __name__ == "__main__":
    main()

