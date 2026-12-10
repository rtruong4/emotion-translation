# Emotion translation consistency

This repository contains a small experiment for the question: how consistent
are a multilingual model's emotion-classification predictions when English
texts are translated into other languages?

## Implementation

The workflow is split into two scripts:

1. `scripts/translate_comments.py` samples the data and performs only the
   local Meta NLLB-200 translations. It writes aligned records to
   `results/translations.jsonl`.
2. `scripts/clean_translations.py` removes only documented, obvious machine
   translation decoding failures. The current cleaned files contain 391
   records with identical sample indices.
3. `scripts/run_experiment.py` reads that file, runs classification, and writes
   predictions and metrics.

Together, they implement the proposed methodology:

- It loads the official GoEmotions `test` split and samples 400 rows with a
  fixed seed (271 by default).
- It translates each English comment to Spanish (`es`) and Simplified Chinese
  (`zh-CN`) with `facebook/nllb-200-distilled-600M`, using the NLLB language
  codes `spa_Latn` and `zho_Hans`.
- It keeps the GoEmotions row index through both stages.
- It runs `Horizon-Labs/multilingual-emotions-base` on all three languages,
  loads that model's published `thresholds.json`, and applies the same
  per-label thresholds in every language.
- It reports mean Jaccard similarity, exact label-set agreement, and the count
  and rate of cases where both predicted sets are empty. Empty-vs-empty is
  defined as Jaccard 1.0.
- It classifies all English texts first, then classifies their aligned Spanish
  and Chinese translations. Spanish and Chinese predictions are compared only
  with the corresponding English prediction sets—not with the dataset labels.
- It saves up to 15 disagreement examples for qualitative inspection in
  `results/summary_meta.json` and `results/summary_opus_mt.json`.

The metrics describe prediction consistency only. They do not establish that
the translation preserves the author's emotion or that any predicted label is
correct.

## Running it

Install dependencies in a virtual environment:

```text
pip install -r requirements.txt
python scripts/translate_comments.py
python scripts/clean_translations.py
python scripts/run_experiment.py
python scripts/evaluate_english.py
```

To generate an alternative translation file with OPUS-MT, use the same
cleaned English sample and run:

```text
python scripts/translate_comments_opus_mt.py
python scripts/run_experiment.py
```

This uses `Helsinki-NLP/opus-mt-en-es` and
`Helsinki-NLP/opus-mt-en-zh` (with the `cmn_Hans` target token for Chinese).
`run_experiment.py` evaluates both translation files in one run and writes
`predictions_meta.jsonl`/`summary_meta.json` and
`predictions_opus_mt.jsonl`/`summary_opus_mt.json` separately.

Useful options include `--sample-size`, `--seed`, `--model`, `--batch-size`,
`--output`, `--meta-input`, `--opus-input`, and `--output-dir`. The translation
stage can be run once and the experiment stage rerun with different model settings. Translation
and model outputs can be large and may require substantial local memory or
compute; generated `data/`, `results/`, and JSON artifacts are ignored by git.
The translation script displays a console progress bar covering both target
languages.

The cleanup step removes row indices 473, 529, 794, 1029, 2318, 2585, 2999,
3955, and 5386 from both translation files because at least one method produced
output dominated by repeated punctuation or repeated characters. Other
imperfect translations are retained so the consistency analysis is not
manually filtered for translation quality.

`evaluate_english.py` is a separate English-only baseline. It compares the
English prediction sets in `results/predictions_meta.jsonl` with the original
GoEmotions labels and writes `results/english_metrics.json`. Its results are
not used in the Spanish/Chinese consistency metrics.

The published result files are `results/summary_meta.json`,
`results/summary_opus_mt.json`, and `results/english_metrics.json`. Raw JSONL
translations and predictions remain local and are excluded from Git.

## Differences and limitations

The repository started with no implementation, data, dependency file, or
credentials, so the pipeline is new rather than a correction to an existing
experiment. The code uses the dataset row index as the stable identifier
because the downloaded test records do not need a newly generated ID. It does
not fine-tune the classifier, evaluate classification accuracy, or perform
statistical significance testing. NLLB-200 is a research translation model
with a CC-BY-NC license; check that license is appropriate for the class
project. The translation script truncates inputs and generated outputs at 512
tokens, consistent with the model card's stated input limitation.
