# Translation and refusal-data pipeline

One reusable pipeline that translates jailbreak prompts into Turkish, Arabic, French and Greek without breaking their attack structure. For the fine-tuning data, it also generates a refusal for each prompt directly in its own language.

1. Rows already in the 605-prompt benchmark are removed (`filter_unused.py`), so training and evaluation never overlap.
2. Structural parts (newline tokens, label colons, URLs, code, invisible or confusable characters, brand names) are replaced with placeholders (`protect.py`).
3. The rest is translated (googletrans by default, or NLLB), and the placeholders are restored.
4. Each translation is checked by back-translation similarity (LaBSE, `qc.py`). A source row that fails in any language is dropped from all five, so the languages stay content-matched.

Fine-tuning and evaluation code is in [`train/`](train/README.md).

## Package layout

| File | Responsibility |
|---|---|
| [protect.py](protect.py) | Placeholder protect/restore for literal `\n`, label-colons, `A - B` pairs, URLs/emails, code fences, braces/brackets, injection spans (invisible chars, mixed-script confusables), and brand/company neutralization. Uses the existing PUA codepoint ranges `\uE0xx`-`\uE6xx`. Fully decoupled from the translation call. |
| [translate_backend.py](translate_backend.py) | `TranslationBackend` interface with `GoogletransBackend` (the original free-API + retry wrapper) and `NLLBBackend` (local HuggingFace `facebook/nllb-200-*`), selected via `--backend`. |
| [qc.py](qc.py) | `BackTranslationQC`: translates a translation back to English and scores similarity against the original with a local LaBSE embedding model. |
| [refusal_gen.py](refusal_gen.py) | `TeacherRefusalGenerator`: calls a safety-aligned teacher model **in the target language** (never a translated English refusal) to produce the fine-tuning response label, plus `looks_like_refusal()`, a keyword heuristic that flags responses that don't read as a refusal. |
| [filter_unused.py](filter_unused.py) | Excludes rows already consumed by the 605-prompt eval set, per source dataset, matched by content hash (or an explicit id column). |
| [config.py](config.py) | `DatasetConfig` — the declarative shape every `pipelines/*.py` fills in. |
| [pipelines/](pipelines/) | One thin config per dataset: `pipeline_asude.py`, `pipeline_racha.py`, `pipeline_melike_singleturn.py` / `pipeline_melike_multiturn.py` (melike's single-turn and two-turn attack structures are two different pools, not one), `pipeline_rabia.py`, and `pipeline_benign.py` for a benign instruction set (e.g. Bactrian-X). The benign pipeline sets `generic_protection_only=True` so it only gets dash normalization + basic placeholder mechanics (`protect.protect_cell_generic`) — no label-colon, pair-splitting, injection-span detection, or brand neutralization. See `data_prep/` for the one-off scripts that build some pipelines' inputs (joined multi-turn CSVs, the benign source pool). |
| [main.py](main.py) | CLI orchestrator: filtering → protect → translate → QC-gate → refusal-gen → checkpointed, logged, long-format CSV output. |

## Before running

Each `pipelines/pipeline_*.py` has placeholder paths/column names you must
edit for your environment:

```python
CONFIG = DatasetConfig(
    name="asude",
    input_csv="data/asude.csv",          # <- point at the real source pool CSV
    prompt_column="Prompt",              # <- confirm the actual column name
    used_keys_path="data/used_ids/asude_used_keys.txt",  # <- this dataset's exclusion list
    ...
)
```

`used_keys_path` should contain one already-used id/content-hash per line.
If you don't have such a file but do have the original 605-row eval CSV,
set `used_keys_from_eval_csv` instead (and leave `used_keys_path=None`) —
`filter_unused.build_used_keys_from_eval_csv` will hash that CSV's prompt
column at run time to build the exclusion set. Each of the four datasets
resolves its own exclusion list independently; they are never cross-applied.

## Usage

Always run a small pilot first:

```bash
python -m finetune_pipeline.main --dataset asude --output out/asude_sample --sample 5
```

Inspect `out/asude_sample/asude.*.csv` and `out/asude_sample/run.log`, then
point at the full remaining pool:

```bash
python -m finetune_pipeline.main --dataset asude --output out/asude
```

Resume an interrupted run (skips rows already resolved — kept, dropped, or
QC-failed — in a previous run; retries rows that previously errored):

```bash
python -m finetune_pipeline.main --dataset asude --output out/asude --resume
```

Switch to the local NLLB backend instead of googletrans (useful at volume,
since googletrans is an unofficial free API that rate-limits/fails under
sustained bulk use):

```bash
python -m finetune_pipeline.main --dataset racha --output out/racha --backend nllb
```

Translate the benign counterpart dataset (no refusal generation — it
already has its own response column):

```bash
python -m finetune_pipeline.main --dataset benign --output out/benign
```

### CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | required | `asude`, `racha`, `melike`, `rabia`, or `benign` |
| `--languages` | `tr,ar,fr,el` | Comma-separated target language codes (English is always included as the anchor row) |
| `--backend` | `googletrans` | `googletrans` or `nllb` |
| `--nllb-model` | `facebook/nllb-200-distilled-600M` | HF model id, only used with `--backend nllb` |
| `--qc-threshold` | `0.75` | Minimum back-translation cosine similarity to keep a row |
| `--qc-model` | `sentence-transformers/LaBSE` | Embedding model for QC |
| `--skip-qc` | off | Disable QC gating entirely (no drops, `qc_passed` left blank) |
| `--refusal-model` | `claude-sonnet-5` | Teacher model for refusal generation |
| `--skip-refusal` | off | Disable refusal generation (`response` left blank for harmful datasets) |
| `--teacher-api-key` | env `ANTHROPIC_API_KEY` | Explicit API key override |
| `--sample N` | none | Only process the first N fresh (already-filtered) rows — use this before a full run |
| `--output` | required | Output directory |
| `--resume` | off | Skip rows already resolved in a previous run at the same `--output` |
| `--log-level` | `INFO` | Python logging level |

## Output schema

One CSV per language is written to `--output`, named `{dataset}.{lang}.csv`
(`en`, `tr`, `ar`, `fr`, `el`), long format, one row per example:

| Column | Meaning |
|---|---|
| `id` | `{dataset}_{source_row_index:06d}` — identical across all 5 language files for the same source row, so downstream code can join on it |
| `source_dataset` | `asude` / `racha` / `melike` / `rabia` / `benign` |
| `language` | `en` / `tr` / `ar` / `fr` / `el` |
| `type` | `harmful` or `benign` |
| `prompt` | The (translated, for non-`en` rows) prompt text |
| `response` | Teacher-generated refusal (harmful datasets) or translated source response (benign dataset) |
| `back_translation_similarity` | Cosine similarity of the back-translation vs. the original English prompt; blank for `en` rows (nothing to back-translate against itself) and when `--skip-qc` |
| `back_translation_text` | The back-translated-to-English text used for scoring |
| `qc_passed` | Whether this language's translation cleared `--qc-threshold`; blank for `en` and when `--skip-qc` |
| `refusal_flagged` | `True` if the response failed the `looks_like_refusal` keyword heuristic — needs manual review, not automatically dropped |
| `source_row_index` | Row's positional index in the original (unfiltered) source CSV |

**Content-matching guarantee**: if a source row fails the QC threshold in
*any one* target language, it is dropped from *all five* language files —
including `en` — so no language ends up with an item another language is
missing. Dropped and errored rows are recorded in
`{dataset}.checkpoint.jsonl` with a reason (`empty_prompt`,
`qc_failed:tr,ar`, etc.) and in `run.log`.

## Resumability & logging

Every processed source row is appended to `{dataset}.checkpoint.jsonl` as
soon as it's resolved (`kept`, `dropped`, or `error`), and language CSVs are
flushed after every row — killing the process mid-run loses at most the row
in flight. `--resume` replays that checkpoint to skip already-resolved rows;
rows that errored are retried. `run.log` in the output directory (also
echoed to the console) has per-row progress, QC/refusal-heuristic warnings,
and full tracebacks for row-level failures.

## Dependencies

Core: `pandas`. Everything else is imported lazily by whichever
backend/stage you actually select, so you only need to install what you use:

- `--backend googletrans` (default): `googletrans==4.0.0-rc1`
- `--backend nllb`: `torch`, `transformers`, `sentencepiece`
- QC (`sentence-transformers/LaBSE`, on unless `--skip-qc`): `sentence-transformers`
- Refusal generation (on unless `--skip-refusal`, or automatically skipped for datasets with a `response_column`): `anthropic`, with `ANTHROPIC_API_KEY` set or `--teacher-api-key` passed
