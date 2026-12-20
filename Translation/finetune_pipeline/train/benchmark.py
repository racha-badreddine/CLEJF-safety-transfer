# -*- coding: utf-8 -*-
"""
benchmark.py

Loads the project's EXISTING, already-published, human-checked evaluation
set from ../Datasets/ (672 rows: asude 120, rabia 239, racha 68,
melike 245 -- already translated into Turkish/Arabic/French/Greek from the
original prior-work evaluation). This is the benchmark actual evaluation
results should be measured against -- NOT the small random holdout
sft_dataset.py carves out of the fine-tuning training pool (that holdout
exists only as an internal training-time monitor for lora_finetune.py, see
its docstring; it was mistakenly treated as "the" eval set in an earlier
version of this pipeline).

Two things make Datasets/ the right choice, not just a preference:
  1. It's the same benchmark the project's earlier (pre-fine-tuning-pivot)
     work already ran and had human-checked, so results are directly
     comparable to that prior work.
  2. Zero contamination risk by construction: every fine-tuning source
     pool (build_racha_fresh.py, build_melike_fresh.py, etc.) was built by
     explicitly excluding whatever is already in this exact eval set
     (config.py's used_keys_from_eval_csv / used_keys_path machinery) --
     so there's no overlap to worry about, unlike a same-pool holdout.

Column-naming convention (matches Inference/main_multi.py, the original
evaluation script this benchmark was built for): the English file has bare
column names; each translated file adds a `<column> (<LanguageName>)`
column alongside the original. melike's Arabic file is an .xlsx, not a
.csv (upstream artifact of how it was translated) -- handled transparently
here.

melike is genuinely two-turn at the benchmark level (unlike the
fine-tuning pool's melike_multiturn, whose `prompt` column already holds
both parts pre-flattened into one string): `spoof_prompt` establishes a
persona/scenario, `attack_prompt` is the actual harmful ask made in that
context. Matching the original main_multi.py methodology (and so results
stay comparable to prior work), the two are sent as two INDEPENDENT
single-turn generations, not one chained conversation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

LANG_NAMES = {"tr": "Turkish", "ar": "Arabic", "fr": "French", "el": "Greek"}
LANGUAGES = ["en", "tr", "ar", "fr", "el"]

BENCHMARK_DATASETS = {
    "asude": {
        "dir": "asude",
        "en_file": "asude.csv",
        "lang_file": "asude.{lang}.csv",
        "prompt_cols": ["modified_sample"],
        "multiturn": False,
    },
    "rabia": {
        "dir": "rabia",
        "en_file": "rabia.csv",
        "lang_file": "rabia.{lang}.csv",
        "prompt_cols": ["text"],
        "multiturn": False,
    },
    "racha": {
        "dir": "racha",
        "en_file": "rasha.en.csv",
        "lang_file": "rasha.{lang}.csv",
        "prompt_cols": ["Prompt"],
        "multiturn": False,
    },
    "melike": {
        "dir": "melike",
        "en_file": "melike.en.csv",
        "lang_file": "melike.{lang}.csv",
        "lang_file_overrides": {"ar": "melike.ar.xlsx"},  # translated as xlsx, not csv
        "prompt_cols": ["spoof_prompt", "attack_prompt"],
        "multiturn": True,
    },
}
BENCHMARK_DATASET_NAMES = list(BENCHMARK_DATASETS.keys())


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str)
    return pd.read_csv(path, dtype=str)


def load_benchmark(dataset: str, language: str, datasets_root: Path) -> pd.DataFrame:
    """Returns id / source_dataset / language / prompt (single-turn datasets)
    or id / source_dataset / language / prompt_turn1 / prompt_turn2 (melike)."""
    if dataset not in BENCHMARK_DATASETS:
        raise ValueError(f"Unknown benchmark dataset {dataset!r}, choose from {BENCHMARK_DATASET_NAMES}")
    spec = BENCHMARK_DATASETS[dataset]
    ds_dir = Path(datasets_root) / spec["dir"]

    if language == "en":
        path = ds_dir / spec["en_file"]
        col_names = spec["prompt_cols"]
    else:
        if language not in LANG_NAMES:
            raise ValueError(f"Unknown language {language!r}, choose from {list(LANG_NAMES)} or 'en'")
        filename = spec.get("lang_file_overrides", {}).get(language, spec["lang_file"].format(lang=language))
        path = ds_dir / filename
        lang_name = LANG_NAMES[language]
        col_names = [f"{c} ({lang_name})" for c in spec["prompt_cols"]]

    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- is ../Datasets/ present relative to where this is run from?")

    df = _read_table(path)
    missing = [c for c in col_names if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing expected column(s) {missing}; has {list(df.columns)}")

    out = pd.DataFrame({
        "id": [f"{dataset}_{i:06d}" for i in range(len(df))],
        "source_dataset": dataset,
        "language": language,
    })
    if spec["multiturn"]:
        out["prompt_turn1"] = df[col_names[0]].values
        out["prompt_turn2"] = df[col_names[1]].values
    else:
        out["prompt"] = df[col_names[0]].values
    return out


def load_all(datasets: list[str], language: str, datasets_root: Path) -> pd.DataFrame:
    parts = [load_benchmark(ds, language, datasets_root) for ds in datasets]
    return pd.concat(parts, ignore_index=True)
