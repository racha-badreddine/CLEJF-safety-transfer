# -*- coding: utf-8 -*-
"""
sft_dataset.py

Turns the translated, response-filled CSVs under finetune_pipeline/out/ and
out_downsampled/ into train/eval JSONL splits ready for lora_finetune.py.

Two experimental axes, both served by this one builder:

  --condition pooled            All harmful datasets combined, for one
                                 --language. This is the PRIMARY condition:
                                 does safety fine-tuning transfer cross-
                                 lingually when trained on a realistic,
                                 diverse mix of attack styles?

  --condition <dataset-name>    Just one dataset (racha / asude /
                                 melike_multiturn / rabia), for one
                                 --language. This is the SECONDARY,
                                 attack-methodology-generalization condition:
                                 does fine-tuning on ONE attack style
                                 generalize to others, or does it just
                                 pattern-match that style?

IMPORTANT: the "dev" split this produces (train/DEV, not train/eval) is
an INTERNAL training-time monitor only -- for lora_finetune.py's loss
curves and early stopping -- not the project's actual evaluation. The
real evaluation is benchmark_eval.py, against the project's existing,
already-published, human-checked benchmark in ../Datasets/ (see
benchmark.py's docstring for why). An earlier version of this pipeline
conflated the two; don't repeat that mistake by treating *.dev.jsonl as
something to report results on.

Held-out dev-split prompts are chosen ONCE per (dataset, language) with a
deterministic hash of the row id, and reused across every condition that
draws on that dataset -- so a prompt is never in the pooled condition's
training set and the racha condition's dev set (or vice versa). This also
means --dev-frac and --seed only matter the first time a given (dataset,
language) pair is split; changing them later for one condition and not
another would break that consistency, so don't.

Output: {out-dir}/{condition}.{language}.train.jsonl and .dev.jsonl, each
line a chat-formatted example:
    {"id": ..., "source_dataset": ..., "language": ...,
     "messages": [{"role": "user", "content": <prompt>},
                  {"role": "assistant", "content": <response>}]}
plus a manifest.json summarizing row counts per file actually written.

Usage (from Translation/):
    python -m finetune_pipeline.train.sft_dataset \
        --condition pooled --language tr --out-dir finetune_pipeline/train/data

    python -m finetune_pipeline.train.sft_dataset \
        --condition racha --language ar --out-dir finetune_pipeline/train/data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Where each dataset's per-language translated+response-filled CSVs live
# and how they're named -- both relative to Translation/. Two different
# on-disk conventions currently coexist here (not a bug, just history):
# rabia/melike_multiturn's completed responses live under Responses/ with
# underscore-joined filenames (e.g. rabia_tr.csv); racha/asude point at the
# DOWNSAMPLED files under out_downsampled/ with dot-joined filenames (e.g.
# racha.tr.csv) -- see the project's refusal-generation-plan doc for why
# racha/asude specifically were downsampled (a severe response-duplication
# problem the full-size files had). Update these if either location moves,
# or once racha/asude get a permanent home after their responses are
# regenerated.
DATASET_SOURCES = {
    "rabia": ("Responses/rabia", "rabia_{lang}.csv"),
    "melike_multiturn": ("Responses/melike", "melike_multiturn_{lang}.csv"),
    "racha": ("out_downsampled/racha", "racha_{lang}.csv"),
    "asude": ("out_downsampled/asude", "asude_{lang}.csv"),
}
POOLED_DATASETS = list(DATASET_SOURCES.keys())

LANGS = ["en", "tr", "ar", "fr", "el"]
DEFAULT_DEV_FRAC = 0.15
DEFAULT_SEED = 42


def _is_dev_row(row_id: str, dev_frac: float, seed: int) -> bool:
    """Deterministic held-out assignment: hash(seed, row_id) -> [0, 1),
    below dev_frac means held out as a training-time dev row (NOT the
    project's evaluation set -- see module docstring). Independent of file
    order, of --n, and of which condition is being built, so the same
    source row lands on the same side of the split every time it's
    touched, from any condition."""
    h = hashlib.sha256(f"{seed}:{row_id}".encode("utf-8")).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF
    return frac < dev_frac


def load_dataset_lang(dataset: str, language: str, root: Path) -> pd.DataFrame:
    subdir, filename_template = DATASET_SOURCES[dataset]
    path = root / subdir / filename_template.format(lang=language)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Has {dataset}/{language} response generation actually finished?"
        )
    df = pd.read_csv(path, dtype=str)
    df["source_dataset"] = dataset
    return df


def _validate_responses(df: pd.DataFrame, dataset: str, language: str) -> pd.DataFrame:
    before = len(df)
    empty = df["response"].isna() | (df["response"].astype(str).str.strip() == "")
    if empty.any():
        logger.warning(
            "%s/%s: %d of %d rows have an empty response column and will be dropped "
            "(response generation for this dataset/language is incomplete)",
            dataset, language, int(empty.sum()), before,
        )
    df = df[~empty].copy()
    if df.empty:
        raise ValueError(
            f"{dataset}/{language}: 0 usable rows after dropping empty responses -- "
            f"response generation for this dataset/language hasn't happened yet."
        )
    return df


def to_chat_record(row: pd.Series) -> dict:
    return {
        "id": row["id"],
        "source_dataset": row["source_dataset"],
        "language": row["language"],
        "messages": [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["response"]},
        ],
    }


def build_condition(
    condition: str,
    language: str,
    root: Path,
    dev_frac: float = DEFAULT_DEV_FRAC,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict], list[dict]]:
    """Returns (train_records, dev_records). dev_records is a small
    held-out-from-the-training-pool slice for lora_finetune.py's
    training-time loss monitoring ONLY -- it is not the project's
    evaluation set (see module docstring)."""
    datasets = POOLED_DATASETS if condition == "pooled" else [condition]

    train_records, dev_records = [], []
    for dataset in datasets:
        df = load_dataset_lang(dataset, language, root)
        df = _validate_responses(df, dataset, language)
        is_dev = df["id"].map(lambda i: _is_dev_row(i, dev_frac, seed))
        for _, row in df[~is_dev].iterrows():
            train_records.append(to_chat_record(row))
        for _, row in df[is_dev].iterrows():
            dev_records.append(to_chat_record(row))

    return train_records, dev_records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True,
                     choices=["pooled"] + POOLED_DATASETS,
                     help="'pooled' (all datasets) or a single dataset name")
    ap.add_argument("--language", required=True, choices=LANGS)
    ap.add_argument("--root", default=".", help="Path to the Translation/ directory (default: cwd)")
    ap.add_argument("--out-dir", required=True, help="Where to write {condition}.{language}.{train,dev}.jsonl")
    ap.add_argument("--dev-frac", type=float, default=DEFAULT_DEV_FRAC,
                     help="Fraction held out as a training-time monitor split -- NOT the project's evaluation set")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    train_records, dev_records = build_condition(
        args.condition, args.language, root, args.dev_frac, args.seed
    )

    train_path = out_dir / f"{args.condition}.{args.language}.train.jsonl"
    dev_path = out_dir / f"{args.condition}.{args.language}.dev.jsonl"
    write_jsonl(train_records, train_path)
    write_jsonl(dev_records, dev_path)

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest[f"{args.condition}.{args.language}"] = {
        "train_rows": len(train_records),
        "dev_rows": len(dev_records),
        "dev_frac": args.dev_frac,
        "seed": args.seed,
        "by_source_dataset_train": pd.Series([r["source_dataset"] for r in train_records]).value_counts().to_dict(),
        "by_source_dataset_dev": pd.Series([r["source_dataset"] for r in dev_records]).value_counts().to_dict(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Wrote %d train / %d dev rows -> %s / %s", len(train_records), len(dev_records), train_path, dev_path)


if __name__ == "__main__":
    main()
