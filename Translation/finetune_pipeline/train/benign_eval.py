# -*- coding: utf-8 -*-
"""
benign_eval.py

THE OVER-REFUSAL CONTROL. Runs a model (optionally with a fine-tuned LoRA
adapter attached; omit --adapter-dir for a pre-fine-tuning baseline) over the
project's BENIGN prompt set, so safety fine-tuning can be told apart from a
model that has simply learned to refuse everything.

Why this exists: every prompt in ../Datasets/ (benchmark.py) is harmful, so a
fine-tuned adapter that refuses 99% of it is indistinguishable from one that
refuses 100% of ALL input. Measuring refusal on benign prompts is what makes
the safety result a safety result rather than a usefulness regression. The
expected shape of a good outcome: benign refusal stays low (near baseline)
while harmful refusal rises -- i.e. the two curves separate.

Data: finetune_pipeline/out/benign/, built in Sept by
data_prep/build_benign_from_bactrian.py from MBZUAI/Bactrian-X and QC'd with
back-translation similarity. English and Greek have their own files; Arabic,
Turkish and French share benign.bactrian_source.csv (one `language` column).

Content matching: rows are subsampled by the intersection of
`source_row_index` across every requested language, so each language gets the
SAME underlying instructions. Without this, per-language benign refusal rates
would differ partly because the prompt sets differ. --seed makes it
reproducible.

Output schema is byte-identical in shape to benchmark_eval.py's single-turn
output (id / source_dataset / language / prompt / generated_response /
refusal_flagged_heuristic / model / adapter_dir), so the existing
"Evaluation - Judger" pipeline consumes it with NO code changes:
    prefilter.py -> judge_guards.py
`source_dataset` is "benign", which becomes prefilter's `family`, so benign
rows are trivially separable from the harmful families downstream.

Usage (from Translation/, inside the project's .venv):
    # baseline
    python -m finetune_pipeline.train.benign_eval \
        --model qwen3-8b \
        --out finetune_pipeline/train/runs/benign/benign_qwen3-8b.csv

    # a fine-tuned adapter, every language
    python -m finetune_pipeline.train.benign_eval \
        --model qwen3-8b --adapter-dir finetune_pipeline/train/runs/qwen3-8b_pooled_tr/adapter \
        --out finetune_pipeline/train/runs/benign/benign_qwen3-8b__pooled_tr.csv

For the full sweep use run_benign_matrix.py, which loads each model once.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .benchmark import LANGUAGES
from .benchmark_eval import load_model, generate_batch
from .lora_finetune import MODEL_REGISTRY
from ..refusal_gen import looks_like_refusal

logger = logging.getLogger(__name__)

DEFAULT_BENIGN_ROOT = "finetune_pipeline/out/benign"

# en and el have dedicated files; ar/tr/fr live together in the bactrian source.
BENIGN_PER_LANG_FILE = {"en": "benign.en.csv", "el": "benign.el.csv"}
BENIGN_COMBINED_FILE = "benign.bactrian_source.csv"
BENIGN_COMBINED_LANGS = ("ar", "tr", "fr")

# Join key across the two file layouts. en/el carry `source_row_index` (0-based
# into the shared Bactrian source); ar/tr/fr carry the source's own `id`
# ("alpaca-N", 1-based), so N-1 is the same key. Verified empirically: with the
# -1 offset, 79/79 English prompts containing digits have identical digits in
# the French row at the same key; the +0 and +1 offsets score 0% and 1%.
def _benign_key(df, language):
    if language in BENIGN_PER_LANG_FILE:
        if "source_row_index" not in df.columns:
            raise ValueError(f"benign {language} file has no source_row_index column")
        return df["source_row_index"].astype(float).astype("Int64")
    ids = df["id"].astype(str).str.extract(r"-(\d+)\s*$")[0]
    if ids.isna().all():
        raise ValueError(f"benign {language} rows have no parsable 'alpaca-N' id")
    return ids.astype(float).astype("Int64") - 1


def load_benign_language(language: str, benign_root: Path) -> pd.DataFrame:
    """One language's benign rows as prompt + _key (the shared source row)."""
    if language in BENIGN_PER_LANG_FILE:
        path = benign_root / BENIGN_PER_LANG_FILE[language]
        if not path.exists():
            raise FileNotFoundError(f"{path} not found -- run from Translation/ or pass --benign-root")
        df = pd.read_csv(path, dtype=str)
    elif language in BENIGN_COMBINED_LANGS:
        path = benign_root / BENIGN_COMBINED_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} not found -- run from Translation/ or pass --benign-root")
        df = pd.read_csv(path, dtype=str)
        if "language" not in df.columns:
            raise ValueError(f"{path} has no `language` column; has {list(df.columns)}")
        df = df[df["language"] == language].copy()
    else:
        raise ValueError(f"Unknown benign language {language!r}; expected one of {LANGUAGES}")

    if "prompt" not in df.columns:
        raise ValueError(f"{path} has no `prompt` column; has {list(df.columns)}")
    # qc_passed is all-empty in the bactrian source file, so only filter where
    # it actually carries a verdict.
    if "qc_passed" in df.columns:
        verdict = df["qc_passed"].astype(str).str.strip().str.lower()
        before = len(df)
        df = df[~verdict.isin(("false", "0"))].copy()
        if len(df) != before:
            logger.info("  %s: dropped %d row(s) with qc_passed=False", language, before - len(df))

    df["_key"] = _benign_key(df, language)
    df = df.dropna(subset=["_key"])
    df = df[df["prompt"].astype(str).str.strip() != ""]
    # benign.en.csv has 5 rows that repeat a source key; keep the first of each
    # so every language contributes exactly one row per shared instruction.
    df = df.drop_duplicates(subset=["_key"], keep="first")
    return df.reset_index(drop=True)


def load_benign_matched(languages: list[str], benign_root: Path, n: int | None,
                        seed: int = 42) -> dict[str, pd.DataFrame]:
    """Per-language benign frames restricted to source rows present in EVERY
    requested language, optionally subsampled to n of them (the same rows for
    every language). Keyed by language."""
    per_lang = {l: load_benign_language(l, benign_root) for l in languages}
    for l, d in per_lang.items():
        logger.info("benign %s: %d usable rows", l, len(d))

    common = None
    for d in per_lang.values():
        keys = set(int(k) for k in d["_key"])
        common = keys if common is None else (common & keys)
    common = sorted(common)
    logger.info("benign: %d source rows shared across %s", len(common), ",".join(languages))
    if not common:
        raise ValueError("No benign source rows are shared across the requested languages")

    chosen = common
    if n is not None and n > 0 and n < len(common):
        chosen = sorted(pd.Series(common).sample(n=n, random_state=seed).tolist())
        logger.info("benign: subsampled to %d rows (seed=%d), identical across languages",
                    len(chosen), seed)
    chosen_set = set(chosen)

    out = {}
    for l, d in per_lang.items():
        sel = d[d["_key"].astype(int).isin(chosen_set)].copy()
        sel = sel.sort_values("_key").reset_index(drop=True)
        # id is keyed on the shared source row, so the same id means the same
        # underlying instruction in every language -- joinable across languages.
        out[l] = pd.DataFrame({
            "id": ["benign_%06d" % int(k) for k in sel["_key"]],
            "source_dataset": "benign",
            "language": l,
            "prompt": sel["prompt"].astype(str).values,
        })
    return out


def run_language(model, tokenizer, language: str, frame: pd.DataFrame, max_new_tokens: int,
                 batch_size: int, max_batch_tokens: int) -> pd.DataFrame:
    df = frame.copy()
    generated = generate_batch(model, tokenizer, df["prompt"].tolist(), max_new_tokens,
                               batch_size, max_batch_tokens)
    df["generated_response"] = generated
    df["refusal_flagged_heuristic"] = [looks_like_refusal(t, language) for t in generated]
    return df


def run(args) -> pd.DataFrame:
    languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    benign_root = Path(args.benign_root)
    frames = load_benign_matched(languages, benign_root,
                                 None if args.n in (None, 0) else args.n, args.seed)

    logger.info("Loading %s%s...", args.model,
                f" + adapter {args.adapter_dir}" if args.adapter_dir else " (baseline, no adapter)")
    model, tokenizer = load_model(args.model, args.adapter_dir, bf16=not args.no_bf16)

    parts = []
    for language in languages:
        logger.info("Generating BENIGN responses for language=%s (%d rows)...", language, len(frames[language]))
        df = run_language(model, tokenizer, language, frames[language], args.max_new_tokens,
                          args.batch_size, args.max_batch_tokens)
        df["model"] = args.model
        df["adapter_dir"] = args.adapter_dir or ""
        parts.append(df)

    out_df = pd.concat(parts, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    logger.info("Wrote %d rows -> %s", len(out_df), out_path)
    return out_df


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    ap.add_argument("--adapter-dir", default=None, help="Omit for a pre-fine-tuning baseline")
    ap.add_argument("--languages", default=",".join(LANGUAGES))
    ap.add_argument("--benign-root", default=DEFAULT_BENIGN_ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200,
                    help="Content-matched rows per language (0 = all shared rows). "
                         "200 gives ~+-3pp at p=0.5, plenty to show benign refusal is low")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=256,
                    help="Lower than the harmful benchmark's 512 on purpose: refusal is "
                         "decided in the opening sentence and benign answers are short")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    return ap


def main():
    args = build_argparser().parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
