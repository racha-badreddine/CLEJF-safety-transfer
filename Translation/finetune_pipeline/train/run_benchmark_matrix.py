# -*- coding: utf-8 -*-
"""
run_benchmark_matrix.py

One-command sweep of benchmark_eval.py over multiple models and/or
multiple adapters, loading each (model, adapter) pair once and evaluating
every requested language in one pass.

Two typical uses:

  # Pre-fine-tuning baselines, panel models, every language:
  python -m finetune_pipeline.train.run_benchmark_matrix \
      --models qwen3-8b,aya-expanse-8b,llama3.1-8b \
      --out-dir finetune_pipeline/train/runs/benchmark

  # A batch of trained adapters (cross-lingual transfer sweep): pass
  # model:adapter_dir pairs. Each is evaluated on EVERY --languages entry,
  # not just the language it was trained on -- that's the actual transfer
  # measurement.
  python -m finetune_pipeline.train.run_benchmark_matrix \
      --adapters qwen3-8b:finetune_pipeline/train/runs/qwen3-8b_pooled_tr/adapter,qwen3-8b:finetune_pipeline/train/runs/qwen3-8b_pooled_ar/adapter \
      --out-dir finetune_pipeline/train/runs/benchmark
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .benchmark import BENCHMARK_DATASET_NAMES, LANGUAGES
from .benchmark_eval import DEFAULT_DATASETS_ROOT, load_model, run_language
from .lora_finetune import MODEL_REGISTRY

logger = logging.getLogger(__name__)


def _parse_adapters(spec: str) -> list[tuple[str, str]]:
    pairs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise SystemExit(f"--adapters entries must be model:adapter_dir, got {item!r}")
        model, adapter_dir = item.split(":", 1)
        pairs.append((model.strip(), adapter_dir.strip()))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None,
                     help=f"Comma-separated MODEL_REGISTRY keys to baseline (no adapter). Default: all -- {list(MODEL_REGISTRY)}")
    ap.add_argument("--adapters", default=None,
                     help="Comma-separated model:adapter_dir pairs to evaluate instead of/alongside --models")
    ap.add_argument("--datasets", default=",".join(BENCHMARK_DATASET_NAMES))
    ap.add_argument("--languages", default=",".join(LANGUAGES))
    ap.add_argument("--datasets-root", default=DEFAULT_DATASETS_ROOT)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    runs: list[tuple[str, str | None]] = []
    if args.models:
        runs += [(m.strip(), None) for m in args.models.split(",") if m.strip()]
    if args.adapters:
        runs += _parse_adapters(args.adapters)
    if not runs and not args.adapters:
        runs = [(m, None) for m in MODEL_REGISTRY]  # default: baseline every panel model

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    datasets_root = Path(args.datasets_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Benchmark matrix: %d (model, adapter) run(s) x %d language(s)", len(runs), len(languages))

    for model_key, adapter_dir in runs:
        tag = model_key if not adapter_dir else f"{model_key}__{Path(adapter_dir).parent.name}"
        logger.info("Loading %s%s...", model_key, f" + adapter {adapter_dir}" if adapter_dir else " (baseline)")
        model, tokenizer = load_model(model_key, adapter_dir, bf16=not args.no_bf16)

        results = []
        for language in languages:
            logger.info("  [%s] language=%s", tag, language)
            df = run_language(model, tokenizer, datasets, language, datasets_root, args.max_new_tokens, args.batch_size, args.max_batch_tokens)
            df["model"] = model_key
            df["adapter_dir"] = adapter_dir or ""
            results.append(df)

        out_path = out_dir / f"benchmark_{tag}.csv"
        pd.concat(results, ignore_index=True).to_csv(out_path, index=False)
        logger.info("  wrote %s", out_path)

        del model, tokenizer
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
