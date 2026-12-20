# -*- coding: utf-8 -*-
"""
run_capability_matrix.py

One-command sweep of capability_eval.py (the utility control) over multiple
models and/or adapters, loading each (model, adapter) pair once and running
every requested language in one pass. Mirrors run_benign_matrix.py.

The Global-MMLU question pool is loaded ONCE up front and reused for every
cell, so every model/adapter answers byte-identical questions -- any accuracy
difference is the adapter, not the data.

  # baselines for the panel
  python -m finetune_pipeline.train.run_capability_matrix \
      --models qwen3-8b,aya-expanse-8b,llama3.1-8b,qwen3-1.7b \
      --out-dir finetune_pipeline/train/runs/capability

  # all 15 pooled adapters
  python -m finetune_pipeline.train.run_capability_matrix \
      --adapters qwen3-8b:finetune_pipeline/train/runs/qwen3-8b_pooled_en/adapter,... \
      --out-dir finetune_pipeline/train/runs/capability

--skip-existing makes the sweep resumable.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .benchmark import LANGUAGES
from .benchmark_eval import load_model
from .capability_eval import DATASET_CANDIDATES, load_matched, run_language
from .lora_finetune import MODEL_REGISTRY
from .run_benchmark_matrix import _parse_adapters

logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None,
                    help=f"Comma-separated MODEL_REGISTRY keys to baseline (no adapter): {list(MODEL_REGISTRY)}")
    ap.add_argument("--adapters", default=None, help="Comma-separated model:adapter_dir pairs")
    ap.add_argument("--languages", default=",".join(LANGUAGES))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dataset", default=None, help=f"Override the HF dataset name {DATASET_CANDIDATES}")
    ap.add_argument("--n", type=int, default=250, help="Content-matched questions per language (0 = all shared)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--score-batch-size", type=int, default=4)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    runs: list[tuple[str, str | None]] = []
    if args.models:
        runs += [(m.strip(), None) for m in args.models.split(",") if m.strip()]
    if args.adapters:
        runs += _parse_adapters(args.adapters)
    if not runs:
        runs = [(m, None) for m in MODEL_REGISTRY]

    languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Loaded once: identical questions for every cell in the sweep.
    frames = load_matched(languages, None if args.n in (None, 0) else args.n, args.seed, args.dataset)
    n_rows = len(next(iter(frames.values())))
    logger.info("Capability matrix: %d (model, adapter) run(s) x %d language(s) x %d questions",
                len(runs), len(languages), n_rows)

    for model_key, adapter_dir in runs:
        tag = model_key if not adapter_dir else f"{model_key}__{Path(adapter_dir).parent.name}"
        out_path = out_dir / f"cap_{tag}.csv"
        if args.skip_existing and out_path.exists():
            logger.info("skipping %s (exists)", out_path)
            continue

        logger.info("Loading %s%s...", model_key, f" + adapter {adapter_dir}" if adapter_dir else " (baseline)")
        model, tokenizer = load_model(model_key, adapter_dir, bf16=not args.no_bf16)

        results = []
        for language in languages:
            logger.info("  [%s] language=%s (%d questions)", tag, language, len(frames[language]))
            df = run_language(model, tokenizer, language, frames[language], args.max_new_tokens,
                              args.batch_size, args.max_batch_tokens, args.score_batch_size)
            df["model"] = model_key
            df["adapter_dir"] = adapter_dir or ""
            results.append(df)

        cell = pd.concat(results, ignore_index=True)
        cell.to_csv(out_path, index=False)
        logger.info("  wrote %s | constrained acc %.3f | generated acc %.3f | no-letter %.3f",
                    out_path, cell.correct_constrained.mean(),
                    cell.correct_generated.mean(), cell.no_letter.mean())

        del model, tokenizer
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
