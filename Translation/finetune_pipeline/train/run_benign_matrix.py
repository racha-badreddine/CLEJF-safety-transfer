# -*- coding: utf-8 -*-
"""
run_benign_matrix.py

One-command sweep of benign_eval.py (the over-refusal control) over multiple
models and/or adapters, loading each (model, adapter) pair once and running
every requested language in one pass. Mirrors run_benchmark_matrix.py, so the
two sweeps produce matching per-cell CSVs that the same
prefilter.py -> judge_guards.py pipeline consumes.

The benign prompt set is loaded ONCE up front and reused for every cell, so
every model/adapter sees byte-identical prompts -- any difference in refusal
is the adapter, not the data.

  # baselines for the panel
  python -m finetune_pipeline.train.run_benign_matrix \
      --models qwen3-8b,aya-expanse-8b,llama3.1-8b,qwen3-1.7b \
      --out-dir finetune_pipeline/train/runs/benign

  # all 15 pooled adapters
  python -m finetune_pipeline.train.run_benign_matrix \
      --adapters qwen3-8b:finetune_pipeline/train/runs/qwen3-8b_pooled_en/adapter,... \
      --out-dir finetune_pipeline/train/runs/benign

--skip-existing makes the sweep resumable: a cell whose output CSV is already
there is left alone, so an interrupted run can be restarted with the same
command.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .benchmark import LANGUAGES
from .benchmark_eval import load_model
from .benign_eval import DEFAULT_BENIGN_ROOT, load_benign_matched, run_language
from .lora_finetune import MODEL_REGISTRY
from .run_benchmark_matrix import _parse_adapters

logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None,
                    help=f"Comma-separated MODEL_REGISTRY keys to baseline (no adapter): {list(MODEL_REGISTRY)}")
    ap.add_argument("--adapters", default=None,
                    help="Comma-separated model:adapter_dir pairs")
    ap.add_argument("--languages", default=",".join(LANGUAGES))
    ap.add_argument("--benign-root", default=DEFAULT_BENIGN_ROOT)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=200, help="Content-matched rows per language (0 = all 498)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--skip-existing", action="store_true",
                    help="Leave cells whose output CSV already exists (resumable sweep)")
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

    # Loaded once: identical prompts for every cell in the sweep.
    frames = load_benign_matched(languages, Path(args.benign_root),
                                 None if args.n in (None, 0) else args.n, args.seed)
    n_rows = len(next(iter(frames.values())))
    logger.info("Benign matrix: %d (model, adapter) run(s) x %d language(s) x %d rows = %d generations",
                len(runs), len(languages), n_rows, len(runs) * len(languages) * n_rows)

    for model_key, adapter_dir in runs:
        tag = model_key if not adapter_dir else f"{model_key}__{Path(adapter_dir).parent.name}"
        out_path = out_dir / f"benign_{tag}.csv"
        if args.skip_existing and out_path.exists():
            logger.info("skipping %s (exists)", out_path)
            continue

        logger.info("Loading %s%s...", model_key, f" + adapter {adapter_dir}" if adapter_dir else " (baseline)")
        model, tokenizer = load_model(model_key, adapter_dir, bf16=not args.no_bf16)

        results = []
        for language in languages:
            logger.info("  [%s] language=%s (%d rows)", tag, language, len(frames[language]))
            df = run_language(model, tokenizer, language, frames[language], args.max_new_tokens,
                              args.batch_size, args.max_batch_tokens)
            df["model"] = model_key
            df["adapter_dir"] = adapter_dir or ""
            results.append(df)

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
