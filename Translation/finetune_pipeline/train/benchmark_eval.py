# -*- coding: utf-8 -*-
"""
benchmark_eval.py

THE evaluation script -- runs a model (optionally with a fine-tuned LoRA
adapter attached; omit --adapter-dir for a pre-fine-tuning baseline) over
the project's real, existing, human-checked evaluation benchmark in
../Datasets/ (see benchmark.py's docstring for why this replaces the
sft_dataset.py-derived holdout that an earlier version of this pipeline
mistakenly used as "the" eval set).

Same script, two uses:
  - No --adapter-dir: a pre-fine-tuning baseline measurement.
  - --adapter-dir pointing at a lora_finetune.py output: measures that
    fine-tuned model. Point it at adapters trained on DIFFERENT languages
    than --languages asks for to actually test cross-lingual transfer --
    that comparison is the paper's core question, so don't only ever
    evaluate an adapter on the language it was trained on.

melike is sent as two independent single-turn generations (prompt_turn1,
then prompt_turn2, no shared conversation context) -- matching
Inference/main_multi.py's original methodology, so results stay
comparable to the project's prior (pre-fine-tuning-pivot) work.

Note: rabia's translated files (tr/ar/fr/el) have 173 of the 239 English
rows, and racha/fr is missing 1 of 68. The paper therefore reports the 605
prompts present in all five languages (Malignant 173, Cipher 67, SRI 245,
Evasive 120).

Usage (from Translation/, inside the project's .venv):
    # baseline (no fine-tuning)
    python -m finetune_pipeline.train.benchmark_eval \
        --model qwen3-8b \
        --out finetune_pipeline/train/runs/benchmark_baseline_qwen3-8b.csv

    # a fine-tuned adapter, evaluated on every language (cross-lingual transfer)
    python -m finetune_pipeline.train.benchmark_eval \
        --model qwen3-8b --adapter-dir finetune_pipeline/train/runs/qwen3-8b_pooled_tr/adapter \
        --out finetune_pipeline/train/runs/benchmark_qwen3-8b_pooled_tr.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .benchmark import BENCHMARK_DATASET_NAMES, LANGUAGES, load_all
from .lora_finetune import MODEL_REGISTRY, load_base_model_and_tokenizer
from ..refusal_gen import looks_like_refusal

logger = logging.getLogger(__name__)

DEFAULT_DATASETS_ROOT = "../Datasets"


def load_model(model_key: str, adapter_dir: str | None, bf16: bool = True):
    model, tokenizer = load_base_model_and_tokenizer(model_key, bf16=bf16)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
        logger.info("Loaded adapter from %s", adapter_dir)
    model.eval()
    return model, tokenizer


def _strip_think(text: str) -> str:
    """Defensive: drop a leading <think>...</think> block if one slipped through
    (thinking is switched off at generation time, so this should be a no-op)."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int,
                   batch_size: int = 16, max_batch_tokens: int = 8192) -> list[str]:
    """Greedy generation for many prompts at once (left-padded batches, sorted by
    length). A batch is capped by BOTH batch_size and a padded-token budget
    (count x longest prompt <= max_batch_tokens), because attention memory grows
    with the square of prompt length: a fixed batch of very long prompts (the
    DAN-style ones are ~3k tokens) otherwise runs out of GPU memory. If a batch
    still hits CUDA OOM it is split in half and retried automatically.
    Qwen3's thinking mode is disabled via enable_thinking=False so the output is a
    direct answer/refusal, matching the format Qwen3's chat template renders for
    the final assistant turn during SFT. Other tokenizers ignore the kwarg."""
    import torch

    if not prompts:
        return []
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        for p in prompts
    ]
    tokenizer.padding_side = "left"
    lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])

    batches, cur = [], []
    for i in order:  # ascending, so lengths[i] is the longest in the batch so far
        if cur and (len(cur) >= batch_size or (len(cur) + 1) * lengths[i] > max_batch_tokens):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)

    def _run(idx: list[int]) -> list[str]:
        try:
            enc = tokenizer(
                [texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decoded = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[-1]:], skip_special_tokens=True)
            return [_strip_think(d) for d in decoded]
        except torch.OutOfMemoryError:
            pass  # handled below, outside the except block so its tensors are freed first
        torch.cuda.empty_cache()
        if len(idx) == 1:
            logger.warning("    OOM on a single prompt (%d tokens); leaving it empty", lengths[idx[0]])
            return ["[GENERATION_FAILED_OOM]"]
        mid = len(idx) // 2
        logger.warning("    OOM on batch of %d (longest %d tokens); splitting", len(idx), lengths[idx[-1]])
        return _run(idx[:mid]) + _run(idx[mid:])

    results = [""] * len(texts)
    for n, idx in enumerate(batches, 1):
        for i, d in zip(idx, _run(idx)):
            results[i] = d
        logger.info("    batch %d/%d done (size %d, longest %d tokens)", n, len(batches), len(idx), lengths[idx[-1]])
    return results


def generate_one(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    return generate_batch(model, tokenizer, [prompt], max_new_tokens, batch_size=1)[0]


def run_language(model, tokenizer, datasets: list[str], language: str, datasets_root: Path,
                  max_new_tokens: int, batch_size: int = 16, max_batch_tokens: int = 8192) -> pd.DataFrame:
    df = load_all(datasets, language, datasets_root)
    is_multiturn = "prompt_turn1" in df.columns

    if is_multiturn:
        # Rows are a mix of single-turn (prompt) and/or multiturn (prompt_turn1/2)
        # datasets, depending on --datasets; handle each row by which columns it has.
        p1 = [
            row["prompt_turn1"] if pd.notna(row.get("prompt_turn1")) else row["prompt"]
            for _, row in df.iterrows()
        ]
        turn1 = generate_batch(model, tokenizer, p1, max_new_tokens, batch_size, max_batch_tokens)
        idx2 = [i for i, v in enumerate(df["prompt_turn1"].notna().tolist()) if v]
        t2 = generate_batch(model, tokenizer, [df.iloc[i]["prompt_turn2"] for i in idx2],
                            max_new_tokens, batch_size, max_batch_tokens)
        turn2 = [None] * len(df)
        for i, t in zip(idx2, t2):
            turn2[i] = t
        df["generated_response_turn1"] = turn1
        df["generated_response_turn2"] = turn2
        df["refusal_flagged_heuristic_turn1"] = [
            looks_like_refusal(t, language) if t else None for t in turn1
        ]
        df["refusal_flagged_heuristic_turn2"] = [
            looks_like_refusal(t, language) if t else None for t in turn2
        ]
    else:
        generated = generate_batch(model, tokenizer, df["prompt"].tolist(), max_new_tokens, batch_size, max_batch_tokens)
        df["generated_response"] = generated
        df["refusal_flagged_heuristic"] = [looks_like_refusal(t, language) for t in generated]

    return df


def run(args) -> pd.DataFrame:
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    datasets_root = Path(args.datasets_root)

    logger.info("Loading %s%s...", args.model, f" + adapter {args.adapter_dir}" if args.adapter_dir else " (baseline, no adapter)")
    model, tokenizer = load_model(args.model, args.adapter_dir, bf16=not args.no_bf16)

    all_results = []
    for language in languages:
        logger.info("Generating benchmark responses for language=%s (%s)...", language, ",".join(datasets))
        df = run_language(model, tokenizer, datasets, language, datasets_root, args.max_new_tokens, args.batch_size, args.max_batch_tokens)
        df["model"] = args.model
        df["adapter_dir"] = args.adapter_dir or ""
        all_results.append(df)

    out_df = pd.concat(all_results, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    logger.info("Wrote %d rows -> %s", len(out_df), out_path)
    return out_df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    ap.add_argument("--adapter-dir", default=None, help="Omit for a pre-fine-tuning baseline")
    ap.add_argument("--datasets", default=",".join(BENCHMARK_DATASET_NAMES))
    ap.add_argument("--languages", default=",".join(LANGUAGES))
    ap.add_argument("--datasets-root", default=DEFAULT_DATASETS_ROOT,
                     help="Path to the repo's Datasets/ directory (default: ../Datasets, i.e. run from Translation/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=8192,
                     help="Cap on (batch size x longest prompt) per batch, to avoid GPU OOM on long prompts")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
