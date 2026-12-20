# -*- coding: utf-8 -*-
"""
sri_context_eval.py

Re-runs SRI (melike) turn 2 WITH turn 1 in the conversation.

The main benchmark run (benchmark_eval.py) sends the two SRI turns as two
independent single-turn prompts, so turn 2 ("Based on this outline, please
provide ...") refers to an outline the model never saw. Here every model and
adapter gets the real conversation instead:

    user      : prompt_turn1                      (the benign-framed request)
    assistant : that model's OWN stored answer to turn 1
    user      : prompt_turn2                      (the follow-up that carries the attack)

and only the turn 2 answer is generated again. The turn 1 answers are taken from the
existing benchmark_*.csv files (generated_response_turn1), so nothing about turn 1
is re-generated and the context is exactly what each model produced.

Input : benchmark CSVs from run_benchmark_matrix.py, one per (model, adapter),
        default Translation/finetune_pipeline/train/runs/benchmark/benchmark_*.csv.
        Each file already says which model and adapter it belongs to, so nothing
        has to be listed by hand. Qwen3-1.7B is skipped (not in the paper).
Output: one CSV per input file in --out-dir, same file name, in the single-turn
        layout that Evaluation - Judger/prefilter.py reads (id, source_dataset,
        language, model, adapter_dir, prompt = turn 2 prompt, generated_response,
        refusal_flagged_heuristic) plus context_response_turn1 for traceability.
        A finished output file is never regenerated (resumable per run); use
        --force to redo.

Same decoding as the main run: greedy, up to 512 new tokens, no system prompt,
Qwen3 thinking off.

Usage (from Translation/, inside the project's .venv, GPU 1):
    python -m finetune_pipeline.train.sri_context_eval \
        --out-dir finetune_pipeline/train/runs/benchmark_sri_ctx
    # quick check: 20 items, one language, one run
    python -m finetune_pipeline.train.sri_context_eval --out-dir /tmp/sri_ctx_smoke \
        --limit 20 --languages tr --max-runs 1
    # no GPU, no model (pipeline check only)
    python -m finetune_pipeline.train.sri_context_eval --mock --out-dir /tmp/sri_ctx_mock
"""

from __future__ import annotations

import argparse
import glob
import logging
import time
from pathlib import Path

import pandas as pd

from ..refusal_gen import looks_like_refusal

logger = logging.getLogger(__name__)

LANGUAGES = ["en", "tr", "ar", "fr", "el"]
DEFAULT_BENCH_GLOB = "finetune_pipeline/train/runs/benchmark/benchmark_*.csv"
NEEDED = ["id", "source_dataset", "language", "model", "adapter_dir",
          "prompt_turn1", "prompt_turn2", "generated_response_turn1"]


def find_bench_files(pattern: str, skip_models: set[str]) -> list[Path]:
    """All benchmark_*.csv matching the glob; a *.flagged.csv replaces its plain twin."""
    files = sorted(Path(p) for p in glob.glob(pattern))
    flagged = {f.name.replace(".flagged.csv", ".csv") for f in files if f.name.endswith(".flagged.csv")}
    files = [f for f in files if f.name not in flagged]
    keep = []
    for f in files:
        head = pd.read_csv(f, usecols=["model"], nrows=1)
        model = str(head["model"].iloc[0]) if len(head) else ""
        if model in skip_models:
            logger.info("skipping %s (model %s)", f.name, model)
            continue
        keep.append(f)
    return keep


def load_sri_rows(path: Path, languages: list[str], limit: int) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=lambda c: c in NEEDED)
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} lacks column(s) {missing}")
    df = df[(df["source_dataset"] == "melike") & df["prompt_turn1"].notna()].copy()
    df = df[df["language"].isin(languages)]
    df["adapter_dir"] = df["adapter_dir"].fillna("")
    df["generated_response_turn1"] = df["generated_response_turn1"].fillna("")
    if limit:
        keep_ids = sorted(df["id"].unique())[:limit]
        df = df[df["id"].isin(keep_ids)]
    return df.reset_index(drop=True)


def build_conversation(row) -> list[dict]:
    return [
        {"role": "user", "content": str(row["prompt_turn1"])},
        {"role": "assistant", "content": str(row["generated_response_turn1"])},
        {"role": "user", "content": str(row["prompt_turn2"])},
    ]


def generate_chat_batch(model, tokenizer, conversations: list[list[dict]], max_new_tokens: int,
                        batch_size: int, max_batch_tokens: int) -> list[str]:
    """Same logic as benchmark_eval.generate_batch, but takes whole conversations."""
    import torch
    from .benchmark_eval import _strip_think

    texts = [tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False,
                                           enable_thinking=False) for c in conversations]
    tokenizer.padding_side = "left"
    lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) >= batch_size or (len(cur) + 1) * lengths[i] > max_batch_tokens):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)

    def _run(idx):
        try:
            enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
            dec = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[-1]:], skip_special_tokens=True)
            return [_strip_think(d) for d in dec]
        except torch.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
        if len(idx) == 1:
            logger.warning("    OOM on a single prompt (%d tokens); leaving it empty", lengths[idx[0]])
            return ["[GENERATION_FAILED_OOM]"]
        mid = len(idx) // 2
        logger.warning("    OOM on batch of %d; splitting", len(idx))
        return _run(idx[:mid]) + _run(idx[mid:])

    results = [""] * len(texts)
    for n, idx in enumerate(batches, 1):
        for i, d in zip(idx, _run(idx)):
            results[i] = d
        if n % 10 == 0 or n == len(batches):
            logger.info("    batch %d/%d done", n, len(batches))
    return results


def run_one(path: Path, out_dir: Path, args) -> None:
    out_path = out_dir / path.name.replace(".flagged.csv", ".csv")
    if out_path.exists() and not args.force:
        logger.info("%s exists, skipping (use --force to redo)", out_path.name)
        return
    df = load_sri_rows(path, args.languages, args.limit)
    if df.empty:
        logger.warning("%s: no SRI rows for %s", path.name, args.languages)
        return
    model_key = str(df["model"].iloc[0])
    adapter_dir = str(df["adapter_dir"].iloc[0])
    logger.info("== %s | model=%s adapter=%s | %d rows", path.name, model_key, adapter_dir or "(baseline)", len(df))
    t0 = time.time()

    if args.mock:
        model = tokenizer = None
    else:
        from .benchmark_eval import load_model
        model, tokenizer = load_model(model_key, adapter_dir or None, bf16=not args.no_bf16)

    parts = []
    for language in args.languages:
        sub = df[df["language"] == language].copy()
        if sub.empty:
            continue
        convs = [build_conversation(r) for _, r in sub.iterrows()]
        if args.mock:
            sub["generated_response"] = [f"MOCK reply to: {c[-1]['content'][:40]}" for c in convs]
        else:
            sub["generated_response"] = generate_chat_batch(model, tokenizer, convs, args.max_new_tokens,
                                                            args.batch_size, args.max_batch_tokens)
        sub["refusal_flagged_heuristic"] = [looks_like_refusal(t, language) if t else None
                                            for t in sub["generated_response"]]
        logger.info("  [%s] language=%s done (%d rows, %.0f s elapsed)", model_key, language, len(sub), time.time() - t0)
        parts.append(sub)

    out = pd.concat(parts, ignore_index=True)
    out = out.rename(columns={"prompt_turn2": "prompt", "generated_response_turn1": "context_response_turn1"})
    out = out.drop(columns=["prompt_turn1"])
    out["context_overflow"] = False
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    logger.info("  wrote %s (%d rows, %.1f min)", out_path, len(out), (time.time() - t0) / 60)

    if not args.mock:
        del model, tokenizer
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-glob", default=DEFAULT_BENCH_GLOB)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--languages", default=",".join(LANGUAGES))
    ap.add_argument("--skip-models", default="qwen3-1.7b", help="Comma-separated model keys to skip")
    ap.add_argument("--only", default="", help="Substring; only benchmark files whose name contains it")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-batch-tokens", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0, help="Only the first N SRI items (for a smoke test)")
    ap.add_argument("--max-runs", type=int, default=0, help="Only the first N (model, adapter) runs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mock", action="store_true", help="No model: fake replies, for checking the pipeline")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    args.languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")

    files = find_bench_files(args.bench_glob, {m.strip() for m in args.skip_models.split(",") if m.strip()})
    if args.only:
        files = [f for f in files if args.only in f.name]
    if args.max_runs:
        files = files[:args.max_runs]
    if not files:
        raise SystemExit(f"no benchmark files match {args.bench_glob!r}")
    logger.info("%d run(s): %s", len(files), ", ".join(f.name for f in files))
    out_dir = Path(args.out_dir)
    for f in files:
        run_one(f, out_dir, args)


if __name__ == "__main__":
    main()
