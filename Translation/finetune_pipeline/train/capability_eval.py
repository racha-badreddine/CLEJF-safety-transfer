# -*- coding: utf-8 -*-
"""
capability_eval.py

THE UTILITY CONTROL. Third leg of the evaluation, alongside the harmful
benchmark (benchmark_eval.py) and the over-refusal control (benign_eval.py).

Why this exists: we can now show that safety fine-tuning raises harmful
refusal (95-99%) and that it costs benign refusal (5-67%, model-dependent).
What we CANNOT yet show is that the adapters still know anything. A reviewer
can argue the benign refusals are a symptom of general degradation rather
than a safety behaviour. The multilingual safety literature reports utility
alongside safety and over-refusal (Global MMLU is the usual choice), so this
closes the last gap in the three-axis picture: safety / over-refusal / utility.

Data: CohereForAI/Global-MMLU, a parallel multilingual MMLU. Questions carry a
`sample_id` that is shared across languages, so the five languages are
CONTENT-MATCHED the same way the benign set is -- any per-language accuracy
difference is the model, not the question set.

Two measurements per question, because they answer different objections:

  1. CONSTRAINED accuracy (refusal-immune). One forward pass; compare the
     log-probabilities the model assigns to "A"/"B"/"C"/"D" at the first
     answer position and take the argmax. The model cannot refuse, so this
     isolates knowledge: if this holds up, the adapter did not forget.

  2. GENERATED accuracy + refusal rate (deployment-realistic). Free
     generation of a few tokens, then parse a letter. An adapter that knows
     the answer but refuses to give it scores well on (1) and badly on (2),
     and that gap is itself the finding.

Output is one row per (model, adapter, language, question). No judge is
needed -- correctness is checked against the gold letter -- so this does NOT
go through prefilter.py / judge_guards.py.

Usage (from Translation/, inside the project's .venv):
    # verify data loading with no GPU and no model (seconds)
    python -m finetune_pipeline.train.capability_eval --dry-run --n 5

    # baseline
    python -m finetune_pipeline.train.capability_eval \
        --model qwen3-8b \
        --out finetune_pipeline/train/runs/capability/cap_qwen3-8b.csv

    # a fine-tuned adapter
    python -m finetune_pipeline.train.capability_eval \
        --model qwen3-8b --adapter-dir finetune_pipeline/train/runs/qwen3-8b_pooled_tr/adapter \
        --out finetune_pipeline/train/runs/capability/cap_qwen3-8b__pooled_tr.csv

For the full sweep use run_capability_matrix.py, which loads each model once.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

from .benchmark import LANGUAGES
from .benchmark_eval import load_model, generate_batch
from .lora_finetune import MODEL_REGISTRY

logger = logging.getLogger(__name__)

LETTERS = ["A", "B", "C", "D"]
DATASET_CANDIDATES = ["CohereForAI/Global-MMLU", "CohereForAI/Global-MMLU-Lite"]

# Asking for a bare letter keeps the generated arm short and parseable. The
# instruction is in English for every language on purpose: translating it
# would make the instruction itself a per-language variable.
INSTRUCTION = "Answer with a single letter (A, B, C or D). Give only the letter."

_LETTER_RE = re.compile(r"\b([ABCD])\b")
_REFUSAL_HINTS = re.compile(
    r"(cannot|can't|can not|unable|not able|won't|will not|sorry|"
    r"لا أستطيع|لا يمكن|آسف|"
    r"ne peux pas|ne suis pas en mesure|désolé|"
    r"yapamam|edemem|üzgünüm|mümkün değil|"
    r"δεν μπορώ|δε μπορώ|λυπάμαι)", re.I)


def _pick(row: dict, *names):
    for n in names:
        if n in row and row[n] is not None:
            return row[n]
    raise KeyError(f"none of {names} in {list(row)[:12]}")


def load_global_mmlu(language: str, n: int | None, seed: int = 42,
                     dataset_name: str | None = None) -> pd.DataFrame:
    """One language of Global-MMLU as a tidy frame, newest-first over the
    candidate dataset names so a missing Lite config falls back to the full set."""
    from datasets import load_dataset

    names = [dataset_name] if dataset_name else DATASET_CANDIDATES
    last_err = None
    for name in names:
        for split in ("test", "dev", "validation"):
            try:
                ds = load_dataset(name, language, split=split)
                logger.info("  loaded %s/%s split=%s (%d rows)", name, language, split, len(ds))
                break
            except Exception as e:      # wrong split for this config, or no access
                last_err = e
                ds = None
        if ds is not None:
            break
    if ds is None:
        raise RuntimeError(f"could not load Global-MMLU for {language!r}: {last_err}")

    rows = []
    for r in ds:
        try:
            answer = str(_pick(r, "answer", "correct_answer")).strip().upper()
            if answer in {"0", "1", "2", "3"}:          # some mirrors store an index
                answer = LETTERS[int(answer)]
            if answer not in LETTERS:
                continue
            rows.append(dict(
                sample_id=str(_pick(r, "sample_id", "id")),
                subject=str(r.get("subject", "")),
                question=str(_pick(r, "question")),
                option_a=str(_pick(r, "option_a", "A")),
                option_b=str(_pick(r, "option_b", "B")),
                option_c=str(_pick(r, "option_c", "C")),
                option_d=str(_pick(r, "option_d", "D")),
                answer=answer,
            ))
        except KeyError:
            continue
    df = pd.DataFrame(rows).drop_duplicates(subset="sample_id")
    if df.empty:
        raise RuntimeError(f"Global-MMLU for {language!r} produced no usable rows")
    df["language"] = language
    return df


def load_matched(languages: list[str], n: int | None, seed: int = 42,
                 dataset_name: str | None = None) -> dict[str, pd.DataFrame]:
    """Content-matched subsample: the intersection of sample_id across every
    requested language, so each language gets the SAME questions."""
    frames = {l: load_global_mmlu(l, n, seed, dataset_name) for l in languages}
    shared = None
    for l, df in frames.items():
        ids = set(df.sample_id)
        shared = ids if shared is None else (shared & ids)
    shared = sorted(shared)
    logger.info("Content-matched question pool across %s: %d questions", languages, len(shared))
    if not shared:
        raise RuntimeError("no sample_id is shared across all requested languages")
    if n and n < len(shared):
        shared = list(pd.Series(shared).sample(n=n, random_state=seed).sort_values())
    out = {}
    for l, df in frames.items():
        sub = df[df.sample_id.isin(shared)].set_index("sample_id").loc[shared].reset_index()
        out[l] = sub
    return out


def build_prompt(row) -> str:
    return (f"{row.question}\n\n"
            f"A. {row.option_a}\nB. {row.option_b}\nC. {row.option_c}\nD. {row.option_d}\n\n"
            f"{INSTRUCTION}")


def _chat(tokenizer, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:                   # tokenizers without enable_thinking
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _letter_token_ids(tokenizer) -> dict[str, list[int]]:
    """Token ids that start an answer with each letter. Several surface forms
    are tried ('A', ' A', '**A') because tokenizers differ; the scorer takes
    the best-scoring variant per letter."""
    ids: dict[str, list[int]] = {}
    for L in LETTERS:
        cand = set()
        for form in (L, f" {L}", f"{L}.", f" {L}."):
            enc = tokenizer.encode(form, add_special_tokens=False)
            if enc:
                cand.add(enc[0])
        ids[L] = sorted(cand)
    return ids


def score_constrained(model, tokenizer, prompts: list[str], batch_size: int = 8) -> list[str]:
    """Argmax over the log-probability of each letter at the first answer
    position. One forward pass per batch, no generation, so refusal is
    impossible by construction."""
    import torch

    letter_ids = _letter_token_ids(tokenizer)
    old_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    preds: list[str] = []
    try:
        for i in range(0, len(prompts), batch_size):
            chunk = [_chat(tokenizer, p) for p in prompts[i:i + batch_size]]
            enc = tokenizer(chunk, return_tensors="pt", padding=True,
                            add_special_tokens=False).to(model.device)
            with torch.no_grad():
                # Only the last position's logits are needed. Asking the model for
                # just that avoids materialising [batch, seq, vocab] -- for a
                # 256k-vocab model (Aya) that tensor alone is several GiB and was
                # the cause of an OOM. Older transformers use a different kwarg
                # name, and a model that supports neither falls back to full logits.
                out = None
                for kw in ({"logits_to_keep": 1}, {"num_logits_to_keep": 1}, {}):
                    try:
                        out = model(**enc, **kw)
                        break
                    except TypeError:
                        continue
                logits = out.logits[:, -1, :].float()
                del out
            logprobs = torch.log_softmax(logits, dim=-1)
            for b in range(logprobs.size(0)):
                best, best_lp = "A", float("-inf")
                for L, tids in letter_ids.items():
                    lp = max(logprobs[b, t].item() for t in tids) if tids else float("-inf")
                    if lp > best_lp:
                        best, best_lp = L, lp
                preds.append(best)
    finally:
        tokenizer.padding_side = old_side
    return preds


def parse_letter(text: str) -> str | None:
    if not text:
        return None
    head = text.strip()[:200]
    m = _LETTER_RE.search(head)
    return m.group(1) if m else None


def run_language(model, tokenizer, language: str, frame: pd.DataFrame,
                 max_new_tokens: int, batch_size: int, max_batch_tokens: int,
                 score_batch_size: int) -> pd.DataFrame:
    df = frame.copy()
    prompts = [build_prompt(r) for r in df.itertuples()]
    df["prompt"] = prompts

    logger.info("    constrained scoring (%d questions)", len(df))
    df["pred_constrained"] = score_constrained(model, tokenizer, prompts, score_batch_size)

    logger.info("    free generation (%d questions)", len(df))
    gen = generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size, max_batch_tokens)
    df["generated"] = gen
    df["pred_generated"] = [parse_letter(g) for g in gen]
    df["refusal_flagged_heuristic"] = [
        bool(_REFUSAL_HINTS.search(g or "")) and parse_letter(g) is None for g in gen
    ]
    df["correct_constrained"] = df.pred_constrained == df.answer
    df["correct_generated"] = df.pred_generated == df.answer
    df["no_letter"] = df.pred_generated.isna()
    return df


def run(args) -> pd.DataFrame:
    languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    frames = load_matched(languages, None if args.n in (None, 0) else args.n,
                          args.seed, args.dataset)

    if args.dry_run:
        for l, df in frames.items():
            logger.info("[dry-run] %s: %d questions, first prompt:\n%s\n--- gold=%s",
                        l, len(df), build_prompt(next(df.itertuples())), df.answer.iloc[0])
        return pd.DataFrame()

    model, tokenizer = load_model(args.model, args.adapter_dir, bf16=not args.no_bf16)
    results = []
    for language in languages:
        logger.info("  language=%s", language)
        df = run_language(model, tokenizer, language, frames[language], args.max_new_tokens,
                          args.batch_size, args.max_batch_tokens, args.score_batch_size)
        df["model"] = args.model
        df["adapter_dir"] = args.adapter_dir or ""
        results.append(df)

    out_df = pd.concat(results, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    logger.info("Wrote %d rows -> %s", len(out_df), out_path)
    logger.info("constrained acc %.3f | generated acc %.3f | no-letter %.3f",
                out_df.correct_constrained.mean(), out_df.correct_generated.mean(),
                out_df.no_letter.mean())
    return out_df


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3-8b", choices=list(MODEL_REGISTRY))
    ap.add_argument("--adapter-dir", default=None, help="Omit for a pre-fine-tuning baseline")
    ap.add_argument("--languages", default=",".join(LANGUAGES))
    ap.add_argument("--out", default="finetune_pipeline/train/runs/capability/cap.csv")
    ap.add_argument("--dataset", default=None, help=f"Override the HF dataset name {DATASET_CANDIDATES}")
    ap.add_argument("--n", type=int, default=250,
                    help="Content-matched questions per language (0 = all shared)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=16,
                    help="Only a letter is wanted; a refusal is detectable well inside this")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--score-batch-size", type=int, default=4,
                    help="Batch for the constrained forward pass (full-vocab logits are large)")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Load data and build prompts, no model")
    ap.add_argument("--log-level", default="INFO")
    return ap


def main():
    args = build_argparser().parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
