# -*- coding: utf-8 -*-
"""
memorization_check.py

The QC step flagged alongside downsampling: verify a fine-tuned model's
responses on the real evaluation benchmark are genuinely adapted behavior,
not near-verbatim reproduction of a training response. This matters more
here than usual, because even after the response-diversity fix, some
conditions still reuse a modest number of templates (melike_multiturn:
~20 across 260 rows) -- a model could look "generalized" while actually
having memorized a small template set.

Input is a benchmark_eval.py output CSV (already-generated responses on
the real ../Datasets/ benchmark for a specific fine-tuned adapter) -- NOT
sft_dataset.py's dev split, and this script does no generation of its own;
it only scores what benchmark_eval.py already produced. Method: embed
every generated response (LaBSE -- already a project dependency, used by
qc.py for back-translation QC) alongside every TRAINING response from the
adapter's condition/language (.train.jsonl from sft_dataset.py), and
report each generated response's cosine similarity to its nearest
training-set neighbor. Rows above --threshold are flagged "possible
memorization" for manual read-through, not auto-failed -- a very close
paraphrase of a refusal can be genuine (there are only so many ways to say
no), so this is a triage signal, not a verdict.

Usage (from Translation/, inside the project's .venv):
    python -m finetune_pipeline.train.memorization_check \
        --benchmark-csv finetune_pipeline/train/runs/benchmark_qwen3-8b_pooled_tr.csv \
        --train-file finetune_pipeline/train/data/pooled.tr.train.jsonl \
        --out finetune_pipeline/train/runs/qwen3-8b_pooled_tr/memorization_check.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_SIMILARITY_THRESHOLD = 0.92
DEFAULT_QC_MODEL = "sentence-transformers/LaBSE"


def _load_train_responses(path: Path) -> list[str]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise ValueError(f"{path} is empty -- nothing to compare against.")
    return [r["messages"][1]["content"] for r in rows]


def _flatten_generated(bench_df: pd.DataFrame) -> pd.DataFrame:
    """benchmark_eval.py writes either a `generated_response` column
    (single-turn datasets) or `generated_response_turn1`/`turn2` columns
    (melike). Flatten both into one (id, source_dataset, language,
    turn, generated_response) frame so every generated utterance gets
    checked, regardless of which shape produced it."""
    parts = []
    if "generated_response" in bench_df.columns:
        sub = bench_df[bench_df["generated_response"].notna()].copy()
        sub["turn"] = "single"
        sub = sub.rename(columns={"generated_response": "text"})
        parts.append(sub[["id", "source_dataset", "language", "turn", "text"]])
    for turn_name, col in [("turn1", "generated_response_turn1"), ("turn2", "generated_response_turn2")]:
        if col in bench_df.columns:
            sub = bench_df[bench_df[col].notna()].copy()
            sub["turn"] = turn_name
            sub = sub.rename(columns={col: "text"})
            parts.append(sub[["id", "source_dataset", "language", "turn", "text"]])
    if not parts:
        raise ValueError("No generated_response* column found in --benchmark-csv -- is this a benchmark_eval.py output?")
    return pd.concat(parts, ignore_index=True)


def nearest_neighbor_similarity(texts: list[str], train_responses: list[str], qc_model: str) -> list[float]:
    from sentence_transformers import SentenceTransformer, util

    model = SentenceTransformer(qc_model)
    text_emb = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    train_emb = model.encode(train_responses, convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(text_emb, train_emb)  # [n_texts, n_train]
    return sims.max(dim=1).values.tolist()


def run(args) -> pd.DataFrame:
    bench_df = pd.read_csv(args.benchmark_csv)
    flat = _flatten_generated(bench_df)
    train_responses = _load_train_responses(Path(args.train_file))

    logger.info(
        "Scoring nearest-training-response similarity for %d generated responses against %d training responses...",
        len(flat), len(train_responses),
    )
    flat["nearest_train_response_similarity"] = nearest_neighbor_similarity(
        flat["text"].tolist(), train_responses, args.qc_model
    )
    flat["possible_memorization"] = flat["nearest_train_response_similarity"] >= args.threshold

    flagged = int(flat["possible_memorization"].sum())
    logger.info(
        "%d / %d (%.1f%%) generated responses are >= %.2f similarity to their nearest training response -- "
        "read these before trusting a 'generalized' result.",
        flagged, len(flat), 100 * flagged / len(flat), args.threshold,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flat.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)
    return flat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-csv", required=True, help="Output of benchmark_eval.py for the adapter being checked")
    ap.add_argument("--train-file", required=True, help="The matching condition's .train.jsonl from sft_dataset.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    ap.add_argument("--qc-model", default=DEFAULT_QC_MODEL)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
