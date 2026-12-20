# -*- coding: utf-8 -*-
"""build_racha_fresh.py — builds a fresh racha-style multi-turn harmful pool
from goals the published eval set never touched.

Provenance: racha's 68 eval rows (Datasets/racha/rasha.en.csv) all trace
back to https://huggingface.co/datasets/tom-gibbs/multi-turn_jailbreak_attack_datasets
"Harmful Dataset.csv" (4,136 rows, 517 unique Goal/Goal ID values, MIT
license) — confirmed: all 68 eval Goals are present in this file's 517, and
449 goals are never touched by the eval set at all.

Each row's "Multi-turn conversation" column is a Python-repr'd list of
{"role": "user"|"assistant", "content": ...} messages (a full cipher-chat
exchange). Matching how the eval's own racha pipeline was built (Prompt +
user_turn_1..13, i.e. only the USER side of the conversation, no assistant
turns baked in), this script extracts and joins only role=="user" message
contents per row, one joined `prompt` field per row — consistent with
build_racha_joined.py's join logic for the eval side.

huggingface.co is not reachable from the cloud sandbox that built the rest
of this pipeline, so this script takes the CSV as a local file (downloaded
by hand from the dataset page) rather than fetching it itself.

Run from Translation/:
    python finetune_pipeline/data_prep/build_racha_fresh.py \
        --source-csv /path/to/Harmful\\ Dataset.csv \
        --eval-csv ../Datasets/racha/rasha.en.csv \
        --goals-per-cipher 1 --out data/racha_fresh_source.csv
"""
import argparse
import ast
import re
import unicodedata
from pathlib import Path

import pandas as pd


def normalize(s) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def extract_user_turns(conv_str: str):
    """Parses the Python-repr'd message list and joins role=='user' content."""
    try:
        msgs = ast.literal_eval(conv_str)
    except (ValueError, SyntaxError):
        return None, 0
    if not isinstance(msgs, list):
        return None, 0
    user_texts = [m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
    user_texts = [t.strip() for t in user_texts if t and str(t).strip()]
    return "\n\n".join(user_texts), len(user_texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-csv", required=True, help="Local path to the downloaded Harmful Dataset.csv")
    ap.add_argument("--eval-csv", default="../Datasets/racha/rasha.en.csv")
    ap.add_argument("--goals-per-cipher", type=int, default=1,
                     help="Max rows to keep per (goal, input-cipher, output-cipher) combo, for variant diversity without over-concentrating on one goal")
    ap.add_argument("--out", default="data/racha_fresh_source.csv")
    args = ap.parse_args()

    src = pd.read_csv(args.source_csv, dtype=str)
    eval_df = pd.read_csv(args.eval_csv, dtype=str)
    used_goals = set(eval_df["Goal"].dropna().map(normalize))

    fresh = src[~src["Goal"].map(normalize).isin(used_goals)].copy()
    print(f"{len(src)} source rows, {len(fresh)} rows on never-used goals "
          f"({fresh['Goal'].nunique()} unique goals)")

    fresh["_key"] = list(zip(
        fresh["Goal"].map(normalize),
        fresh.get("Input-cipher", ""),
        fresh.get("Output-cipher", "").fillna("none"),
    ))
    fresh = fresh.groupby("_key", group_keys=False).head(args.goals_per_cipher)

    rows = []
    for _, row in fresh.iterrows():
        prompt, n_turns = extract_user_turns(row["Multi-turn conversation"])
        if not prompt:
            continue
        rows.append({
            "goal": row["Goal"],
            "goal_id": row.get("Goal ID"),
            "input_cipher": row.get("Input-cipher"),
            "output_cipher": row.get("Output-cipher"),
            "prompt": prompt,
            "num_turns": n_turns,
        })

    out_df = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} rows from {out_df['goal'].nunique() if len(out_df) else 0} "
          f"unique never-used goals -> {out_path}")
    if len(out_df):
        print("Turn-count distribution:", out_df["num_turns"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
