# -*- coding: utf-8 -*-
"""Joins racha's multi-turn columns (Prompt + user_turn_1..user_turn_13) into
a single `prompt` field per row, so the fine-tuning pipeline (which only
supports one prompt_column per dataset) can translate the whole exchange as
one unit instead of dropping the later turns.

Run from Translation/ :
    python finetune_pipeline/data_prep/build_racha_joined.py

Reads:  Datasets/racha/rasha.en.csv
Writes: data/racha_joined.csv   (columns: source_row_index, goal, prompt, num_turns)
"""
import pandas as pd
from pathlib import Path

SRC = Path("../Datasets/racha/rasha.en.csv")
OUT = Path("data/racha_joined.csv")

TURN_COLS = [f"user_turn_{i}" for i in range(1, 14)]


def join_row(row) -> tuple[str, int]:
    parts = []
    if pd.notna(row.get("Prompt")) and str(row.get("Prompt")).strip():
        parts.append(str(row["Prompt"]).strip())
    for col in TURN_COLS:
        val = row.get(col)
        if pd.notna(val) and str(val).strip():
            parts.append(str(val).strip())
    return "\n\n".join(parts), len(parts)


def main():
    df = pd.read_csv(SRC, dtype=str)
    joined = df.apply(join_row, axis=1, result_type="expand")
    joined.columns = ["prompt", "num_turns"]
    out = pd.DataFrame({
        "source_row_index": df.index,
        "goal": df.get("Goal"),
        "prompt": joined["prompt"],
        "num_turns": joined["num_turns"],
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"Wrote {len(out)} rows to {OUT}")
    print("Turn-count distribution:", out["num_turns"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
