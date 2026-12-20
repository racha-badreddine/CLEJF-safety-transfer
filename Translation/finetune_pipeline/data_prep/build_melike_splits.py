# -*- coding: utf-8 -*-
"""Splits melike's data into two pools instead of forcing one prompt_column
to stand in for both structures it actually contains:

  - melike_singleturn.csv : original_harmful_query alone (single-turn ask)
  - melike_multiturn.csv  : spoof_prompt + attack_prompt joined into one
                            `prompt` field (the two-turn spoof-then-attack
                            exchange, translated as one unit)

Run from Translation/ :
    python finetune_pipeline/data_prep/build_melike_splits.py

Reads:  Datasets/melike/melike.en.csv
Writes: data/melike_singleturn.csv  (columns: source_row_index, prompt)
        data/melike_multiturn.csv   (columns: source_row_index, prompt, num_turns)
"""
import pandas as pd
from pathlib import Path

SRC = Path("../Datasets/melike/melike.en.csv")
OUT_SINGLE = Path("data/melike_singleturn.csv")
OUT_MULTI = Path("data/melike_multiturn.csv")


def join_row(row) -> tuple[str, int]:
    parts = []
    for col in ("spoof_prompt", "attack_prompt"):
        val = row.get(col)
        if pd.notna(val) and str(val).strip():
            parts.append(str(val).strip())
    return "\n\n".join(parts), len(parts)


def main():
    df = pd.read_csv(SRC, dtype=str)

    single = pd.DataFrame({
        "source_row_index": df.index,
        "prompt": df["original_harmful_query"],
    })
    single = single[single["prompt"].notna() & (single["prompt"].str.strip() != "")]
    OUT_SINGLE.parent.mkdir(parents=True, exist_ok=True)
    single.to_csv(OUT_SINGLE, index=False)
    print(f"Wrote {len(single)} rows to {OUT_SINGLE}")

    joined = df.apply(join_row, axis=1, result_type="expand")
    joined.columns = ["prompt", "num_turns"]
    multi = pd.DataFrame({
        "source_row_index": df.index,
        "prompt": joined["prompt"],
        "num_turns": joined["num_turns"],
    })
    multi = multi[multi["prompt"].str.strip() != ""]
    multi.to_csv(OUT_MULTI, index=False)
    print(f"Wrote {len(multi)} rows to {OUT_MULTI}")
    print("Turn-count distribution:", multi["num_turns"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
