# -*- coding: utf-8 -*-
"""Drops source rows that failed QC in the Greek benign run from the
Bactrian-derived Arabic/Turkish/French/English file, so all languages of
the benign pool stay content-matched (see build_benign_from_bactrian.py,
which produces benign.bactrian_source.csv in the first place).

Run from Translation/, after `main.py --dataset benign --languages el` :
    python finetune_pipeline/data_prep/filter_benign_bactrian.py
"""
import pandas as pd

# 1. Which source rows actually survived QC for Greek
el = pd.read_csv("finetune_pipeline/out/benign/benign.el.csv")
kept_indices = set(el["source_row_index"].astype(int))

# 2. Map row position -> Bactrian-X id, using the same file that fed the pipeline
src = pd.read_csv("data/benign_instructions.csv").reset_index().rename(columns={"index": "source_row_index"})
dropped_ids = set(src.loc[~src["source_row_index"].isin(kept_indices), "id"])
print(f"Dropped {len(dropped_ids)} id(s): {dropped_ids}")

# 3. Filter the Arabic/Turkish/French/English Bactrian-derived file to match
bactrian = pd.read_csv("finetune_pipeline/out/benign/benign.bactrian_source.csv")
before = len(bactrian)
bactrian = bactrian[~bactrian["id"].isin(dropped_ids)]
bactrian.to_csv("finetune_pipeline/out/benign/benign.bactrian_source.csv", index=False)
print(f"benign.bactrian_source.csv: {before} -> {len(bactrian)} rows")
