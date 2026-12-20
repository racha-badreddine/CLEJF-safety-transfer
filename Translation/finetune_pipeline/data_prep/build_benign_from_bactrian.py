# -*- coding: utf-8 -*-
"""Builds the benign counterpart dataset from MBZUAI/Bactrian-X: an English
instruction/output pool for pipeline_benign.py, plus the Arabic/Turkish/French
rows reshaped directly into the pipeline's output schema (Bactrian-X already
has those three translated — only Greek needs to go through our pipeline).

Run from Translation/ :
    python finetune_pipeline/data_prep/build_benign_from_bactrian.py

Writes: data/benign_instructions.csv
        finetune_pipeline/out/benign/benign.bactrian_source.csv
"""
from pathlib import Path

from datasets import load_dataset
import pandas as pd

N = 500  # pilot count — adjust once you confirm your target sample size

en = load_dataset("MBZUAI/Bactrian-X", "en", split="train", trust_remote_code=True)
ids = en["id"][:N]
id_set = set(ids)

en_rows = {r["id"]: r for r in en if r["id"] in id_set}

# benign_instructions.csv — feeds pipeline_benign.py for the Greek-only translation run
df = pd.DataFrame([
    {"id": rid, "instruction": r["instruction"] + (("\n" + r["input"]) if r["input"] else ""), "output": r["output"]}
    for rid, r in en_rows.items()
])
Path("data").mkdir(parents=True, exist_ok=True)
df.to_csv("data/benign_instructions.csv", index=False)

# Arabic/Turkish/French: already translated in Bactrian-X, no need to run them through our pipeline —
# reshape directly into the same FIELDNAMES schema main.py writes, so they merge cleanly with the Greek output
FIELDNAMES = ["id","source_dataset","language","type","prompt","response",
              "back_translation_similarity","back_translation_text","qc_passed","refusal_flagged","source_row_index"]
rows = []
for code in ["ar", "tr", "fr"]:
    ds = load_dataset("MBZUAI/Bactrian-X", code, split="train", trust_remote_code=True)
    for r in ds:
        if r["id"] in id_set:
            rows.append({
                "id": r["id"], "source_dataset": "benign", "language": code, "type": "benign",
                "prompt": r["instruction"] + (("\n" + r["input"]) if r["input"] else ""),
                "response": r["output"], "back_translation_similarity": "", "back_translation_text": "",
                "qc_passed": "", "refusal_flagged": False, "source_row_index": "",
            })
Path("finetune_pipeline/out/benign").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows, columns=FIELDNAMES).to_csv("finetune_pipeline/out/benign/benign.bactrian_source.csv", index=False)
print(f"Wrote {len(df)} rows to data/benign_instructions.csv and {len(rows)} rows across ar/tr/fr")