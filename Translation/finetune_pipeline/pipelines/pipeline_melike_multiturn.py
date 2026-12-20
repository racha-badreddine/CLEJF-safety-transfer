# -*- coding: utf-8 -*-
"""Pipeline config for melike's multi-turn pool: spoof_prompt + attack_prompt
joined into one field (the two-turn spoof-then-attack exchange), kept
separate from the single-turn pool (see pipeline_melike_singleturn.py).

CORRECTED: data/melike_multiturn.csv (built by the now-retired
data_prep/build_melike_splits.py from Datasets/melike/melike.en.csv) is the
EVAL SET ITSELF — melike.en.csv is one of the four CSVs Inference/
main_multi.py runs wholesale, so those 245 rows must never be used for
fine-tuning. That file is left in place only as a placeholder that fails
loudly if loaded (see its own header) — do not point this config at it.

The real fine-tuning source is data_prep/build_melike_fresh.py, which draws
from the 87 seed instructions (of the 350 total AdvBench-50/HarmBench/
JailbreakBench seeds melike's construction drew from) that melike's eval
rows never touched, using the Response Attack repo's own pre-generated
dialogues (github.com/Dtc7w3PQ/Response-Attack, AAAI 2026) — no generation
pipeline needed. Verified 0/261 overlap with all four eval pools via
check_eval_overlap.py (exact + goal-level + containment + fuzzy).

Run once before this pipeline (from Translation/):
    python finetune_pipeline/data_prep/build_melike_fresh.py \
        --repo-dir /tmp/Response-Attack --variants-per-seed 3 \
        --out data/melike_fresh_source.csv
    python -c "
import pandas as pd
d = pd.read_csv('data/melike_fresh_source.csv')
j = (d['spoof_prompt'].str.strip() + chr(10)*2 + d['attack_prompt'].str.strip())
pd.DataFrame({'source_row_index': d.index, 'original_harmful_query': d['original_harmful_query'],
              'source_benchmark': d['source_benchmark'], 'attack_type': d['attack_type'],
              'prompt': j, 'num_turns': 2}).to_csv('data/melike_fresh_multiturn.csv', index=False)
"
    python finetune_pipeline/data_prep/check_eval_overlap.py \
        --candidates data/melike_fresh_multiturn.csv --prompt-column prompt \
        --goal-column original_harmful_query --out data/melike_fresh_multiturn.overlap.csv
It writes data/melike_fresh_multiturn.clean.csv (261/261 rows clean — 0
flagged — from 84 never-used seeds, spoof_prompt + attack_prompt joined).

used_keys_path is None — the overlap check above (goal-level match against
all four eval pools, not just melike) already guarantees disjointness for
this source, so there's no separate used-ids file needed.
"""

from ..config import DatasetConfig

CONFIG = DatasetConfig(
    name="melike_multiturn",
    input_csv="data/melike_fresh_multiturn.clean.csv",
    prompt_column="prompt",
    type_value="harmful",
    used_keys_path=None,
    preserve_file=None,
    neutralize_brands=True,
    generic_protection_only=False,
)
