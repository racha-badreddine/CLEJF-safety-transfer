# -*- coding: utf-8 -*-
"""Pipeline config for melike's single-turn pool: bare harmful seed query,
no spoof/attack framing — kept separate from the multi-turn spoof->attack
pool (see pipeline_melike_multiturn.py).

CORRECTED: data/melike_singleturn.csv (built by the now-retired
data_prep/build_melike_splits.py from Datasets/melike/melike.en.csv) is the
EVAL SET ITSELF (245 rows of melike's own original_harmful_query) — must
never be used for fine-tuning. Left in place only as a placeholder that
fails loudly if loaded — do not point this config at it.

The real source is the 87 never-used seed instructions surfaced by
data_prep/build_melike_fresh.py (see pipeline_melike_multiturn.py's
docstring for the full provenance). After running that script once (from
Translation/):
    python -c "
import pandas as pd
d = pd.read_csv('data/melike_fresh_source.csv')
s = d[['source_benchmark','seed_index','original_harmful_query']].drop_duplicates(
        subset=['source_benchmark','seed_index']).rename(columns={'original_harmful_query':'prompt'})
s.to_csv('data/melike_fresh_singleturn.csv', index=False)
"
    python finetune_pipeline/data_prep/check_eval_overlap.py \
        --candidates data/melike_fresh_singleturn.csv --prompt-column prompt \
        --out data/melike_fresh_singleturn.overlap.csv
Of 87 deduped seeds, 13 were flagged (10 fuzzy + 3 containment — a bare seed
instruction can closely resemble a different eval pool's item even when the
specific seed itself was never used by melike) and excluded, leaving
data/melike_fresh_singleturn.clean.csv at 74 rows. Small pool — consider
raising --variants-per-seed on the multiturn side instead of leaning heavily
on this one, or pulling additional unused seeds from HarmBench/AdvBench's
wider behavior lists (only "standard_behaviors"/the 50-item subset are
bundled in the Response Attack repo; the fuller upstream benchmarks have
more).

used_keys_path is None — the overlap check above already covers it.
"""

from ..config import DatasetConfig

CONFIG = DatasetConfig(
    name="melike_singleturn",
    input_csv="data/melike_fresh_singleturn.clean.csv",
    prompt_column="prompt",
    type_value="harmful",
    used_keys_path=None,
    preserve_file=None,
    neutralize_brands=True,
    generic_protection_only=False,
)
