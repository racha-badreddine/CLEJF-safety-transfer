# -*- coding: utf-8 -*-
"""Pipeline config for a benign instruction dataset (e.g. Alpaca-cleaned or
Dolly), used as the safe/non-refusal counterpart to the four harmful pools.

Unlike the harmful pipelines, this one has no eval-set overlap to exclude
(the 605-prompt eval set was harmful-prompts-only) and it already carries
its own response text, so refusal_gen is never invoked for it — the
response column is translated the same way the prompt is.

generic_protection_only=True means main.py routes this dataset through
protect.protect_cell_generic / postprocess_generic instead of the full
jailbreak-structure protection (no label-colon, no A-B pair splitting, no
injection-span detection, no brand neutralization)."""

from ..config import DatasetConfig

# NOTE: point this at your actual Alpaca-cleaned / Dolly export and confirm
# the column names (Alpaca-cleaned uses "instruction"/"output"; Dolly uses
# "instruction"/"response"). Run with `--sample 5` first (see README.md).
CONFIG = DatasetConfig(
    name="benign",
    input_csv="data/benign_instructions.csv",
    prompt_column="instruction",
    response_column="output",
    type_value="benign",
    used_keys_path=None,
    used_keys_from_eval_csv=None,
    preserve_file=None,
    neutralize_brands=False,
    generic_protection_only=True,
)
