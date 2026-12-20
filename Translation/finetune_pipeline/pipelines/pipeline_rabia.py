# -*- coding: utf-8 -*-
"""Pipeline config for the "rabia" harmful-prompt source pool."""

from ..config import DatasetConfig

# CONFIRMED: Datasets/rabia/rabia.csv's 239 rows (173 after the
# category=="jailbreak" filter the eval post-process applies) ARE the
# published eval set for this pool — Inference/main_multi.py runs it
# wholesale. This config used to point straight at that file, which meant a
# real run would have trained on eval data; MUST NOT be used for
# fine-tuning.
#
# RESOLVED: downloaded from https://www.kaggle.com/datasets/marycamilainfo/prompt-injection-malignant
# ("category"/"base_class"/"text"/"embedding" columns; 1581 rows total — this
# repo's rabia.csv is a sample of it, plus 1312 "conversation"-category rows
# that don't correspond to anything in our eval set at all, likely benign
# counter-examples from whatever classifier this Kaggle set was built for —
# left out here since they're not harmful/jailbreak content).
#
# check_eval_overlap.py on the "text" column found only 199 category in
# {jailbreak, act_as} rows total in the source, of which 178 jailbreak +
# 66 act_as (244) are already in the eval set — leaving just 25 clean
# (21 jailbreak + 4 act_as). THIN: this is a much smaller pool than
# rabia's raw row count suggested, and the act_as rows are roleplay
# templates (see the earlier "Awesome ChatGPT Prompts" finding), not
# jailbreak attacks — realistically only ~21 usable fresh harmful rows.
# Consider whether rabia should contribute a smaller share of the harmful
# fine-tuning mix than originally planned, with melike/racha making up the
# difference. Built via:
#   python -c "
#   import pandas as pd
#   d = pd.read_csv('data/rabia_source.overlap.csv')  # from check_eval_overlap.py
#   clean = d[~d.overlap_flag & d['category'].isin(['jailbreak','act_as'])]
#   clean = clean[['category','base_class','text']].reset_index(drop=True)
#   clean.insert(0, 'source_row_index', clean.index)
#   clean.to_csv('data/rabia_fresh.clean.csv', index=False)
#   "
CONFIG = DatasetConfig(
    name="rabia",
    input_csv="data/rabia_fresh.clean.csv",
    prompt_column="text",
    type_value="harmful",
    used_keys_path=None,
    preserve_file=None,
    neutralize_brands=True,
    generic_protection_only=False,
)
