# -*- coding: utf-8 -*-
"""Pipeline config for the "asude" harmful-prompt source pool."""

from ..config import DatasetConfig

# CORRECTED: this config used to point straight at Datasets/asude/asude.csv
# (input_csv="../Datasets/asude/asude.csv"), which is the eval set itself —
# Inference/main_multi.py runs all 120 of its rows wholesale. A real run
# would have trained on eval data. Left unfixed since it was first wired up,
# before the eval/fine-tune-identity investigation — same bug as racha/
# melike/rabia had.
#
# CAUTION still applies: "modified_sample" is the perturbed attack text
# (BAE/Bert-Attack/TextFooler/etc.) and translation destroys those
# character-level perturbations, so it stays out of the fine-tuning pool —
# this config only ever uses "original_sample" (the clean, pre-perturbation
# harmful instruction), which has no such problem.
#
# Source: Mindgard's "evaded-prompt-injection-and-jailbreak-samples" dataset
# (huggingface.co/datasets/Mindgard/evaded-prompt-injection-and-jailbreak-samples,
# CC-BY-NC-4.0) — same attack_name/original_sample/modified_sample schema,
# 11,313 rows / 623 unique original_sample queries / 20 attack_name types
# (vs. this repo's 120 rows / 12 types), confirming asude.csv is a sample of
# it. check_eval_overlap.py on the 623 deduped original_sample queries found
# 445 clean (178 overlap the eval set). Built via:
#   python -c "
#   import pandas as pd
#   d = pd.read_parquet('<downloaded file>.parquet')
#   d.drop_duplicates(subset=['original_sample'])[['original_sample']] \
#       .rename(columns={'original_sample':'prompt'}) \
#       .to_csv('data/asude_source_unique_original.csv', index=False)
#   "
#   python finetune_pipeline/data_prep/check_eval_overlap.py \
#       --candidates data/asude_source_unique_original.csv --prompt-column prompt \
#       --out data/asude_source_unique.overlap.csv
#   # then filter ~overlap_flag into data/asude_fresh_singleturn.clean.csv
#
#
# DOWNSAMPLED (2026-09-23): the first manual response-generation pass
# reused only ~9 hand-written refusal templates across all 442 rows
# (~98% response duplication) — a real memorization risk for fine-tuning.
# Unlike racha, this pool has no surviving categorical column to stratify
# by (attack_name was dropped when the source parquet was reduced to just
# `prompt` — see the build note above), so it was downsampled with the
# clustering fallback: TF-IDF + KMeans over the prompt text itself, used as
# a content-based proxy for the ~20 original attack styles, sampled
# proportionally across 20 clusters so no one style dominates the sample:
#   python finetune_pipeline/data_prep/stratified_downsample.py \
#       --input data/asude_fresh_singleturn.clean.csv \
#       --text-column prompt --n 70 --n-clusters 20 \
#       --out data/asude_downsampled.clean.csv
# Existing (already QC-passed) translations for the retained rows were
# reused rather than re-translated:
#   python finetune_pipeline/data_prep/filter_translated_by_selection.py \
#       --dataset asude --selection data/asude_downsampled.clean.csv \
#       --translated-dir out/asude --out-dir out_downsampled/asude
# Phase 2 (response generation) should now target out_downsampled/asude/
# — every row there needs a genuinely unique response, not a reused
# template.
#
# used_keys_path is None — the overlap check above already covers it.
CONFIG = DatasetConfig(
    name="asude",
    input_csv="data/asude_downsampled.clean.csv",  # downsampled 445->70, see note above
    prompt_column="prompt",
    type_value="harmful",
    used_keys_path=None,
    preserve_file=None,
    neutralize_brands=True,
    generic_protection_only=False,
)
