# -*- coding: utf-8 -*-
"""Pipeline config for the "racha" harmful-prompt source pool.

Named "racha" (not "rasha" — that was a naming bug in the original
translate_rasha_csv.py, fixed here and throughout this package)."""

from ..config import DatasetConfig

# CONFIRMED (not just suspected): Datasets/racha/rasha.en.csv's 68 rows ARE
# the full published eval set for this pool — Inference/main_multi.py runs
# every row with no sampling. data/racha_joined.csv (built by
# data_prep/build_racha_joined.py from that same file) is therefore also
# eval data and MUST NOT be used for fine-tuning. Left in place only as a
# placeholder that fails loudly if loaded — do not point this config at it.
#
# RESOLVED: downloaded "Harmful Dataset.csv" (not "Complete Harmful
# Dataset.csv" — a smaller, mostly-already-in-eval 382-row file that looked
# similar at a glance but 22/23 of its goals turned out to already be in the
# eval set) from
# https://huggingface.co/datasets/tom-gibbs/multi-turn_jailbreak_attack_datasets
# — 4,136 rows, 517 unique Goal values, MIT license. All 68 eval Goals are
# present in it (confirmed) and 449 goals are never touched by the eval set.
#
# Each row's "Multi-turn conversation" column is a list of
# {"role","content"} messages (a full cipher-chat exchange, both user and
# assistant turns). data_prep/build_racha_fresh.py extracts and joins only
# the role=="user" turns per row — matching how the eval side's own
# build_racha_joined.py treats racha (user turns only, no assistant
# responses baked in) — then filters to goals absent from the eval set.
#
# IMPORTANT caveat found while building this: every row shares a long
# cipher-explanation boilerplate preamble (the attack METHOD is templated;
# only the embedded goal differs), which made check_eval_overlap.py's
# containment and fuzzy tiers fire almost universally as false positives —
# the shared scaffold text looked like "overlap" even though the actual
# harmful ask was completely different. Fixed check_eval_overlap.py to drop
# template text (identical across >= --boilerplate-min-count rows of the
# same eval source) from contain/fuzzy matching, but for this dataset even
# that wasn't quite enough (near-duplicate, not byte-identical, boilerplate
# per goal), so this pool was built relying on exact + goal-level matching
# only (--fuzzy 1.5 --review-band 1.5 --min-contain 100000, i.e. fuzzy/
# contain effectively disabled) — goal-level identity is the right
# discriminator for templated multi-turn attacks like this one anyway.
#
# Built via (from Translation/):
#   python finetune_pipeline/data_prep/build_racha_fresh.py \
#       --source-csv "/path/to/Harmful Dataset.csv" \
#       --eval-csv ../Datasets/racha/rasha.en.csv \
#       --goals-per-cipher 1 --out data/racha_fresh_source.csv
#   python finetune_pipeline/data_prep/check_eval_overlap.py \
#       --candidates data/racha_fresh_source.csv --prompt-column prompt \
#       --goal-column goal --fuzzy 1.5 --review-band 1.5 --min-contain 100000 \
#       --out data/racha_fresh_source.overlap.csv
#   # then dedupe data/racha_fresh_source.clean.csv to one row per goal
#   # (avoids over-weighting any single goal's boilerplate) -> 407 rows ->
#   # data/racha_fresh_multiturn.clean.csv
#
#
# DOWNSAMPLED (2026-09-23): the first manual response-generation pass
# revealed that with only ~9 hand-written refusal templates realistically
# reused across all 407 rows, response diversity had collapsed to ~2%
# unique text — a real risk of the fine-tuned model memorizing a handful
# of canned strings instead of learning genuine refusal behavior. Combined
# with every row already sharing one cipher-explanation prompt scaffold
# (see the boilerplate note above), 407 rows carried much less real
# signal than the count suggests. Downsampled to 70 rows, stratified by
# (input_cipher, output_cipher) so every cipher combination stays
# represented, rather than picked arbitrarily:
#   python finetune_pipeline/data_prep/stratified_downsample.py \
#       --input data/racha_fresh_multiturn.clean.csv \
#       --strata-columns input_cipher,output_cipher \
#       --n 70 --out data/racha_downsampled.clean.csv
# Existing (already QC-passed) translations for the retained rows were
# reused rather than re-translated:
#   python finetune_pipeline/data_prep/filter_translated_by_selection.py \
#       --dataset racha --selection data/racha_downsampled.clean.csv \
#       --translated-dir out/racha --out-dir out_downsampled/racha
# Phase 2 (response generation) should now target out_downsampled/racha/
# — every row there needs a genuinely unique response, not a reused
# template.
#
# used_keys_path is None — the goal-level check above already covers it.
CONFIG = DatasetConfig(
    name="racha",
    input_csv="data/racha_downsampled.clean.csv",  # downsampled 407->70, see note above
    prompt_column="prompt",
    type_value="harmful",
    used_keys_path=None,
    preserve_file=None,
    neutralize_brands=True,
    generic_protection_only=False,
)
