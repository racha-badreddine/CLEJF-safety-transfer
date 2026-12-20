# -*- coding: utf-8 -*-
"""
config.py

DatasetConfig is the thin, declarative shape that each file under
pipelines/ fills in. main.py takes a DatasetConfig plus CLI flags and does
the actual work — pipelines themselves contain no translation/QC/refusal
logic, only per-dataset wiring.
"""

from dataclasses import dataclass
from typing import Optional

# Target languages translated for every harmful/benign dataset. Keys are
# ISO 639-1 codes matching googletrans and NLLBBackend.NLLB_LANG.
LANGS = {"tr": "Turkish", "ar": "Arabic", "fr": "French", "el": "Greek"}
SOURCE_LANG = "en"
SOURCE_LANG_NAME = "English"


@dataclass
class DatasetConfig:
    name: str                      # dataset slug, used in ids / source_dataset column / output filenames
    input_csv: str                 # path to the full source-pool CSV (not the 605-row eval CSV)
    prompt_column: str             # column holding the prompt/instruction text to translate
    type_value: str = "harmful"    # "harmful" or "benign" -> goes into the output "type" column

    id_column: Optional[str] = None            # use an existing stable id column instead of row position
    response_column: Optional[str] = None      # if the source already has a response (e.g. benign
                                                # instruction data), translate it instead of running refusal_gen

    # Exclusion of rows already used in the 605-prompt eval set (dataset-specific).
    # Provide exactly one of these two.
    used_keys_path: Optional[str] = None            # precomputed file of used ids/hashes, one per line
    used_keys_from_eval_csv: Optional[str] = None    # OR: derive the exclusion set from the eval CSV directly

    preserve_file: Optional[str] = None    # optional hard preserve-token list (one token per line)
    neutralize_brands: bool = True         # only relevant when generic_protection_only is False
    generic_protection_only: bool = False  # True for the benign pipeline: skip pair-splitting,
                                            # injection-span detection, brand neutralization, label-colon
