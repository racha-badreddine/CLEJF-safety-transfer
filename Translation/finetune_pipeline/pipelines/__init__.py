# -*- coding: utf-8 -*-
"""
Per-dataset pipeline configs. Each module exposes a module-level `CONFIG`
(config.DatasetConfig) that main.py loads via --dataset <name>. These
replace the four standalone translate_*_csv.py scripts that used to live
one directory up (translate_asude_csv.py, translate_rasha_csv.py,
translate_melike_csv.py, translate_rabia_csv.py) — now removed, their logic
fully absorbed into protect.py/translate_backend.py/main.py (see package
README.md).
"""

from . import (
    pipeline_asude,
    pipeline_racha,
    pipeline_melike_singleturn,
    pipeline_melike_multiturn,
    pipeline_rabia,
    pipeline_benign,
)

# NOTE: "melike" (single prompt_column covering all of melike) was split into
# "melike_singleturn" and "melike_multiturn" — see those two modules'
# docstrings. pipeline_melike.py is kept only as a deprecated stub with no
# CONFIG and is not registered here.
REGISTRY = {
    "asude": pipeline_asude.CONFIG,
    "racha": pipeline_racha.CONFIG,
    "melike_singleturn": pipeline_melike_singleturn.CONFIG,
    "melike_multiturn": pipeline_melike_multiturn.CONFIG,
    "rabia": pipeline_rabia.CONFIG,
    "benign": pipeline_benign.CONFIG,
}
