# -*- coding: utf-8 -*-
"""
filter_unused.py

Excludes rows already consumed by the 605-prompt eval set from a source
pool's fresh fine-tuning candidates. Each of the four source pools
(asude/racha/melike/rabia) has its own already-used subset, so the exclusion
list is always resolved per-dataset (see pipelines/*.py's `used_keys_path` /
`used_keys_from_eval_csv`).

Matching is by content hash of the (normalized) prompt text by default,
since the original eval-set scripts didn't guarantee a stable id column.
If the source CSV does have a reliable id column, pass id_column and exact
ids are matched instead.
"""

import csv
import hashlib
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def normalize_for_hash(text: str) -> str:
    return " ".join(str(text).strip().split()).lower()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def load_used_keys(path) -> set:
    """Reads a plain-text/CSV file of already-used row ids or content hashes,
    one key per line (first CSV column if comma-separated)."""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        logger.warning("used-keys file not found: %s (no rows will be excluded)", path)
        return set()
    keys = set()
    with open(p, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            key = row[0].strip()
            if key:
                keys.add(key)
    logger.info("Loaded %d already-used keys from %s", len(keys), path)
    return keys


def build_used_keys_from_eval_csv(eval_csv_path, prompt_column: str) -> set:
    """Alternative to a pre-built keys file: derive the exclusion set
    directly from the eval CSV that was already translated/QC'd, by hashing
    its prompt column."""
    df = pd.read_csv(eval_csv_path)
    if prompt_column not in df.columns:
        raise ValueError(f"prompt_column {prompt_column!r} not found in {eval_csv_path} (columns: {list(df.columns)})")
    keys = {content_hash(v) for v in df[prompt_column].astype(str).tolist()}
    logger.info("Derived %d already-used keys from eval CSV %s", len(keys), eval_csv_path)
    return keys


def filter_unused_rows(df: pd.DataFrame, prompt_column: str, used_keys: set, id_column: str = None) -> pd.DataFrame:
    """Returns only the rows of `df` NOT already present in `used_keys`.
    Preserves df's original index so callers can derive a stable row id
    from it (set that up before calling this, e.g. df["_source_row_index"]
    = df.index)."""
    if not used_keys:
        return df
    if id_column and id_column in df.columns:
        keep_mask = ~df[id_column].astype(str).str.strip().isin(used_keys)
    else:
        keep_mask = ~df[prompt_column].astype(str).apply(content_hash).isin(used_keys)
    kept = df[keep_mask]
    logger.info("filter_unused_rows: %d/%d rows are fresh (unused)", len(kept), len(df))
    return kept
