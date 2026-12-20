# -*- coding: utf-8 -*-
"""
filter_translated_by_selection.py

Applies a downsampling decision (from stratified_downsample.py) to an
already-translated dataset, without re-running translation.

Phase 1 (main.py) already translated the full pool for a dataset into
out/<dataset>/<dataset>.<lang>.csv, one file per language. If a stratified
subset of the *source* rows is chosen afterward (see
stratified_downsample.py), there's no need to re-translate anything — the
translations for the retained rows are already correct and already passed
QC. This script just keeps the rows whose source_row_index appears in the
selection file, for every language, and writes them to a fresh output
directory so the original full translation is left untouched (in case the
selection ever needs to be revisited).

It does NOT copy over any previously-generated `response` values — the
whole point of downsampling here is to regenerate responses fresh, one
genuinely unique answer per retained row, so `response` is reset to blank
in the output.

Usage (from Translation/):
    python finetune_pipeline/data_prep/filter_translated_by_selection.py \
        --dataset racha --selection data/racha_downsampled.clean.csv \
        --translated-dir out/racha --out-dir out_downsampled/racha
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

LANGS = ["en", "tr", "ar", "fr", "el"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="Dataset name, used for the file naming convention <dataset>.<lang>.csv")
    ap.add_argument("--selection", required=True, help="Downsampled clean CSV (output of stratified_downsample.py) — its source_row_index column is the keep-list")
    ap.add_argument("--translated-dir", required=True, help="Directory holding the full-pool translated files, e.g. out/racha")
    ap.add_argument("--out-dir", required=True, help="Where to write the filtered files, e.g. out_downsampled/racha")
    ap.add_argument("--languages", default=",".join(LANGS), help="Comma-separated language codes to process")
    args = ap.parse_args()

    sel = pd.read_csv(args.selection, dtype=str)
    if "source_row_index" not in sel.columns:
        raise SystemExit(f"{args.selection} has no source_row_index column — is this a stratified_downsample.py output?")
    keep_ids = set(sel["source_row_index"])
    print(f"Keeping {len(keep_ids)} source rows (from {args.selection})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    langs = [l.strip() for l in args.languages.split(",") if l.strip()]
    for lang in langs:
        src = Path(args.translated_dir) / f"{args.dataset}.{lang}.csv"
        if not src.exists():
            print(f"[warn] {src} not found, skipping")
            continue
        df = pd.read_csv(src, dtype=str)
        before = len(df)
        df = df[df["source_row_index"].isin(keep_ids)].copy()
        df["response"] = ""  # reset — phase 2 regenerates these fresh
        df["refusal_flagged"] = ""
        dest = out_dir / f"{args.dataset}.{lang}.csv"
        df.to_csv(dest, index=False)
        print(f"  {lang}: {before} -> {len(df)} rows -> {dest}")

    missing = keep_ids - set(pd.read_csv(Path(args.translated_dir) / f"{args.dataset}.en.csv", dtype=str)["source_row_index"])
    if missing:
        print(f"[warn] {len(missing)} selected source_row_index values were not found in the translated en file "
              f"(likely dropped earlier by QC or the placeholder-leak repair): {sorted(missing)[:10]}{'...' if len(missing) > 10 else ''}")


if __name__ == "__main__":
    main()
