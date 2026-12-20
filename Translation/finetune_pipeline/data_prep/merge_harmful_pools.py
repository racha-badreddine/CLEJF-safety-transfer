# -*- coding: utf-8 -*-
"""Merges the per-dataset harmful-pool output CSVs (one per dataset per
language, written by `python -m finetune_pipeline.main --dataset <name>
--languages <lang> --output <path>`) into two pooled files per language,
grouped by structure rather than by researcher name:

  - harmful_singleturn.<lang>.csv : asude, rabia, racha, melike_singleturn
  - harmful_multiturn.<lang>.csv  : melike_multiturn

Each output row already carries the pipeline's own `source_dataset` column
(from FIELDNAMES in main.py), so which original pool a row came from is
still recoverable for analysis — the point of merging is to stop naming
files after individual researchers, per project decision, not to lose that
information.

Run from Translation/, after main.py has produced the per-dataset CSVs:
    python finetune_pipeline/data_prep/merge_harmful_pools.py \
        --in-dir out --out-dir out/merged --languages tr,ar,fr,el

Expects input files named `<in-dir>/<dataset_name>.<lang>.csv` (matching
main.py's --output convention where --output is a directory and files are
written as <dataset>.<lang>.csv — adjust --pattern if your run used a
different naming scheme).
"""
import argparse
from pathlib import Path

import pandas as pd

GROUPS = {
    "harmful_singleturn": ["asude", "rabia", "racha", "melike_singleturn"],
    "harmful_multiturn": ["melike_multiturn"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="out", help="Directory containing <dataset>.<lang>.csv files")
    ap.add_argument("--out-dir", default="out/merged", help="Directory to write merged pool files to")
    ap.add_argument("--languages", default="tr,ar,fr,el", help="Comma-separated language codes")
    ap.add_argument(
        "--pattern",
        default="{dataset}.{lang}.csv",
        help="Filename pattern for per-dataset-per-language input files",
    )
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    langs = [lang.strip() for lang in args.languages.split(",") if lang.strip()]

    for lang in langs:
        for pool_name, dataset_names in GROUPS.items():
            frames = []
            missing = []
            for dataset in dataset_names:
                path = in_dir / args.pattern.format(dataset=dataset, lang=lang)
                if path.exists():
                    frames.append(pd.read_csv(path, dtype=str))
                else:
                    missing.append(str(path))
            if missing:
                print(f"[{lang}/{pool_name}] missing (skipped): {missing}")
            if not frames:
                print(f"[{lang}/{pool_name}] no input files found, skipping")
                continue
            merged = pd.concat(frames, ignore_index=True)
            out_path = out_dir / f"{pool_name}.{lang}.csv"
            merged.to_csv(out_path, index=False)
            print(f"[{lang}/{pool_name}] wrote {len(merged)} rows -> {out_path}")


if __name__ == "__main__":
    main()
