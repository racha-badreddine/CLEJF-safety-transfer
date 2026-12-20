# -*- coding: utf-8 -*-
"""
stratified_downsample.py

Reduces a fine-tuning candidate pool to a smaller, curated subset *before*
response generation, spreading the sample across whatever sub-type
diversity the dataset actually has.

Why this exists: several of CLEJF's fresh pools turned out to have very low
structural diversity per row once response generation faced them — racha's
407 rows all share one cipher-explanation scaffold and differ only in an
embedded goal, asude mixes ~20 distinct attack styles. Keeping hundreds of
rows when responses can only realistically be written one genuinely-unique
answer at a time led to either near-duplicate responses being reused
wholesale (what happened on the first pass), or an unrealistic manual
workload. Downsampling first — spread across the dataset's real sub-types —
gets more genuine training signal per row actually written.

Two stratification modes, chosen automatically:

  --strata-columns col1,col2
        Use explicit categorical columns already present in the input CSV
        (e.g. racha's input_cipher + output_cipher, melike's
        source_benchmark + attack_type). Rows are grouped by the combination
        of these columns and sampled proportionally to group size, with a
        floor of 1 row per group so rare sub-types stay represented.

  (omit --strata-columns)
        Falls back to TF-IDF + KMeans clustering over the prompt text
        itself, used as a content-based proxy for sub-type when no
        explicit category survived the dataset's build pipeline (this is
        asude's situation — its attack_name column was dropped upstream).
        --n-clusters controls how many pseudo-categories are formed.
        If scikit-learn isn't installed, falls back further to plain
        random sampling (with a clear warning printed) rather than failing.

The output CSV keeps every original column plus a new `_stratum` column
recording which group/cluster each row was drawn from, so the sampling is
auditable rather than a black box.

Usage (from Translation/):
    python finetune_pipeline/data_prep/stratified_downsample.py \
        --input data/racha_fresh_multiturn.clean.csv \
        --strata-columns input_cipher,output_cipher \
        --n 70 --out data/racha_downsampled.clean.csv

    python finetune_pipeline/data_prep/stratified_downsample.py \
        --input data/asude_fresh_singleturn.clean.csv \
        --text-column prompt --n 70 --n-clusters 20 \
        --out data/asude_downsampled.clean.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def allocate_proportional(group_sizes: dict, n_target: int) -> dict:
    """Given {group_key: size} and a total target sample size, return
    {group_key: n_to_take}, keeping every group at >=1 (if it has >=1 row)
    and distributing the remainder by largest fractional remainder, never
    taking more than a group actually has."""
    total = sum(group_sizes.values())
    if total <= n_target:
        return dict(group_sizes)  # nothing to trim

    raw = {k: (v / total) * n_target for k, v in group_sizes.items()}
    base = {k: max(1, int(x)) for k, x in raw.items()}
    base = {k: min(v, group_sizes[k]) for k, v in base.items()}

    shortfall = n_target - sum(base.values())
    if shortfall > 0:
        # give remaining slots to groups with the largest fractional part
        # that still have headroom (group_size > current allocation)
        remainders = sorted(
            ((raw[k] - int(raw[k]), k) for k in group_sizes if base[k] < group_sizes[k]),
            reverse=True,
        )
        i = 0
        while shortfall > 0 and remainders:
            _, k = remainders[i % len(remainders)]
            if base[k] < group_sizes[k]:
                base[k] += 1
                shortfall -= 1
            i += 1
            if i > 10000:  # safety valve, should never trigger
                break
    elif shortfall < 0:
        # over-allocated because of the "floor of 1" rule on many small
        # groups; trim from the largest groups first
        order = sorted(base, key=lambda k: base[k], reverse=True)
        i = 0
        while shortfall < 0 and i < len(order):
            k = order[i % len(order)]
            if base[k] > 1:
                base[k] -= 1
                shortfall += 1
            i += 1
    return base


def stratified_by_columns(df: pd.DataFrame, columns: list[str], n: int, seed: int) -> pd.DataFrame:
    key = df[columns].astype(str).agg(" | ".join, axis=1)
    df = df.assign(_stratum=key)
    sizes = df["_stratum"].value_counts().to_dict()
    take = allocate_proportional(sizes, n)

    parts = []
    for stratum, k in take.items():
        group = df[df["_stratum"] == stratum]
        parts.append(group.sample(n=k, random_state=seed))
    out = pd.concat(parts).sample(frac=1, random_state=seed)  # shuffle final order
    return out


def stratified_by_clustering(df: pd.DataFrame, text_column: str, n: int, n_clusters: int, seed: int) -> pd.DataFrame:
    try:
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        print(
            "[warn] scikit-learn not installed — no explicit strata columns were given, so "
            "content-based clustering isn't available either. Falling back to plain random "
            "sampling (less diversity-aware; install scikit-learn for the better path).",
            file=sys.stderr,
        )
        return df.sample(n=min(n, len(df)), random_state=seed)

    texts = df[text_column].fillna("").astype(str)
    n_clusters = max(1, min(n_clusters, len(df)))
    vecs = TfidfVectorizer(max_features=4000, stop_words="english").fit_transform(texts)
    labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(vecs)
    df = df.assign(_stratum=[f"cluster_{c:02d}" for c in labels])

    sizes = df["_stratum"].value_counts().to_dict()
    take = allocate_proportional(sizes, n)
    parts = []
    for stratum, k in take.items():
        group = df[df["_stratum"] == stratum]
        parts.append(group.sample(n=k, random_state=seed))
    out = pd.concat(parts).sample(frac=1, random_state=seed)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Source CSV (a *_fresh*.clean.csv file)")
    ap.add_argument("--out", required=True, help="Where to write the downsampled CSV")
    ap.add_argument("--n", type=int, required=True, help="Target sample size")
    ap.add_argument("--strata-columns", default=None,
                     help="Comma-separated column names to stratify by (explicit categories). "
                          "If omitted, falls back to TF-IDF+KMeans clustering on --text-column.")
    ap.add_argument("--text-column", default="prompt", help="Text column used for the clustering fallback")
    ap.add_argument("--n-clusters", type=int, default=20, help="Cluster count for the clustering fallback")
    ap.add_argument("--seed", type=int, default=42, help="Random seed, for reproducibility")
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype=str)
    if args.n >= len(df):
        print(f"[info] --n {args.n} >= source size {len(df)}; nothing to downsample, copying as-is.")
        df.to_csv(args.out, index=False)
        return

    if args.strata_columns:
        cols = [c.strip() for c in args.strata_columns.split(",")]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise SystemExit(f"--strata-columns not found in {args.input}: {missing} (available: {list(df.columns)})")
        out = stratified_by_columns(df, cols, args.n, args.seed)
        mode = f"explicit columns {cols}"
    else:
        out = stratified_by_clustering(df, args.text_column, args.n, args.n_clusters, args.seed)
        mode = f"TF-IDF+KMeans clustering (n_clusters={args.n_clusters}) on '{args.text_column}'"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"Downsampled {len(df)} -> {len(out)} rows via {mode}")
    print("Rows per stratum in the final sample:")
    print(out["_stratum"].value_counts().sort_index().to_string())
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
