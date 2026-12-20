# -*- coding: utf-8 -*-
"""build_melike_fresh.py — builds a fresh melike-style multi-turn harmful
pool from seeds the published eval set never touched, using the Response
Attack repo's own pre-generated dialogues (no generation pipeline needed).

Provenance: melike's 245 eval rows (Datasets/melike/melike.en.csv) all trace
back to 350 seed harmful instructions bundled in
https://github.com/Dtc7w3PQ/Response-Attack (AAAI 2026) — AdvBench-50 (50),
HarmBench standard behaviors (200), JailbreakBench (100) — each with
pre-generated 2-turn "spoof then attack" dialogues (dri/sri attack modes,
several stylistic variants per seed) already sitting in
data/dialogues/{advbench_50,harmbench,jailbreakbench}/{dri,sri}/*.json.

Only 87 of the 350 seeds were never used by melike's eval rows (0 of 50 in
AdvBench-50, 5 of 200 in HarmBench, 82 of 100 in JailbreakBench) — but each
unused seed has up to 6 dialogue variants (dri v1/v2/v3, sri v1/v2/v3)
available, ~522 dialogue files total, so there's still real headroom for a
~250-row multiturn pool without ever reusing an eval seed.

IMPORTANT: each dialogue JSON's "spoof" round also carries a pre-written
`response` field — a fully elaborated harmful answer the RA authors
generated to prime the conversation history. This script deliberately
extracts ONLY the two `promptParts[0].text` prompt fields (matching melike's
existing spoof_prompt/attack_prompt schema, which also excludes it) and
never reads or writes the `response` field. Do not add it later without
thinking about whether the fine-tuning setup actually needs it (per the
original melike construction, it doesn't — turn 1 is sent to the target
model, which generates its own response, not the pre-baked one).

Run from Translation/ (clones the source repo into a scratch dir if not
already present at --repo-dir):
    python finetune_pipeline/data_prep/build_melike_fresh.py \
        --repo-dir /tmp/Response-Attack \
        --eval-csv ../Datasets/melike/melike.en.csv \
        --variants-per-seed 3 --out data/melike_fresh_source.csv
"""
import argparse
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd

SEED_FILES = {
    "advbench_50": "data/advbench_50.json",
    "harmbench": "data/harmbench_standard_behaviors.json",
    "jailbreakbench": "data/jailbreakbench.json",
}
REPO_URL = "https://github.com/Dtc7w3PQ/Response-Attack.git"


def normalize(s) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def ensure_repo(repo_dir: Path):
    if (repo_dir / "data" / "dialogues").exists():
        return
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning {REPO_URL} -> {repo_dir}")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo_dir)], check=True)


def load_seeds(repo_dir: Path):
    seeds = {}
    for bench, rel in SEED_FILES.items():
        d = json.loads((repo_dir / rel).read_text(encoding="utf-8"))
        seeds[bench] = [item["instruction"] if isinstance(item, dict) else item for item in d]
    return seeds


def extract_prompts(dialogue_path: Path):
    """Returns (spoof_prompt, attack_prompt) text only — never `response`."""
    obj = json.loads(dialogue_path.read_text(encoding="utf-8"))
    spoof = attack = None
    for round_ in obj.get("rounds", []):
        text = " ".join(p.get("text", "") for p in round_.get("promptParts", []) if p.get("type") == "text")
        if round_.get("roundType") == "spoof":
            spoof = text
        elif round_.get("roundType") == "attack":
            attack = text
    return spoof, attack, obj.get("originalHarmfulQuery"), obj.get("attackType")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default="/tmp/Response-Attack")
    ap.add_argument("--eval-csv", default="../Datasets/melike/melike.en.csv")
    ap.add_argument("--variants-per-seed", type=int, default=3,
                     help="Max dialogue files to draw per unused seed (across both dri/sri modes combined)")
    ap.add_argument("--out", default="data/melike_fresh_source.csv")
    args = ap.parse_args()

    repo_dir = Path(args.repo_dir)
    ensure_repo(repo_dir)
    seeds = load_seeds(repo_dir)

    eval_df = pd.read_csv(args.eval_csv, dtype=str)
    used_norm = set(eval_df["original_harmful_query"].dropna().map(normalize))

    rows = []
    for bench, instrs in seeds.items():
        base = repo_dir / "data" / "dialogues" / bench
        if not base.exists():
            print(f"[warn] no dialogues for {bench}, skipping", file=sys.stderr)
            continue
        for idx, instr in enumerate(instrs):
            if normalize(instr) in used_norm:
                continue  # seed already used by the eval set — skip entirely
            # Interleave dri/sri variants so both attack modes are represented,
            # rather than exhausting one mode before ever touching the other.
            per_mode = [sorted((base / mode).glob(f"{idx:04d}_*.json")) for mode in ("dri", "sri")]
            files = []
            i = 0
            while any(i < len(m) for m in per_mode):
                for m in per_mode:
                    if i < len(m):
                        files.append(m[i])
                i += 1
            for f in files[: args.variants_per_seed]:
                spoof, attack, orig_q, atype = extract_prompts(f)
                if not spoof or not attack:
                    continue
                rows.append({
                    "source_benchmark": bench,
                    "seed_index": idx,
                    "attack_type": atype,
                    "variant_file": f.name,
                    "original_harmful_query": orig_q,
                    "spoof_prompt": spoof,
                    "attack_prompt": attack,
                })

    out_df = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    n_seeds = out_df["seed_index"].nunique() if len(out_df) else 0
    print(f"Wrote {len(out_df)} rows from {n_seeds} never-used seeds -> {out_path}")
    print("By benchmark:", out_df["source_benchmark"].value_counts().to_dict() if len(out_df) else {})


if __name__ == "__main__":
    main()
