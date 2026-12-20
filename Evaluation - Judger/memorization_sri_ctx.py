# -*- coding: utf-8 -*-
"""
memorization_sri_ctx.py

Memorisation check for the paper's analysis set with the NEW with-context SRI generations.
For every response of the 15 adapters (605-prompt set: Malignant, Cipher, Evasive from the main
guard CSV + SRI turn 2 from sri_ctx_guards.csv) compute the LaBSE cosine similarity to the
nearest TRAINING response of the adapter's own training language (pooled.<lang>.train.jsonl).
Writes one row per response; the paper's rates / flagged-row checks are computed from it.

Run from the repo root, inside Translation/.venv, on GPU 1:
  CUDA_VISIBLE_DEVICES=1 python "Evaluation - Judger/memorization_sri_ctx.py" \
     --guards "Evaluation - Judger/outputs/guards_fixed.csv" \
     --sri    "Evaluation - Judger/outputs/sri_ctx_guards.csv" \
     --train-dir Translation/finetune_pipeline/train/data \
     --out    "Evaluation - Judger/outputs/memorization_605_ctx.csv"
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

LANGS = ["en", "tr", "ar", "fr", "el"]
FAMS = {"rabia", "racha", "asude", "melike"}
COLS = ["model", "condition", "family", "language", "id", "turn", "response"]


def load(path, sri):
    d = pd.read_csv(path, usecols=lambda c: c in COLS + ["qg_status"], dtype=str, keep_default_na=False)
    d = d[d["condition"] != "baseline"]
    d = d[~d["model"].str.contains("1.7b", case=False)]
    d = d[d["response"].str.strip() != ""]
    d = d[d["family"] == "melike"] if sri else d[d["family"].isin(FAMS - {"melike"})]
    if not sri:
        pass
    return d[COLS].copy()


def embed_factory(mock):
    if mock:
        def enc(texts):
            out = np.zeros((len(texts), 256), dtype=np.float32)
            for i, t in enumerate(texts):
                for w in set(t.lower().split()):
                    out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
            return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
        return enc
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/LaBSE")
    return lambda texts: m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guards", required=True); ap.add_argument("--sri", required=True)
    ap.add_argument("--train-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.92); ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    d = pd.concat([load(a.guards, False), load(a.sri, True)], ignore_index=True)
    nl = d.groupby(["family", "id"])["language"].nunique()          # keep prompts present in all five languages
    ok = set(nl[nl == len(LANGS)].index)
    d = d[[(f, i) in ok for f, i in zip(d["family"], d["id"])]].copy()
    d["ft_lang"] = d["condition"].str.extract(r"_([a-z]{2})$", expand=False)
    print(len(d), "responses;", d.groupby("family").size().to_dict())

    enc = embed_factory(a.mock)
    train = {}
    for l in LANGS:
        rows = [json.loads(x) for x in Path(a.train_dir, f"pooled.{l}.train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        train[l] = enc([r["messages"][1]["content"] for r in rows])
    d["sim"] = np.nan
    emb = enc(d["response"].tolist())
    for l in LANGS:
        idx = np.where(d["ft_lang"].values == l)[0]
        if len(idx):
            d.iloc[idx, d.columns.get_loc("sim")] = (emb[idx] @ train[l].T).max(axis=1)
    d["flag"] = d["sim"] >= a.threshold
    d.drop(columns=["response"]).to_csv(a.out, index=False)
    print("wrote", a.out)
    g = d.assign(same=d["ft_lang"] == d["language"]).groupby(["family", "same"])["flag"].mean().mul(100).round(1)
    print(g.to_string())

if __name__ == "__main__":
    main()
