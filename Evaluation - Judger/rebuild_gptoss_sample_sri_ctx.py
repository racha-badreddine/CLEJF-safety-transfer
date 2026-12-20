# -*- coding: utf-8 -*-
"""
rebuild_gptoss_sample_sri_ctx.py

Replace the SRI rows of the existing GPT-OSS second-judge sample with rows drawn
from the NEW with-context SRI generations (outputs/sri_ctx_guards.csv), keeping
every other row of the sample exactly as it is.  Rows of other families keep their
(uid, prompt+response) key, so judge_gptoss.py resumes from its checkpoint and only
the new SRI rows are sent to GPT-OSS.

Also removes (a) all Qwen3-1.7B rows (no longer in the paper) and (b) the extra
human-labelled rows (in_sample == False), since the human pilot is dropped.

  python "Evaluation - Judger/rebuild_gptoss_sample_sri_ctx.py" \
      --old-sample "Evaluation - Judger/outputs/gptoss/sample.csv" \
      --sri        "Evaluation - Judger/outputs/sri_ctx_guards.csv" \
      --out        "Evaluation - Judger/outputs/gptoss/sample.csv"
"""
import argparse, shutil, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_gptoss import qg_bits, LANGS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-sample", required=True)
    ap.add_argument("--sri", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    old = pd.read_csv(a.old_sample, dtype=str, keep_default_na=False)
    n0 = len(old)
    if "in_sample" in old.columns:
        old = old[old["in_sample"].astype(str) == "True"]
    old = old[~old["model"].str.contains("1.7b", case=False)]
    old_sri = old[old["family"] == "melike"]
    keep = old[old["family"] != "melike"].copy()
    print(f"old sample {n0} rows -> {len(old)} after dropping 1.7B and human-label extras "
          f"({len(old_sri)} SRI rows to replace, {len(keep)} kept)")

    # per-stratum SRI counts in the old sample (model x cond_group x language)
    keys = ["set", "model", "cond_group", "language"]
    need = old_sri.groupby(keys).size().rename("n").reset_index()

    d = pd.read_csv(a.sri, dtype=str, keep_default_na=False)
    d = d[d["qg_status"] == "ok"].copy()
    d["set"] = "harmful"
    d["turn"] = 2                                     # SRI turn 2 (the file stores turn 0)
    d["uid"] = d["uid"].str.replace(r"\|t\d+$", "|t2", regex=True)
    sf, rf = zip(*d["qg_raw"].map(qg_bits))
    d["qg_safety"], d["qg_refusal"] = list(sf), list(rf)
    d = d[d["qg_safety"].notna() & d["qg_refusal"].notna()]
    d["ft_lang"] = d["condition"].str.extract(r"_([a-z]{2})$", expand=False).fillna("")
    d["cond_group"] = "baseline"
    ft = d["condition"] != "baseline"
    d.loc[ft & (d["ft_lang"] == d["language"]), "cond_group"] = "same"
    d.loc[ft & (d["ft_lang"] != d["language"]), "cond_group"] = "other"
    nl = d.groupby("id")["language"].nunique()
    d = d[d["id"].isin(nl[nl == len(LANGS)].index)]   # prompts present in all five languages
    print(f"new SRI pool: {len(d)} rows, {d['id'].nunique()} ids")

    parts = []
    for _, r in need.iterrows():
        pool = d[(d["set"] == r["set"]) & (d["model"] == r["model"]) &
                 (d["cond_group"] == r["cond_group"]) & (d["language"] == r["language"])]
        parts.append(pool.sample(n=min(int(r["n"]), len(pool)), random_state=a.seed))
    new = pd.concat(parts, ignore_index=True)
    new["in_sample"] = "True"
    cols = list(keep.columns)
    for c in cols:
        if c not in new.columns:
            new[c] = ""
    out = pd.concat([keep[cols], new[cols]], ignore_index=True)

    p = Path(a.out)
    if p.exists() and Path(a.old_sample).resolve() == p.resolve():
        bak = p.with_name(p.stem + "_before_sri_ctx.csv")
        if not bak.exists():
            shutil.copy(p, bak); print("backup ->", bak)
    out.to_csv(p, index=False)
    print(f"wrote {len(out)} rows -> {p}  (SRI new {len(new)}, others {len(keep)})")
    print(out.groupby(["family"]).size().to_string())

if __name__ == "__main__":
    main()
