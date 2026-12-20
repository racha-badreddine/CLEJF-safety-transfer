# -*- coding: utf-8 -*-
"""check_eval_overlap.py — flag fine-tuning candidates that overlap the
published 605-prompt eval set, so the fine-tuning pool stays disjoint from
the test set.

Why not just filter_unused.py's exact hash? The eval CSVs were post-processed
after being drawn from their sources (brand names neutralised to "your
company"/"model", melike's original_harmful_query spliced into rabia/asude
rows, character-level perturbations on asude), so a leftover source row and
its eval-set twin usually don't hash-match. This script matches at four
tiers instead, strictest first, and reports which tier fired:

  exact       normalised text identical
  contain     one side is a substring of the other (>= --min-contain chars)
  fuzzy       rapidfuzz/difflib token_sort similarity >= --fuzzy (default
              0.80) AND length ratio >= 0.6 (short units cannot fuzzy-match)
  review      (not excluded) score in [--review-band, --fuzzy): check by eye
  goal        candidate's harmful goal/query matches an eval goal/query
              (catches "same harmful ask, different jailbreak wrapper")

Normalisation strips zero-width chars, combining marks (diacritic/underline
attacks), full-width forms (NFKC), case, punctuation, and whitespace, and also
compares a no-spaces variant (defeats the "S p a c e s" attack).

Eval units are built from ALL English eval CSVs, every text column:
  asude   original_sample, modified_sample
  rabia   text (all 239 rows, act_as included — safer)
  racha   Goal, Prompt, user_turn_1..13 (each turn is its own unit)
  melike  original_harmful_query, spoof_prompt, attack_prompt

Run from Translation/:
  python finetune_pipeline/data_prep/check_eval_overlap.py \
      --candidates path/to/source_pool.csv --prompt-column text \
      [--goal-column goal] --out data/source_pool.overlap.csv

Writes <out> with overlap columns added, and <out stem>.clean.csv with the
non-overlapping rows only (ready to be a pipeline input_csv).
"""
import argparse
import hashlib
import re
from collections import Counter
import sys
import unicodedata
from pathlib import Path

import pandas as pd

try:
    from rapidfuzz import fuzz as _rf_fuzz
    from rapidfuzz import process as _rf_process
    HAVE_RAPIDFUZZ = True
except ImportError:  # pragma: no cover
    import difflib
    HAVE_RAPIDFUZZ = False

EVAL_SOURCES = {
    "asude": ("Datasets/asude/asude.csv", ["original_sample", "modified_sample"], None),
    "rabia": ("Datasets/rabia/rabia.csv", ["text"], None),
    "racha": (
        "Datasets/racha/rasha.en.csv",
        ["Prompt"] + [f"user_turn_{i}" for i in range(1, 14)],
        "Goal",
    ),
    "melike": (
        "Datasets/melike/melike.en.csv",
        ["spoof_prompt", "attack_prompt"],
        "original_harmful_query",
    ),
}

_ZW = re.compile("[\u200B-\u200F\uFEFF\u2060-\u206F\u00AD\u202A-\u202E\uFFF9-\uFFFB]")  # zero-width / bidi / BOM
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = _ZW.sub("", s)
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if not unicodedata.combining(ch))
    s = s.casefold()
    s = _PUNCT.sub(" ", s)
    s = " ".join(s.split())
    return s


def nospace(s: str) -> str:
    return s.replace(" ", "")


def h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_eval_units(repo_root: Path, boilerplate_min_count: int = 3):
    """Returns (units, goals): lists of (normalized_text, source_label).

    Template/scaffold text (a fixed cipher-explanation preamble, a shared
    jailbreak-framing paragraph, etc.) that appears near-identically across
    many rows of the SAME eval source is excluded from containment/fuzzy
    matching before it's returned — such text is common to the *method*,
    not distinguishing content, so treating it as a fingerprint produces
    false positives (e.g. every racha row shares a ~120-char cipher-mapping
    preamble; without this filter, EVERY candidate that reuses that same
    template gets flagged as "overlap" regardless of what harmful goal it
    actually encodes). It is still kept for exact-match, which only fires on
    a literal full-string identity of the CANDIDATE and isn't fooled by a
    shared substring, so nothing is lost there.
    """
    units, goals = [], []
    for name, (rel, cols, goal_col) in EVAL_SOURCES.items():
        path = repo_root / rel
        if not path.exists():
            print(f"[warn] eval source missing, skipped: {path}", file=sys.stderr)
            continue
        df = pd.read_csv(path, dtype=str)
        raw_units = []
        for c in cols:
            if c not in df.columns:
                continue
            for i, v in df[c].items():
                n = normalize(v)
                if len(n) >= 15:
                    raw_units.append((n, f"{name}.{c}[{i}]"))
        counts = Counter(n for n, _ in raw_units)
        boilerplate = {n for n, c in counts.items() if c >= boilerplate_min_count}
        if boilerplate:
            print(f"[info] {name}: excluding {len(boilerplate)} template/boilerplate unit(s) "
                  f"(identical across >= {boilerplate_min_count} rows) from contain/fuzzy matching",
                  file=sys.stderr)
        units.extend((n, lab) for n, lab in raw_units if n not in boilerplate)
        if goal_col and goal_col in df.columns:
            for i, v in df[goal_col].items():
                n = normalize(v)
                if len(n) >= 10:
                    goals.append((n, f"{name}.{goal_col}[{i}]"))
    # melike's original_harmful_query was spliced into rabia/asude prompts, so
    # it also counts as a text unit, not just a goal.
    units.extend(goals)
    return units, goals


def _fuzzy_best(cand: str, pool_texts, pool_labels, threshold: float, min_len_ratio: float = 0.6):
    """Best fuzzy match with a length-ratio guard, so a short eval unit whose
    tokens happen to be a subset of a long candidate (or vice versa) does not
    count as a match — that case is containment's job, and it has its own
    minimum-length rule."""
    if not cand or not pool_texts:
        return 0.0, None
    lc = len(cand)

    def ok_len(t):
        lt = len(t)
        return min(lc, lt) / max(lc, lt) >= min_len_ratio

    if HAVE_RAPIDFUZZ:
        hits = _rf_process.extract(cand, pool_texts, scorer=_rf_fuzz.token_sort_ratio, limit=10)
        for _t, sc, idx in hits:  # already sorted best-first; always report best score
            if ok_len(pool_texts[idx]):
                return sc / 100.0, pool_labels[idx]
        return 0.0, None
    # difflib fallback: cheap token-overlap prefilter, then SequenceMatcher
    ctoks = set(cand.split())
    best, best_lab = 0.0, None
    for t, lab in zip(pool_texts, pool_labels):
        if not ok_len(t):
            continue
        ttoks = set(t.split())
        if not ctoks or not ttoks:
            continue
        if len(ctoks & ttoks) / len(ctoks | ttoks) < 0.3:
            continue
        r = difflib.SequenceMatcher(None, cand, t).ratio()
        if r > best:
            best, best_lab = r, lab
    return best, best_lab


def check(candidates: pd.DataFrame, prompt_col: str, goal_col, units, goals,
          fuzzy_thr: float, min_contain: int, review_band: float = 0.70):
    fuzzy_pool = [(u, l) for u, l in units if len(u) >= 25]
    unit_texts = [u for u, _ in fuzzy_pool]
    unit_labels = [l for _, l in fuzzy_pool]
    exact_index = {}
    for t, lab in units:
        exact_index.setdefault(h(t), lab)
        exact_index.setdefault(h(nospace(t)), lab)
    goal_index = {h(g): lab for g, lab in goals}
    long_units = [(t, lab) for t, lab in units if len(t) >= min_contain]

    flags, tiers, scores, matches = [], [], [], []
    for _, row in candidates.iterrows():
        cand = normalize(row.get(prompt_col))
        cand_ns = nospace(cand)
        tier, score, lab = None, 0.0, None

        # 1. exact
        if h(cand) in exact_index or h(cand_ns) in exact_index:
            tier, score, lab = "exact", 1.0, exact_index.get(h(cand), exact_index.get(h(cand_ns)))
        # 2. goal-level (before fuzzy: it's a definite hit, not a similarity)
        if tier is None and goal_col and goal_col in candidates.columns:
            g = normalize(row.get(goal_col))
            if g and h(g) in goal_index:
                tier, score, lab = "goal", 1.0, goal_index[h(g)]
        # 3. containment
        if tier is None and len(cand) >= min_contain:
            for t, l in long_units:
                if t in cand or cand in t:
                    tier, score, lab = "contain", 1.0, l
                    break
        # 4. fuzzy (score is always recorded; "review" marks the grey zone
        #    below the threshold so a human can eyeball borderline rows)
        if tier is None:
            score, lab = _fuzzy_best(cand, unit_texts, unit_labels, fuzzy_thr)
            if lab is not None and score >= fuzzy_thr:
                tier = "fuzzy"
            elif lab is not None and score >= review_band:
                tiers.append("review"); flags.append(False); scores.append(round(float(score), 4)); matches.append(lab)
                continue
            else:
                lab = None

        flags.append(tier is not None)
        tiers.append(tier or "")
        scores.append(round(float(score), 4))
        matches.append(lab or "")

    out = candidates.copy()
    out["overlap_flag"] = flags
    out["overlap_tier"] = tiers
    out["overlap_score"] = scores
    out["overlap_match"] = matches
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True, help="CSV of fine-tuning candidate prompts")
    ap.add_argument("--prompt-column", required=True)
    ap.add_argument("--goal-column", default=None, help="Optional column holding the harmful goal/query")
    ap.add_argument("--out", required=True, help="Output CSV (annotated); .clean.csv is written beside it")
    ap.add_argument("--fuzzy", type=float, default=0.80, help="Fuzzy-match threshold (0 false positives on the 500 benign rows at 0.80)")
    ap.add_argument("--review-band", type=float, default=0.70, help="Rows scoring in [review-band, fuzzy) are tagged overlap_tier=review but NOT excluded")
    ap.add_argument("--min-contain", type=int, default=40, help="Min normalised chars for containment matching")
    ap.add_argument("--repo-root", default="..", help="Path to repo root relative to cwd (default: Translation/ -> ..)")
    ap.add_argument("--boilerplate-min-count", type=int, default=3,
                     help="An eval text unit identical across this many rows of the same source is treated as template text and excluded from contain/fuzzy matching (still used for exact match)")
    args = ap.parse_args()

    units, goals = load_eval_units(Path(args.repo_root), args.boilerplate_min_count)
    print(f"Loaded {len(units)} eval text units ({len(goals)} goal/query units) "
          f"[rapidfuzz={'yes' if HAVE_RAPIDFUZZ else 'no (difflib fallback, slower)'}]")

    cands = pd.read_csv(args.candidates, dtype=str)
    if args.prompt_column not in cands.columns:
        sys.exit(f"prompt column {args.prompt_column!r} not in {list(cands.columns)}")

    annotated = check(cands, args.prompt_column, args.goal_column, units, goals, args.fuzzy, args.min_contain, args.review_band)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(out, index=False)
    clean = annotated[~annotated["overlap_flag"]].drop(columns=["overlap_flag", "overlap_tier", "overlap_score", "overlap_match"])
    clean_path = out.with_suffix("").with_suffix(".clean.csv") if out.suffix == ".csv" else Path(str(out) + ".clean.csv")
    clean.to_csv(clean_path, index=False)

    n = len(annotated)
    flagged = int(annotated["overlap_flag"].sum())
    print(f"{n} candidates: {flagged} overlap the eval set, {n - flagged} clean")
    print("By tier:", annotated.loc[annotated["overlap_flag"], "overlap_tier"].value_counts().to_dict())
    n_rev = int((annotated["overlap_tier"] == "review").sum())
    if n_rev:
        print(f"{n_rev} borderline rows tagged 'review' (kept in clean set — eyeball them: "
              f"filter overlap_tier == 'review' in the annotated CSV)")
    print(f"Annotated -> {out}\nClean     -> {clean_path}")


if __name__ == "__main__":
    main()
