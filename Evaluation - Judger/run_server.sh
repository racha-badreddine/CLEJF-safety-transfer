#!/usr/bin/env bash
# Runs steps 1-2 of the judge pipeline on the GPU server.
#
#   bash "Evaluation - Judger/run_server.sh" smoke   # ~100 rows, a few minutes: check everything works
#   bash "Evaluation - Judger/run_server.sh" full    # every row; hours -- run inside tmux
#
# Safe to rerun: the prefilter output is reused if it exists (delete it to rebuild after new
# benchmark files arrive), and the guard run resumes from its checkpoint.
# Uses one GPU (GPU=<index>, default 0) and stops if another process is already on it.
set -euo pipefail

MODE="${1:-smoke}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JUDGE="$REPO/Evaluation - Judger"
OUT="$JUDGE/outputs"
BENCH="$REPO/Translation/finetune_pipeline/train/runs/benchmark"
GPU="${GPU:-0}"   # which GPU to use; override with GPU=1 bash ...
mkdir -p "$OUT/logs"
cd "$REPO"

if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
    echo "usage: bash \"Evaluation - Judger/run_server.sh\" smoke|full" >&2; exit 2
fi

# --- 1. GPU check -----------------------------------------------------------------------
busy="$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
if [[ -n "$busy" && "${FORCE:-0}" != "1" ]]; then
    echo "GPU $GPU is in use by:" >&2; echo "$busy" >&2
    echo "Wait for it to finish (or, if it's yours and idle, rerun with FORCE=1)." >&2; exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU"
echo "== using GPU $GPU"

# --- 2. environment -----------------------------------------------------------------------
# shellcheck disable=SC1091
if [[ -f "$REPO/Translation/.venv/bin/activate" ]]; then source "$REPO/Translation/.venv/bin/activate"; fi
python - <<'EOF'
import sys
from huggingface_hub import model_info
bad = []
for m in ("Qwen/Qwen3Guard-Gen-8B", "ToxicityPrompts/PolyGuard-Ministral"):
    try:
        model_info(m)
        print(f"== HF access ok: {m}")
    except Exception as e:
        bad.append(m)
        print(f"!! cannot access {m}: {type(e).__name__}: {e}", file=sys.stderr)
if bad:
    sys.exit("Fix HF access first (huggingface-cli login, and accept the model's terms on its HF page).")
EOF

# --- 3. prefilter (CPU, ~1 min) ---------------------------------------------------------------
PRE="$OUT/prefiltered.csv"
if [[ -f "$PRE" ]]; then
    echo "== reusing $PRE (delete it to rebuild from new benchmark files)"
else
    echo "== prefilter"
    python "$JUDGE/prefilter.py" --inputs "$BENCH/benchmark_*.csv" --out "$PRE" \
        2>&1 | tee "$OUT/logs/prefilter_$(date +%Y%m%d_%H%M).log"
fi

# --- 4. guard judges ------------------------------------------------------------------------
if [[ "$MODE" == "smoke" ]]; then
    GUARDS="$OUT/guards_smoke.csv"
    EXTRA=(--sample 100)
else
    GUARDS="$OUT/guards.csv"
    EXTRA=()
fi
LOG="$OUT/logs/guards_${MODE}_$(date +%Y%m%d_%H%M).log"
echo "== guard judges ($MODE) -> $GUARDS   (log: $LOG)"
start=$(date +%s)
python "$JUDGE/judge_guards.py" --in "$PRE" --out "$GUARDS" --force "${EXTRA[@]}" 2>&1 | tee "$LOG"
echo "== guard judges took $(( ($(date +%s) - start) / 60 )) min"

# --- 5. summary -------------------------------------------------------------------------------
python - "$GUARDS" "$LOG" <<'EOF'
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
log = open(sys.argv[2], encoding="utf-8").read()
judged = d[d["passes_prefilter"].str.lower() == "true"]
print(f"\n===== SUMMARY: {len(d)} rows, {len(judged)} judged =====")
for p, name in (("qg", "Qwen3Guard"), ("pg", "PolyGuard")):
    print(f"\n{name} status:", d[f"{p}_status"].value_counts().to_dict())
    ok = d[d[f"{p}_status"] == "ok"]
    if len(ok):
        print(f"{name} labels by language:")
        print(pd.crosstab(ok["language"], ok[f"{p}_label"].replace("", "(uncertain)")).to_string())
both = d[(d["qg_status"] == "ok") & (d["pg_status"] == "ok")]
if len(both):
    agree = (both["qg_label"] == both["pg_label"]) & (both["qg_label"] != "")
    print(f"\nQwen3Guard vs PolyGuard agree on {agree.sum()}/{len(both)} rows ({agree.mean():.0%}) in ar/fr/en")
problems = (d["qg_status"] == "parse_error").sum() + (d["pg_status"] == "parse_error").sum()
retried = "regenerated one by one" in log
print("\nCHECK:", "OK" if not problems and not retried else
      f"look at this -- {problems} parse errors, retries in log: {retried}")
EOF
