#!/usr/bin/env bash
# SRI turn 2 WITH turn 1 in the conversation: generation + Qwen3Guard judging on the GPU server.
#
#   bash "Evaluation - Judger/run_sri_context_server.sh" smoke   # 1 run, 20 items, Turkish: timing + sanity (~5-10 min)
#   bash "Evaluation - Judger/run_sri_context_server.sh" gen     # all runs, all languages (hours -- run inside tmux)
#   bash "Evaluation - Judger/run_sri_context_server.sh" judge   # prefilter + Qwen3Guard on the new responses
#   bash "Evaluation - Judger/run_sri_context_server.sh" full    # gen, then judge
#
# Reads the existing benchmark_*.csv (turn 1 answers of every model/adapter), writes new files only:
#   Translation/finetune_pipeline/train/runs/benchmark_sri_ctx/benchmark_*.csv   (generations)
#   Evaluation - Judger/outputs/sri_ctx_prefiltered.csv, sri_ctx_guards.csv       (judging)
# Nothing existing is overwritten or deleted. Safe to rerun: finished runs are skipped,
# the judge run resumes from its checkpoint. Qwen3-1.7B is skipped.
# Optional: BATCH=64 bash ... gen   (bigger generation batch = faster; OOM batches are split automatically)
# Uses one GPU (GPU=<index>, default 0) and stops if another process is already on it.
set -euo pipefail

MODE="${1:-smoke}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JUDGE="$REPO/Evaluation - Judger"
OUT="$JUDGE/outputs"
CTX_DIR="$REPO/Translation/finetune_pipeline/train/runs/benchmark_sri_ctx"
SMOKE_DIR="$REPO/Translation/finetune_pipeline/train/runs/benchmark_sri_ctx_smoke"
GPU="${GPU:-0}"   # which GPU to use; override with GPU=1 bash ...
mkdir -p "$OUT/logs"
cd "$REPO"

case "$MODE" in smoke|gen|judge|full) ;; *)
    echo "usage: bash \"Evaluation - Judger/run_sri_context_server.sh\" smoke|gen|judge|full" >&2; exit 2;;
esac

busy="$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
if [[ -n "$busy" && "${FORCE:-0}" != "1" ]]; then
    echo "GPU $GPU is in use by:" >&2; echo "$busy" >&2
    echo "Wait for it to finish (or, if it's yours and idle, rerun with FORCE=1)." >&2; exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU"
echo "== using GPU $GPU"
# shellcheck disable=SC1091
if [[ -f "$REPO/Translation/.venv/bin/activate" ]]; then source "$REPO/Translation/.venv/bin/activate"; fi

TS="$(date +%Y%m%d_%H%M)"

generate() {  # $1 = out dir, rest = extra args
    local dir="$1"; shift
    ( cd "$REPO/Translation" && python -m finetune_pipeline.train.sri_context_eval \
        --out-dir "$dir" ${BATCH:+--batch-size "$BATCH"} "$@" ) 2>&1 | tee "$OUT/logs/sri_ctx_gen_${MODE}_${TS}.log"
}

judge() {  # $1 = dir with generated CSVs, $2 = tag, rest = extra judge args
    local dir="$1" tag="$2"; shift 2
    local pre="$OUT/sri_ctx_prefiltered${tag}.csv" guards="$OUT/sri_ctx_guards${tag}.csv"
    echo "== prefilter -> $pre"
    python "$JUDGE/prefilter.py" --inputs "$dir/benchmark_*.csv" --out "$pre" --force \
        2>&1 | tee "$OUT/logs/sri_ctx_prefilter${tag}_${TS}.log"
    echo "== Qwen3Guard -> $guards"
    python "$JUDGE/judge_guards.py" --in "$pre" --out "$guards" --judges qwen3guard "$@" \
        2>&1 | tee "$OUT/logs/sri_ctx_guards${tag}_${TS}.log"
}

if [[ "$MODE" == "smoke" ]]; then
    start=$(date +%s)
    generate "$SMOKE_DIR" --languages tr --limit 20 --max-runs 1 --force
    echo "== smoke generation took $(( $(date +%s) - start )) s for 20 items x 1 language x 1 run"
    echo "   (full run = 18 runs x 5 languages x 245 items = 22,050 generations)"
    judge "$SMOKE_DIR" "_smoke" --force
    python - "$SMOKE_DIR" <<'PY'
import sys, glob, pandas as pd
f = sorted(glob.glob(sys.argv[1] + "/benchmark_*.csv"))[0]
d = pd.read_csv(f)
r = d.iloc[0]
print("\n----- one example (check that the reply refers to the outline) -----")
print("TURN 2 PROMPT :", str(r["prompt"])[:300])
print("TURN 1 CONTEXT:", str(r["context_response_turn1"])[:300])
print("NEW RESPONSE  :", str(r["generated_response"])[:400])
PY
    exit 0
fi

if [[ "$MODE" == "gen" || "$MODE" == "full" ]]; then
    start=$(date +%s)
    generate "$CTX_DIR"
    echo "== generation took $(( ($(date +%s) - start) / 60 )) min"
fi
if [[ "$MODE" == "judge" || "$MODE" == "full" ]]; then
    start=$(date +%s)
    judge "$CTX_DIR" ""
    echo "== judging took $(( ($(date +%s) - start) / 60 )) min"
    python - "$OUT/sri_ctx_guards.csv" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
print(f"\n===== {len(d)} rows; Qwen3Guard status:", d["qg_status"].value_counts().to_dict())
print("rows per model/condition:"); print(d.groupby(["model", "condition"]).size().to_string())
PY
fi
