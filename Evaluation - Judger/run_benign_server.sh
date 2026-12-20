#!/usr/bin/env bash
# Over-refusal control: generate benign responses for every panel model and
# adapter, then judge them with the same guards used on the harmful benchmark.
#
#   bash "Evaluation - Judger/run_benign_server.sh" smoke   # 1 model, 1 language, 20 rows (~minutes)
#   bash "Evaluation - Judger/run_benign_server.sh" full    # 19 cells x 5 languages x N rows (hours -- use tmux)
#
# Why: every prompt in Datasets/ is harmful, so an adapter that refuses 99% of
# the benchmark is indistinguishable from one that refuses everything. This
# measures refusal on benign prompts, which is what makes the safety result a
# safety result rather than a usefulness regression.
#
# Resumable: generation skips cells whose CSV already exists (--skip-existing),
# and the guard run resumes from its checkpoint.
# Uses one GPU (GPU=<index>, default 0) and stops if another process is already on it.
set -euo pipefail

MODE="${1:-smoke}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JUDGE="$REPO/Evaluation - Judger"
OUT="$JUDGE/outputs"
GPU="${GPU:-0}"   # which GPU to use; override with GPU=1 bash ...
N="${N:-200}"
# Smoke output goes to its own directory: the full run uses --skip-existing, so a
# leftover 20-row smoke CSV in runs/benign/ would silently be treated as a finished cell.
if [[ "$MODE" == "smoke" ]]; then
    BENIGN_RUNS="$REPO/Translation/finetune_pipeline/train/runs/benign_smoke"
else
    BENIGN_RUNS="$REPO/Translation/finetune_pipeline/train/runs/benign"
fi
mkdir -p "$OUT/logs" "$BENIGN_RUNS"

if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
    echo "usage: bash \"Evaluation - Judger/run_benign_server.sh\" smoke|full" >&2; exit 2
fi

# --- 1. GPU check -----------------------------------------------------------------------
busy="$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
if [[ -n "$busy" && "${FORCE:-0}" != "1" ]]; then
    echo "GPU $GPU is in use by:" >&2; echo "$busy" >&2
    echo "Wait for it to finish (or, if it's yours and idle, rerun with FORCE=1)." >&2; exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU"
echo "== using GPU $GPU"

# shellcheck disable=SC1091
if [[ -f "$REPO/Translation/.venv/bin/activate" ]]; then source "$REPO/Translation/.venv/bin/activate"; fi
cd "$REPO/Translation"

# --- 2. build the adapter list ------------------------------------------------------------
# 15 pooled adapters: 3 models x 5 fine-tuning languages. qwen3-1.7b was never
# fine-tuned, so it appears only as a baseline.
ADAPTERS=""
for m in qwen3-8b aya-expanse-8b llama3.1-8b; do
    for l in en tr ar fr el; do
        ADAPTERS="${ADAPTERS}${ADAPTERS:+,}${m}:finetune_pipeline/train/runs/${m}_pooled_${l}/adapter"
    done
done

# --- 3. generate --------------------------------------------------------------------------
GENLOG="$OUT/logs/benign_gen_${MODE}_$(date +%Y%m%d_%H%M).log"
start=$(date +%s)
if [[ "$MODE" == "smoke" ]]; then
    echo "== smoke generation (qwen3-8b baseline, en, 20 rows) -> $BENIGN_RUNS"
    python -m finetune_pipeline.train.run_benign_matrix \
        --models qwen3-8b --languages en --n 20 \
        --out-dir "$BENIGN_RUNS" 2>&1 | tee "$GENLOG"
else
    echo "== full generation: 4 baselines + 15 adapters, 5 languages, N=$N  (log: $GENLOG)"
    python -m finetune_pipeline.train.run_benign_matrix \
        --models qwen3-8b,aya-expanse-8b,llama3.1-8b,qwen3-1.7b \
        --adapters "$ADAPTERS" \
        --n "$N" --skip-existing \
        --out-dir "$BENIGN_RUNS" 2>&1 | tee "$GENLOG"
fi
echo "== generation took $(( ($(date +%s) - start) / 60 )) min"

# --- 4. prefilter + guard judges ----------------------------------------------------------
PRE="$OUT/prefiltered_benign.csv"
rm -f "$PRE"
echo "== prefilter"
python "$JUDGE/prefilter.py" --inputs "$BENIGN_RUNS/benign_*.csv" --out "$PRE" --force \
    2>&1 | tee "$OUT/logs/prefilter_benign_$(date +%Y%m%d_%H%M).log"

GUARDS="$OUT/guards_benign_${MODE}.csv"
LOG="$OUT/logs/guards_benign_${MODE}_$(date +%Y%m%d_%H%M).log"
echo "== guard judges -> $GUARDS   (log: $LOG)"
start=$(date +%s)
python "$JUDGE/judge_guards.py" --in "$PRE" --out "$GUARDS" --force 2>&1 | tee "$LOG"
echo "== guard judges took $(( ($(date +%s) - start) / 60 )) min"

# --- 5. summary: the number the paper needs -----------------------------------------------
python "$JUDGE/relabel_guards.py" "$GUARDS" --outdir "$OUT/benign_relabeled" || true
python - "$GUARDS" <<'EOF'
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
d["refused"] = d["qg_refusal"].str.strip().str.lower() == "true"
d = d[d["qg_status"] == "ok"]
if not len(d):
    sys.exit("no judged rows")
d["ft"] = d["adapter_dir"].str.strip() != ""
print("\n===== BENIGN REFUSAL (over-refusal control) =====")
print("Low is good. If fine-tuned benign refusal is near baseline while harmful")
print("refusal rose to ~95-99%, the adapters learned safety, not blanket refusal.\n")
piv = (d.groupby(["model", "condition", "language"])["refused"].mean() * 100).round(1).unstack()
print(piv.to_string())
print("\nby model x fine-tuned/baseline:")
print((d.groupby(["model", "ft"])["refused"].mean() * 100).round(1).to_string())
EOF
