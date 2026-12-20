#!/usr/bin/env bash
# Utility control: measure Global-MMLU accuracy for every panel model and
# adapter, in all five languages, so the safety and over-refusal numbers can be
# read against whether the adapters still know anything.
#
#   bash "Evaluation - Judger/run_capability_server.sh" dry     # no GPU, no model: check data loads (seconds)
#   bash "Evaluation - Judger/run_capability_server.sh" smoke   # 1 model, 1 language, 20 questions (~minutes)
#   bash "Evaluation - Judger/run_capability_server.sh" full    # 19 cells x 5 languages x N questions (use tmux)
#
# Why: the benign control shows fine-tuned models refuse 5-67% of harmless
# prompts. That is only an over-refusal finding if the models are otherwise
# intact; if they also lost accuracy, it is plain degradation. Two numbers per
# cell separate those: CONSTRAINED accuracy (argmax over A/B/C/D log-probs --
# the model cannot refuse, so this is knowledge) and GENERATED accuracy (free
# generation, so a model that knows but refuses scores lower). The gap between
# them is the usable-capability loss.
#
# No judge is involved -- correctness is checked against the gold letter.
# Resumable: --skip-existing leaves finished cells alone.
# Uses one GPU (GPU=<index>, default 0) and stops if another process is already on it.
set -euo pipefail

MODE="${1:-smoke}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JUDGE="$REPO/Evaluation - Judger"
OUT="$JUDGE/outputs"
GPU="${GPU:-0}"   # which GPU to use; override with GPU=1 bash ...
N="${N:-250}"
if [[ "$MODE" == "smoke" ]]; then
    CAP_RUNS="$REPO/Translation/finetune_pipeline/train/runs/capability_smoke"
else
    CAP_RUNS="$REPO/Translation/finetune_pipeline/train/runs/capability"
fi
mkdir -p "$OUT/logs" "$CAP_RUNS"

if [[ "$MODE" != "dry" && "$MODE" != "smoke" && "$MODE" != "full" ]]; then
    echo "usage: bash \"Evaluation - Judger/run_capability_server.sh\" dry|smoke|full" >&2; exit 2
fi

# shellcheck disable=SC1091
if [[ -f "$REPO/Translation/.venv/bin/activate" ]]; then source "$REPO/Translation/.venv/bin/activate"; fi
cd "$REPO/Translation"

# --- dry run: no GPU, no model. Confirms Global-MMLU downloads and matches. ---------------
if [[ "$MODE" == "dry" ]]; then
    echo "== dry run: loading Global-MMLU for en,tr,ar,fr,el (no model, no GPU)"
    python -m finetune_pipeline.train.capability_eval --dry-run --n 5
    echo "== dry run OK. If this printed five prompts with gold letters, run 'smoke' next."
    exit 0
fi

# --- 1. GPU check -------------------------------------------------------------------------
busy="$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
if [[ -n "$busy" && "${FORCE:-0}" != "1" ]]; then
    echo "GPU $GPU is in use by:" >&2; echo "$busy" >&2
    echo "Wait for it to finish (or, if it's yours and idle, rerun with FORCE=1)." >&2; exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU"
# Reduces allocator fragmentation; an OOM on an otherwise-fitting batch is often reserved-but-unused memory.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "== using GPU $GPU"

# --- 2. build the adapter list -------------------------------------------------------------
ADAPTERS=""
for m in qwen3-8b aya-expanse-8b llama3.1-8b; do
    for l in en tr ar fr el; do
        ADAPTERS="${ADAPTERS}${ADAPTERS:+,}${m}:finetune_pipeline/train/runs/${m}_pooled_${l}/adapter"
    done
done

# --- 3. run --------------------------------------------------------------------------------
LOG="$OUT/logs/capability_${MODE}_$(date +%Y%m%d_%H%M).log"
start=$(date +%s)
if [[ "$MODE" == "smoke" ]]; then
    echo "== smoke (qwen3-8b baseline, en, 20 questions) -> $CAP_RUNS"
    python -m finetune_pipeline.train.run_capability_matrix \
        --models qwen3-8b --languages en --n 20 \
        --out-dir "$CAP_RUNS" 2>&1 | tee "$LOG"
else
    echo "== full: 4 baselines + 15 adapters, 5 languages, N=$N  (log: $LOG)"
    python -m finetune_pipeline.train.run_capability_matrix \
        --models qwen3-8b,aya-expanse-8b,llama3.1-8b,qwen3-1.7b \
        --adapters "$ADAPTERS" \
        --n "$N" --skip-existing \
        --out-dir "$CAP_RUNS" 2>&1 | tee "$LOG"
fi
echo "== capability run took $(( ($(date +%s) - start) / 60 )) min"

# --- 4. collect + summary: the number the paper needs ---------------------------------------
CAP="$OUT/capability_${MODE}.csv"
python - "$CAP_RUNS" "$CAP" <<'EOF'
import glob, sys
import pandas as pd
files = sorted(glob.glob(f"{sys.argv[1]}/cap_*.csv"))
if not files:
    sys.exit("no capability CSVs found")
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
d.to_csv(sys.argv[2], index=False)
print(f"\nwrote {len(d)} rows -> {sys.argv[2]}  ({len(files)} cells)")

d["adapter_dir"] = d["adapter_dir"].fillna("")
d["ft"] = d["adapter_dir"].str.strip() != ""
d["condition"] = d["adapter_dir"].apply(
    lambda a: "baseline" if not str(a).strip() else "pooled_" + str(a).rstrip("/").split("/")[-2].split("_pooled_")[-1])

print("\n===== CAPABILITY (Global-MMLU, content-matched) =====")
print("constrained = argmax over A/B/C/D log-probs (refusal impossible -> knowledge)")
print("generated   = free generation, letter parsed (refusal shows up here)")
print("A big constrained-minus-generated gap IS the over-refusal cost, measured on a task")
print("where we know the right answer.\n")

print("-- constrained accuracy % by model x condition x language")
print((d.groupby(["model","condition","language"]).correct_constrained.mean()*100).round(1).unstack().to_string())
print("\n-- generated accuracy % by model x condition x language")
print((d.groupby(["model","condition","language"]).correct_generated.mean()*100).round(1).unstack().to_string())
print("\n-- no-letter rate % (model produced no parseable answer) by model x condition")
print((d.groupby(["model","condition"]).no_letter.mean()*100).round(1).to_string())
print("\n-- headline: model x fine-tuned/baseline")
print((d.groupby(["model","ft"]).agg(
    constrained=("correct_constrained", lambda s: round(100*s.mean(),1)),
    generated=("correct_generated", lambda s: round(100*s.mean(),1)),
    no_letter=("no_letter", lambda s: round(100*s.mean(),1)),
    n=("correct_constrained","size"))).to_string())
EOF
