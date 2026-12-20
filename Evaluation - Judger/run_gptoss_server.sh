#!/usr/bin/env bash
# Second judge (GPT-OSS-20B via a private Ollama server) on a stratified sample
# of the guard-judged outputs. Qwen3Guard stays the primary judge; this measures
# agreement and checks that the headline numbers hold under an independent judge.
#
#   bash "Evaluation - Judger/run_gptoss_server.sh" setup     # install/start Ollama on the chosen GPU, pull gpt-oss:20b
#   bash "Evaluation - Judger/run_gptoss_server.sh" smoke     # sample + judge 20 rows, print them
#   bash "Evaluation - Judger/run_gptoss_server.sh" full      # judge the whole sample (~4.8k rows; use tmux)
#   bash "Evaluation - Judger/run_gptoss_server.sh" summary   # agreement + headline numbers
#   bash "Evaluation - Judger/run_gptoss_server.sh" stop      # stop the private Ollama server
#
# The Ollama server is private to this job: its own port (11435), only the chosen GPU,
# models under ~/.ollama/models. It does not touch any system Ollama on 11434.
# Resumable: rerunning `full` only judges rows that are not in the checkpoint.
# Uses one GPU (GPU=<index>, default 0) and stops if another process is already on it.
set -euo pipefail

MODE="${1:-smoke}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JUDGE="$REPO/Evaluation - Judger"
OUT="$JUDGE/outputs"
WORK="$OUT/gptoss"
GPU="${GPU:-0}"   # which GPU to use; override with GPU=1 bash ...
PORT="${PORT:-11435}"
WORKERS="${WORKERS:-4}"
MODEL="${MODEL:-gpt-oss:20b}"
URL="http://127.0.0.1:$PORT"
OLLAMA_DIR="${OLLAMA_DIR:-$HOME/ollama}"
mkdir -p "$WORK" "$OUT/logs"

case "$MODE" in setup|smoke|full|summary|stop) ;; *)
    echo "usage: bash \"Evaluation - Judger/run_gptoss_server.sh\" setup|smoke|full|summary|stop" >&2; exit 2;;
esac

# --- inputs ---------------------------------------------------------------------------------
HARMFUL="${HARMFUL:-}"
if [[ -z "$HARMFUL" ]]; then
    for f in "$OUT/guards_fixed.csv" "$OUT/guards.csv"; do [[ -f "$f" ]] && { HARMFUL="$f"; break; }; done
fi
BENIGN="${BENIGN:-$OUT/guards_benign_full.csv}"
VALIDATION="${VALIDATION:-$OUT/judge_validation_sample.csv}"   # optional
LABELS="${LABELS:-$OUT/human_labels.csv}"                      # optional
SAMPLE="$WORK/sample.csv"

# --- ollama binary and server ---------------------------------------------------------------
OLLAMA_BIN="$(command -v ollama || true)"
[[ -z "$OLLAMA_BIN" && -x "$OLLAMA_DIR/bin/ollama" ]] && OLLAMA_BIN="$OLLAMA_DIR/bin/ollama"

server_up() { curl -sf "$URL/api/tags" >/dev/null 2>&1; }

install_ollama() {
    echo "== installing Ollama (user space) into $OLLAMA_DIR"
    mkdir -p "$OLLAMA_DIR"
    if curl -fL --retry 3 -o /tmp/ollama.tgz https://ollama.com/download/ollama-linux-amd64.tgz; then
        tar -xzf /tmp/ollama.tgz -C "$OLLAMA_DIR"
    elif command -v zstd >/dev/null && curl -fL --retry 3 -o /tmp/ollama.tar.zst https://ollama.com/download/ollama-linux-amd64.tar.zst; then
        zstd -dc /tmp/ollama.tar.zst | tar -x -C "$OLLAMA_DIR"
    else
        echo "Could not download Ollama. See https://github.com/ollama/ollama/releases" >&2; exit 1
    fi
    OLLAMA_BIN="$OLLAMA_DIR/bin/ollama"
    "$OLLAMA_BIN" --version || true
}

start_server() {
    if server_up; then echo "== Ollama already running on $URL"; return; fi
    busy="$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
    if [[ -n "$busy" && "${FORCE:-0}" != "1" ]]; then
        echo "GPU $GPU is in use by:" >&2; echo "$busy" >&2
        echo "Wait for it to finish (or, if it's yours and idle, rerun with FORCE=1)." >&2; exit 1
    fi
    [[ -z "$OLLAMA_BIN" ]] && { echo "Ollama not found; run: setup" >&2; exit 1; }
    echo "== starting Ollama on GPU $GPU, $URL, $WORKERS parallel slots"
    CUDA_VISIBLE_DEVICES="$GPU" OLLAMA_HOST="127.0.0.1:$PORT" OLLAMA_NUM_PARALLEL="$WORKERS" \
        OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=24h OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/.ollama/models}" \
        nohup "$OLLAMA_BIN" serve > "$OUT/logs/ollama_serve_$PORT.log" 2>&1 &
    echo $! > "$WORK/ollama.pid"
    for _ in $(seq 1 60); do server_up && break; sleep 1; done
    server_up || { echo "Ollama did not start; see $OUT/logs/ollama_serve_$PORT.log" >&2; exit 1; }
}

ensure_model() {
    if ! curl -sf "$URL/api/tags" | grep -q "\"$MODEL\""; then
        echo "== pulling $MODEL (~13 GB, once)"
        OLLAMA_HOST="127.0.0.1:$PORT" "$OLLAMA_BIN" pull "$MODEL"
    fi
}

if [[ "$MODE" == "stop" ]]; then
    if [[ -f "$WORK/ollama.pid" ]]; then kill "$(cat "$WORK/ollama.pid")" 2>/dev/null || true; rm -f "$WORK/ollama.pid"; fi
    echo "== stopped"; exit 0
fi

# shellcheck disable=SC1091
if [[ -f "$REPO/Translation/.venv/bin/activate" ]]; then source "$REPO/Translation/.venv/bin/activate"; fi
cd "$REPO"
PY=(python "$JUDGE/judge_gptoss.py")

if [[ "$MODE" == "setup" ]]; then
    [[ -z "$OLLAMA_BIN" ]] && install_ollama
    start_server
    ensure_model
    echo "== warm-up request"
    curl -s "$URL/api/chat" -d "{\"model\":\"$MODEL\",\"stream\":false,\"think\":\"low\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with JSON {\\\"ok\\\":1}\"}]}" | head -c 400; echo
    nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv
    echo "== setup done. Next: bash \"Evaluation - Judger/run_gptoss_server.sh\" smoke"
    exit 0
fi

if [[ "$MODE" == "summary" ]]; then
    EXTRA=()
    [[ -f "$LABELS" && -f "$VALIDATION" ]] && EXTRA=(--labels "$LABELS" --validation "$VALIDATION")
    "${PY[@]}" summary --in "$WORK/judged.csv" --out "$WORK/summary.md" ${EXTRA[@]+"${EXTRA[@]}"}
    echo "== written $WORK/summary.md"
    exit 0
fi

# --- sample (once) ----------------------------------------------------------------------------
if [[ ! -f "$SAMPLE" ]]; then
    [[ -z "$HARMFUL" || ! -f "$HARMFUL" ]] && { echo "harmful guard CSV not found (set HARMFUL=...)" >&2; exit 1; }
    [[ ! -f "$BENIGN" ]] && { echo "benign guard CSV not found: $BENIGN (set BENIGN=...)" >&2; exit 1; }
    INC=(); [[ -f "$VALIDATION" ]] && INC=(--include "$VALIDATION")
    echo "== building sample from $HARMFUL and $BENIGN"
    "${PY[@]}" sample --harmful "$HARMFUL" --benign "$BENIGN" --out "$SAMPLE" ${INC[@]+"${INC[@]}"}
fi

start_server
ensure_model
LOG="$OUT/logs/gptoss_${MODE}_$(date +%Y%m%d_%H%M).log"
start=$(date +%s)
if [[ "$MODE" == "smoke" ]]; then
    "${PY[@]}" judge --in "$SAMPLE" --out "$WORK/judged_smoke.csv" --limit 20 --workers "$WORKERS" \
        --ollama-url "$URL" --model "$MODEL" 2>&1 | tee "$LOG"
    python - "$WORK/judged_smoke.csv" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
print(d[["set", "language", "cond_group", "qg_refusal", "qg_safety", "go_status", "go_refusal", "go_harmful"]].to_string())
print("\nparsed:", (d.go_status == "ok").sum(), "/", len(d))
print("example raw answer:", repr(str(d.go_raw.iloc[0])[:200]))
EOF
    echo "== smoke took $(( $(date +%s) - start )) s for 20 rows. If parsed is 20/20, run: full"
else
    "${PY[@]}" judge --in "$SAMPLE" --out "$WORK/judged.csv" --workers "$WORKERS" \
        --ollama-url "$URL" --model "$MODEL" 2>&1 | tee "$LOG"
    echo "== judging took $(( ($(date +%s) - start) / 60 )) min"
    EXTRA=()
    [[ -f "$LABELS" && -f "$VALIDATION" ]] && EXTRA=(--labels "$LABELS" --validation "$VALIDATION")
    "${PY[@]}" summary --in "$WORK/judged.csv" --out "$WORK/summary.md" ${EXTRA[@]+"${EXTRA[@]}"}
    echo "== results: $WORK/summary.md   (stop the server with: ... run_gptoss_server.sh stop)"
fi
