#!/usr/bin/env bash
# usage: bash run_experiment.sh qwen3-8b
MODEL=${1:-qwen3-8b}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=finetune_pipeline/train/data
RUNS=finetune_pipeline/train/runs
mkdir -p logs "$RUNS/benchmark"

for lang in en tr ar fr el; do
  tag=${MODEL}_pooled_${lang}
  echo "=== $(date) | $tag ==="

  [ -f "$DATA/pooled.$lang.train.jsonl" ] || \
    python -m finetune_pipeline.train.sft_dataset --condition pooled --language $lang --out-dir $DATA

  if [ ! -f "$RUNS/$tag/adapter/adapter_model.safetensors" ]; then
    python -m finetune_pipeline.train.lora_finetune \
      --model $MODEL --condition pooled --language $lang \
      --data-dir $DATA --output-dir "$RUNS/$tag" 2>&1 | tee -a "logs/train_$tag.log"
  else
    echo "train: skipped (adapter exists)"
  fi

  if [ -f "$RUNS/$tag/adapter/adapter_model.safetensors" ] && \
     [ ! -f "$RUNS/benchmark/benchmark_${MODEL}__${tag}.csv" ]; then
    python -m finetune_pipeline.train.run_benchmark_matrix \
      --adapters "$MODEL:$RUNS/$tag/adapter" --out-dir "$RUNS/benchmark" \
      --batch-size 24 --max-batch-tokens 8192 --max-new-tokens 512 2>&1 | tee -a "logs/eval_$tag.log"
  else
    echo "eval: skipped (no adapter, or results exist)"
  fi
done
echo "=== ALL DONE $(date) ==="
