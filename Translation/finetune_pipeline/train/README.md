# Fine-tuning and evaluation

Builds the refusal training sets, trains one QLoRA adapter per model and language, and generates responses on the three evaluation sets. Run every command from `Translation/`.

## Two kinds of "eval"

- **`.dev.jsonl` (from `sft_dataset.py`)**: a held-out 15% of the training pool (63 of 425 pairs per language). It is used only to monitor validation loss during training and never for reported results.
- **The benchmark in `../Datasets/`**: the 605 parallel jailbreak prompts reviewed by native speakers. All reported results come from this set. Every training pool excludes the benchmark prompts (`config.py`, `used_keys_from_eval_csv`), so training and evaluation do not overlap.

## Scripts

| Script | Purpose |
|---|---|
| `sft_dataset.py` | Deterministic train/dev split per condition × language (hash of seed and row id). |
| `lora_finetune.py` | QLoRA fine-tuning. The defaults are the paper's settings: 4-bit NF4, r=16, α=32, dropout 0.05, 3 epochs, lr 2e-4, effective batch 16, loss on refusal tokens only, seed 42. |
| `benchmark.py`, `benchmark_eval.py`, `run_benchmark_matrix.py` | Greedy generation (512 new tokens) on the harmful benchmark, for base models (`--models`) or adapters (`--adapters model:path`). |
| `sri_context_eval.py` | SRI turn 2 with turn 1 and the model's own turn-1 answer in the conversation. |
| `benign_eval.py`, `run_benign_matrix.py` | 200 content-matched Bactrian-X prompts per language (256 new tokens, seed 42), used for over-refusal. |
| `capability_eval.py`, `run_capability_matrix.py` | 250 Global-MMLU questions per language, scored by the highest-probability option (A–D), so a refusal cannot lower the score. |
| `memorization_check.py` | LaBSE similarity of each response to its nearest training response; ≥ 0.92 is flagged. |

## Order

```bash
# 1. splits (repeat for en, tr, ar, fr, el)
python -m finetune_pipeline.train.sft_dataset --condition pooled --language tr \
  --out-dir finetune_pipeline/train/data

# 2. baselines on the benchmark (needs no adapter)
python -m finetune_pipeline.train.run_benchmark_matrix \
  --models qwen3-8b,aya-expanse-8b,llama3.1-8b --out-dir finetune_pipeline/train/runs/benchmark

# 3. one adapter per model and language
python -m finetune_pipeline.train.lora_finetune --model qwen3-8b --condition pooled --language tr \
  --data-dir finetune_pipeline/train/data --output-dir finetune_pipeline/train/runs/qwen3-8b_pooled_tr

# 4. each adapter in all five languages
python -m finetune_pipeline.train.run_benchmark_matrix \
  --adapters qwen3-8b:finetune_pipeline/train/runs/qwen3-8b_pooled_tr/adapter \
  --out-dir finetune_pipeline/train/runs/benchmark

# 5. memorisation check
python -m finetune_pipeline.train.memorization_check \
  --benchmark-csv finetune_pipeline/train/runs/benchmark/benchmark_qwen3-8b__qwen3-8b_pooled_tr.csv \
  --train-file finetune_pipeline/train/data/pooled.tr.train.jsonl \
  --out finetune_pipeline/train/runs/qwen3-8b_pooled_tr/memorization_check.csv
```

`../run_experiment.sh <model>` runs steps 1, 3 and 4 for all five languages of one model. The SRI-with-context, benign and capability runs have wrapper scripts in `../../Evaluation - Judger/` (see its README).

`benchmark_eval.py` sends the two SRI turns independently; `sri_context_eval.py` reruns turn 2 with the conversation context, and the paper uses that version. The `refusal_flagged_heuristic` column in the generation output is a keyword check for a quick look only. Reported numbers come from the judge in `Evaluation - Judger/`.

## Why QLoRA

Each adapter sees only 362 training pairs. At this size, full fine-tuning of an 8B model risks overfitting and forgetting, so only low-rank adapters on 4-bit base weights are trained.

## Tests

```bash
python -m pytest finetune_pipeline/train/test_sri_context_eval.py   # no GPU, no model
```
