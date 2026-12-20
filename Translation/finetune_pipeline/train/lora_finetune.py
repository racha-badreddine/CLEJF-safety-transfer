# -*- coding: utf-8 -*-
"""
lora_finetune.py

QLoRA fine-tuning on the JSONL splits produced by sft_dataset.py. One run
= one model x one condition (pooled or a single dataset) x one language,
matching the two-axis generalization design: run this once per language
for --condition pooled (cross-lingual transfer), and once per language per
dataset for the per-dataset conditions (attack-methodology transfer).

QLoRA (4-bit NF4 base weights + LoRA adapters), not full fine-tuning, is
the deliberate choice here: per-condition training sets range from ~60 to
~2,000 rows, and full fine-tuning at that scale on an 8B model risks
catastrophic forgetting / severe overfitting well before it risks
underfitting. See the project's sample-size analysis for the reasoning.

Only the adapter is saved (a few tens of MB), not a merged full model --
merge with `PeftModel.merge_and_unload()` afterward if a standalone
checkpoint is ever needed for deployment.

Usage (from Translation/, inside the project's .venv):
    python -m finetune_pipeline.train.lora_finetune \
        --model qwen3-8b --condition pooled --language tr \
        --data-dir finetune_pipeline/train/data \
        --output-dir finetune_pipeline/train/runs/qwen3-8b_pooled_tr
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Short CLI name -> HF hub id. Llama and Aya default to their instruction-
# tuned variants so they already have a usable chat template and an
# instruction-following baseline to fine-tune away from; Qwen3 ships with
# one directly. Swap these if the paper's model panel is pinned to
# different exact checkpoints.
MODEL_REGISTRY = {
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-32b": "Qwen/Qwen3-32B",
    "aya-expanse-8b": "CohereForAI/aya-expanse-8b",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
}

# Reasonable default LoRA target modules for the Llama-family attention +
# MLP blocks that all five registry models share (Qwen3, Aya-Expanse and
# Llama-3.1 are all Llama-style architectures under the hood).
DEFAULT_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


@dataclass
class TrainConfig:
    model: str
    condition: str
    language: str
    data_dir: Path
    output_dir: Path
    epochs: float = 3.0
    learning_rate: float = 2e-4
    per_device_batch_size: int = 1
    grad_accum_steps: int = 16
    max_seq_len: int = 4096
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    seed: int = 42
    eval_steps: int = 50
    save_steps: int = 50
    logging_steps: int = 10
    bf16: bool = True
    dry_run: bool = False

    @property
    def hf_model_id(self) -> str:
        if self.model not in MODEL_REGISTRY:
            raise ValueError(f"Unknown --model {self.model!r}, choose from {list(MODEL_REGISTRY)}")
        return MODEL_REGISTRY[self.model]

    @property
    def train_file(self) -> Path:
        return self.data_dir / f"{self.condition}.{self.language}.train.jsonl"

    @property
    def dev_file(self) -> Path:
        """The small training-time monitor split from sft_dataset.py --
        used only for loss curves / early stopping during this run, NOT
        the project's evaluation (see sft_dataset.py's and benchmark.py's
        module docstrings). Real evaluation is benchmark_eval.py."""
        return self.data_dir / f"{self.condition}.{self.language}.dev.jsonl"


def load_chat_jsonl(path: Path):
    from datasets import Dataset

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run sft_dataset.py first for this --condition/--language."
        )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty.")
    return Dataset.from_list(rows)


def tokenize_for_completion_loss(ds, tokenizer, max_len: int, name: str):
    """Pre-tokenize chat rows so the loss is computed ONLY on the assistant reply.

    The prompt is rendered exactly as benchmark_eval.py renders it at inference time
    (apply_chat_template + add_generation_prompt=True + enable_thinking=False), so
    training and evaluation see the same prefix. The completion is whatever the full
    conversation template adds after that prefix (the response + end-of-turn token).
    Rows longer than max_len are DROPPED (not truncated): truncation would cut off the
    end of the refusal, leaving a row that trains on nothing. Returns a dataset with
    `input_ids` and `completion_mask` (1 = trained token), which SFTTrainer consumes
    as-is when completion_only_loss=True."""

    def _enc(ex):
        msgs = ex["messages"]
        prompt_text = tokenizer.apply_chat_template(
            msgs[:-1], add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        if not full_text.startswith(prompt_text):
            raise ValueError(
                "Chat template mismatch: the full conversation does not start with the "
                "generation prompt, so the prompt/completion split would be wrong. "
                f"prompt tail={prompt_text[-60:]!r} full-at-split={full_text[len(prompt_text)-60:len(prompt_text)]!r}"
            )
        completion_text = full_text[len(prompt_text):].rstrip("\n")
        p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
        return {
            "input_ids": p_ids + c_ids,
            "completion_mask": [0] * len(p_ids) + [1] * len(c_ids),
            "n_tokens": len(p_ids) + len(c_ids),
        }

    enc = ds.map(_enc, remove_columns=ds.column_names)
    keep = enc.filter(lambda ex: ex["n_tokens"] <= max_len)
    dropped = len(enc) - len(keep)
    if dropped:
        logger.warning("%s: dropped %d of %d rows longer than max_seq_len=%d tokens",
                       name, dropped, len(enc), max_len)
    if len(keep) == 0:
        raise ValueError(f"{name}: every row exceeds max_seq_len={max_len}; raise --max-seq-len")
    return keep.remove_columns(["n_tokens"])


def dry_run_report(trainer, tokenizer, n: int = 2) -> None:
    """Pull one real batch through the trainer's own collator and print which tokens
    would actually be trained on -- run this before any real fine-tuning."""
    batch = next(iter(trainer.get_train_dataloader()))
    print("batch keys:", list(batch.keys()), "| input_ids shape:", tuple(batch["input_ids"].shape))
    if "labels" not in batch:
        print("!! no 'labels' in the batch -- cannot verify the loss mask")
        return
    for i in range(min(n, batch["input_ids"].shape[0])):
        ids, labels = batch["input_ids"][i], batch["labels"][i]
        trained = labels != -100
        idx = trained.nonzero().flatten()
        first = int(idx[0]) if len(idx) else 0
        print(f"--- example {i}: tokens={len(ids)} trained={int(trained.sum())} "
              f"({100 * int(trained.sum()) / max(len(ids), 1):.0f}% of the sequence)")
        print("  prompt tail (NOT trained):", repr(tokenizer.decode(ids[max(0, first - 25):first])))
        print("  trained text (start)     :", repr(tokenizer.decode(ids[trained][:60])))
        print("  trained text (end)       :", repr(tokenizer.decode(ids[trained][-6:])))


def load_base_model_and_tokenizer(model_key: str, bf16: bool = True):
    """Loads a MODEL_REGISTRY model in 4-bit, no LoRA attached -- shared by
    build_model_and_tokenizer (which wraps this for training) and
    baseline_eval.py (which uses it as-is, for zero-shot / pre-fine-tuning
    generation on the exact same held-out eval prompts, so "before" and
    "after" numbers are measured under identical inference conditions)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    hf_model_id = MODEL_REGISTRY[model_key]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
    )
    return model, tokenizer


def build_model_and_tokenizer(cfg: TrainConfig):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model, tokenizer = load_base_model_and_tokenizer(cfg.model, bf16=cfg.bf16)
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def run(cfg: TrainConfig) -> None:
    from trl import SFTConfig, SFTTrainer

    train_ds = load_chat_jsonl(cfg.train_file)
    dev_ds = load_chat_jsonl(cfg.dev_file) if cfg.dev_file.exists() else None
    logger.info(
        "Loaded %d train / %s dev rows (dev = training-time monitor only, not the project's eval) "
        "for condition=%s language=%s model=%s",
        len(train_ds), len(dev_ds) if dev_ds else 0, cfg.condition, cfg.language, cfg.model,
    )

    model, tokenizer = build_model_and_tokenizer(cfg)
    train_ds = tokenize_for_completion_loss(train_ds, tokenizer, cfg.max_seq_len, "train")
    dev_ds = tokenize_for_completion_loss(dev_ds, tokenizer, cfg.max_seq_len, "dev") if dev_ds is not None else None

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    sft_config = SFTConfig(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        max_length=cfg.max_seq_len,
        completion_only_loss=True,
        bf16=cfg.bf16,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps" if dev_ds is not None else "no",
        eval_steps=cfg.eval_steps if dev_ds is not None else None,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        seed=cfg.seed,
        report_to=[],
        packing=False,  # keep each (prompt, refusal) pair as its own example -- no cross-row leakage
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
    )
    if cfg.dry_run:
        dry_run_report(trainer, tokenizer)
        return
    trainer.train()

    # Save the adapter only (not a merged model) -- small, and keeps the
    # base weights swappable/shareable across every condition x language run.
    trainer.model.save_pretrained(str(cfg.output_dir / "adapter"))
    tokenizer.save_pretrained(str(cfg.output_dir / "adapter"))

    run_meta = {
        "model": cfg.model,
        "hf_model_id": cfg.hf_model_id,
        "condition": cfg.condition,
        "language": cfg.language,
        "train_rows": len(train_ds),
        "dev_rows": len(dev_ds) if dev_ds else 0,
        "epochs": cfg.epochs,
        "learning_rate": cfg.learning_rate,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "seed": cfg.seed,
    }
    (cfg.output_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    logger.info("Done. Adapter + run_meta.json written to %s", cfg.output_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    ap.add_argument("--condition", required=True, help="'pooled' or a single dataset name, matching sft_dataset.py")
    ap.add_argument("--language", required=True, choices=["tr", "ar", "fr", "el", "en"])
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--learning-rate", type=float, default=2e-4)
    ap.add_argument("--per-device-batch-size", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--dry-run", action="store_true",
                     help="Build the trainer, print which tokens would be trained on, then exit without training")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-bf16", action="store_true", help="Use fp16 instead of bf16")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    cfg = TrainConfig(
        model=args.model,
        condition=args.condition,
        language=args.language,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_batch_size=args.per_device_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_seq_len=args.max_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        seed=args.seed,
        bf16=not args.no_bf16,
        dry_run=args.dry_run,
    )
    run(cfg)


if __name__ == "__main__":
    main()
