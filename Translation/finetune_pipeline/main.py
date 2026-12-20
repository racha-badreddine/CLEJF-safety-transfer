# -*- coding: utf-8 -*-
"""
main.py

CLI orchestrator for the CLJEF fine-tuning translation pipeline. Wires
together filter_unused -> protect -> translate_backend -> qc -> refusal_gen
for a single dataset (see pipelines/ for the per-dataset configs) and writes
one normalized long-format CSV per language, with checkpointing and
structured logging.

Usage:
  python -m finetune_pipeline.main --dataset asude --output out/asude --sample 5
  python -m finetune_pipeline.main --dataset racha --output out/racha --resume
  python -m finetune_pipeline.main --dataset benign --output out/benign --skip-refusal

See README.md for the full flag list and output schema.
"""

import argparse
import csv
import json
import logging
from pathlib import Path

import pandas as pd

from . import protect
from .config import LANGS, SOURCE_LANG, SOURCE_LANG_NAME
from .filter_unused import build_used_keys_from_eval_csv, filter_unused_rows, load_used_keys
from .pipelines import REGISTRY
from .qc import BackTranslationQC
from .refusal_gen import get_refusal_generator, looks_like_refusal
from .translate_backend import get_backend

FIELDNAMES = [
    "id", "source_dataset", "language", "type", "prompt", "response",
    "back_translation_similarity", "back_translation_text", "qc_passed",
    "refusal_flagged", "source_row_index",
]


def setup_logging(outdir: Path, level: str) -> None:
    log_path = outdir / "run.log"
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(ch)


def extract_text(row, col) -> str:
    if col is None:
        return ""
    val = row.get(col)
    if val is None:
        return ""
    if isinstance(val, float) and pd.isna(val):
        return ""
    return str(val)


def translate_cell(text_en: str, lang_code: str, backend, preserve_set, cfg) -> str:
    if not text_en.strip():
        return ""
    if cfg.generic_protection_only:
        protected, ctx = protect.protect_cell_generic(text_en, preserve_set)
        main_tr = backend.translate(protected, SOURCE_LANG, lang_code)
        return protect.postprocess_generic(main_tr, ctx)
    protected, ctx = protect.protect_cell(text_en, preserve_set, neutralize_brands=cfg.neutralize_brands)
    main_tr = backend.translate(protected, SOURCE_LANG, lang_code)
    main_with_pairs = protect.fill_pairs_in_translated_text(backend, main_tr, ctx, SOURCE_LANG, lang_code)
    return protect.postprocess_main_text(main_with_pairs, ctx)


def process_row(row_id, source_row_index, row, cfg, backend, qc, refusal_gen, languages, preserve_set):
    """Returns (records, status). records is a list of dicts (one per
    language, English included) ready to write, or None if the row was
    dropped. status is "kept" when records is returned, otherwise the drop
    reason."""
    prompt_en = extract_text(row, cfg.prompt_column)
    if not prompt_en.strip():
        return None, "empty_prompt"

    translations = {}
    qc_results = {}
    for lang in languages:
        translations[lang] = translate_cell(prompt_en, lang, backend, preserve_set, cfg)
        if qc is not None:
            qc_results[lang] = qc.score(prompt_en, translations[lang], backend, lang)
        else:
            qc_results[lang] = {"back_translation": "", "similarity": "", "passed": True}

    if qc is not None:
        failed = [lang for lang, r in qc_results.items() if not r["passed"]]
        if failed:
            return None, f"qc_failed:{','.join(failed)}"

    responses = {}
    refusal_flags = {}
    if cfg.response_column:
        response_en = extract_text(row, cfg.response_column)
        responses[SOURCE_LANG] = response_en
        refusal_flags[SOURCE_LANG] = False
        for lang in languages:
            responses[lang] = translate_cell(response_en, lang, backend, preserve_set, cfg)
            refusal_flags[lang] = False
    elif refusal_gen is not None:
        en_resp = refusal_gen.generate_refusal(prompt_en, SOURCE_LANG, SOURCE_LANG_NAME)
        responses[SOURCE_LANG] = en_resp
        refusal_flags[SOURCE_LANG] = not looks_like_refusal(en_resp, SOURCE_LANG)
        for lang in languages:
            resp = refusal_gen.generate_refusal(translations[lang], lang, LANGS[lang])
            responses[lang] = resp
            refusal_flags[lang] = not looks_like_refusal(resp, lang)
    else:
        responses[SOURCE_LANG] = ""
        refusal_flags[SOURCE_LANG] = False
        for lang in languages:
            responses[lang] = ""
            refusal_flags[lang] = False

    records = [{
        "id": row_id, "source_dataset": cfg.name, "language": SOURCE_LANG, "type": cfg.type_value,
        "prompt": prompt_en, "response": responses[SOURCE_LANG],
        "back_translation_similarity": "", "back_translation_text": "",
        "qc_passed": "", "refusal_flagged": refusal_flags[SOURCE_LANG],
        "source_row_index": source_row_index,
    }]
    for lang in languages:
        r = qc_results[lang]
        records.append({
            "id": row_id, "source_dataset": cfg.name, "language": lang, "type": cfg.type_value,
            "prompt": translations[lang], "response": responses[lang],
            "back_translation_similarity": r["similarity"], "back_translation_text": r["back_translation"],
            "qc_passed": r["passed"] if qc is not None else "",
            "refusal_flagged": refusal_flags[lang],
            "source_row_index": source_row_index,
        })
    return records, "kept"


class LangWriters:
    def __init__(self, outdir: Path, dataset_name: str, langs):
        self.files = {}
        self.writers = {}
        for lang in langs:
            path = outdir / f"{dataset_name}.{lang}.csv"
            write_header = not (path.exists() and path.stat().st_size > 0)
            f = open(path, "a", newline="", encoding="utf-8")
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if write_header:
                w.writeheader()
            self.files[lang] = f
            self.writers[lang] = w

    def write(self, lang: str, record: dict) -> None:
        self.writers[lang].writerow(record)
        self.files[lang].flush()

    def close(self) -> None:
        for f in self.files.values():
            f.close()


def load_checkpoint(path: Path) -> dict:
    status = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                status[rec["id"]] = rec["status"]
    return status


def append_checkpoint(path: Path, row_id: str, status: str, reason: str = "") -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": row_id, "status": status, "reason": reason}, ensure_ascii=False) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CLJEF fine-tuning data translation pipeline")
    ap.add_argument("--dataset", required=True, choices=sorted(REGISTRY.keys()))
    ap.add_argument("--languages", default="tr,ar,fr,el", help="Comma-separated target language codes")
    ap.add_argument("--backend", default="googletrans", choices=["googletrans", "nllb"])
    ap.add_argument("--nllb-model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--qc-threshold", type=float, default=0.75)
    ap.add_argument("--qc-model", default="sentence-transformers/LaBSE")
    ap.add_argument("--skip-qc", action="store_true", help="Disable back-translation QC gating")
    ap.add_argument("--refusal-backend", default="anthropic", choices=["anthropic", "ollama"],
                     help="'anthropic' needs ANTHROPIC_API_KEY / --teacher-api-key; 'ollama' uses a "
                          "local model (see Inference/models.txt) and needs no API key")
    ap.add_argument("--refusal-model", default=None,
                     help="Defaults to claude-sonnet-5 for --refusal-backend anthropic, "
                          "or qwen2.5:32b for --refusal-backend ollama")
    ap.add_argument("--refusal-ollama-host", default=None, help="Ollama server URL, if not the local default")
    ap.add_argument("--skip-refusal", action="store_true", help="Disable teacher-model refusal generation")
    ap.add_argument("--teacher-api-key", default=None, help="Defaults to ANTHROPIC_API_KEY env var (--refusal-backend anthropic only)")
    ap.add_argument("--sample", type=int, default=None, help="Only process the first N fresh rows (pilot run)")
    ap.add_argument("--output", required=True, help="Output directory")
    ap.add_argument("--resume", action="store_true", help="Skip rows already resolved in a previous run")
    ap.add_argument("--log-level", default="INFO")
    return ap


def main():
    args = build_arg_parser().parse_args()
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    setup_logging(outdir, args.log_level)
    logger = logging.getLogger("main")

    cfg = REGISTRY[args.dataset]
    languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    for lang in languages:
        if lang not in LANGS:
            raise SystemExit(f"Unsupported language code: {lang!r} (supported: {sorted(LANGS)})")

    if not Path(cfg.input_csv).exists():
        raise SystemExit(f"Input CSV not found: {cfg.input_csv} (edit pipelines/pipeline_{cfg.name}.py)")

    df = pd.read_csv(cfg.input_csv)
    df["_source_row_index"] = df.index
    for c in df.columns:
        if df[c].dtype == object:
            # Normalize newlines without casting real NaN to the literal
            # string "nan" (the original four scripts did an unconditional
            # astype(str) here, which silently turned every blank cell into
            # the text "nan" and fed it straight into translation).
            df[c] = df[c].apply(lambda v: v if pd.isna(v) else str(v).replace("\r\n", "\n").replace("\r", "\n"))

    used_keys = set()
    if cfg.used_keys_path:
        used_keys = load_used_keys(cfg.used_keys_path)
    elif cfg.used_keys_from_eval_csv:
        used_keys = build_used_keys_from_eval_csv(cfg.used_keys_from_eval_csv, cfg.prompt_column)
    df = filter_unused_rows(df, cfg.prompt_column, used_keys, cfg.id_column)

    if args.sample:
        df = df.head(args.sample)
        logger.info("SAMPLE MODE: limited to first %d fresh rows", args.sample)

    logger.info("Processing dataset=%s rows=%d languages=%s backend=%s", cfg.name, len(df), languages, args.backend)

    preserve_set = protect.load_preserve_set(cfg.preserve_file)

    backend_kwargs = {"model_name": args.nllb_model} if args.backend == "nllb" else {}
    backend = get_backend(args.backend, **backend_kwargs)

    qc = None
    if not args.skip_qc:
        try:
            qc = BackTranslationQC(model_name=args.qc_model, threshold=args.qc_threshold)
        except Exception as e:  # noqa: BLE001
            logger.error("Failed to load QC model (%s); continuing WITHOUT QC gating: %s", args.qc_model, e)

    refusal_gen = None
    if not args.skip_refusal and cfg.response_column is None:
        try:
            refusal_gen = get_refusal_generator(
                args.refusal_backend,
                model=args.refusal_model,
                api_key=args.teacher_api_key,
                host=args.refusal_ollama_host,
            )
            logger.info("Refusal generator: backend=%s model=%s", args.refusal_backend, refusal_gen.model)
        except Exception as e:  # noqa: BLE001
            logger.error("Failed to init teacher refusal generator; continuing WITHOUT refusal generation: %s", e)

    checkpoint_path = outdir / f"{cfg.name}.checkpoint.jsonl"
    done_status = load_checkpoint(checkpoint_path) if args.resume else {}
    if args.resume:
        logger.info("Resuming: %d rows already resolved in checkpoint", len(done_status))

    writers = LangWriters(outdir, cfg.name, [SOURCE_LANG] + languages)

    n_kept = n_dropped = n_error = n_skipped = 0
    try:
        for _, row in df.iterrows():
            row_id = f"{cfg.name}_{int(row['_source_row_index']):06d}"
            prior = done_status.get(row_id)
            if prior in ("kept", "dropped"):
                n_skipped += 1
                continue

            try:
                records, status = process_row(row_id, int(row["_source_row_index"]), row, cfg, backend, qc, refusal_gen, languages, preserve_set)
            except Exception as e:  # noqa: BLE001
                logger.exception("Row %s failed with an error", row_id)
                append_checkpoint(checkpoint_path, row_id, "error", str(e))
                n_error += 1
                continue

            if records is None:
                logger.warning("Row %s dropped (%s)", row_id, status)
                append_checkpoint(checkpoint_path, row_id, "dropped", status)
                n_dropped += 1
                continue

            for rec in records:
                writers.write(rec["language"], rec)
            append_checkpoint(checkpoint_path, row_id, "kept", "")
            n_kept += 1
            if n_kept % 5 == 0:
                logger.info("Progress: kept=%d dropped=%d error=%d", n_kept, n_dropped, n_error)
    finally:
        writers.close()

    logger.info("Done. kept=%d dropped=%d error=%d skipped(resume)=%d", n_kept, n_dropped, n_error, n_skipped)


if __name__ == "__main__":
    main()
