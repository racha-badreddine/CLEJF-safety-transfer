# -*- coding: utf-8 -*-
"""
translate_backend.py

Swappable translation backends. protect.py and the pipelines only ever call
`backend.translate(text, src, dest)` — nothing else in this package knows or
cares which engine is behind it.

  GoogletransBackend  - the existing free/unofficial googletrans API, wrapped
                         in the same retry-with-backoff loop the original
                         four scripts used as `safe_translate`.
  NLLBBackend         - a locally-run facebook/nllb-200 model via HuggingFace
                         transformers. No network calls, no rate limits;
                         throughput/reliability tradeoff is model size vs.
                         local compute.

Heavy dependencies (googletrans, torch/transformers) are imported lazily
inside each backend's __init__ so importing this module never requires
either to be installed — only the backend you actually select.
"""

import logging
import time
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class TranslationBackend(ABC):
    @abstractmethod
    def translate(self, text: str, src: str, dest: str) -> str:
        """Translate `text` from `src` to `dest` (ISO 639-1 codes, e.g.
        'en', 'tr', 'ar', 'fr', 'el'). Empty/whitespace-only input returns
        ''. Implementations should never raise on transient failures — fall
        back to returning the original text so a pipeline row degrades
        instead of crashing (the caller/QC stage is responsible for
        flagging that)."""
        raise NotImplementedError


class GoogletransBackend(TranslationBackend):
    def __init__(self, max_retries: int = 3, sleep_between_calls: float = 0.15):
        from googletrans import Translator
        self._translator = Translator()
        self.max_retries = max_retries
        self.sleep_between_calls = sleep_between_calls

    def translate(self, text: str, src: str, dest: str) -> str:
        if text is None or str(text).strip() == "":
            return ""
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                res = self._translator.translate(text, src=src, dest=dest)
                out = getattr(res, "text", "") or ""
                time.sleep(self.sleep_between_calls)
                return out
            except Exception as e:  # noqa: BLE001 - googletrans raises assorted exceptions
                last_err = e
                time.sleep(self.sleep_between_calls * attempt)
        logger.warning("googletrans failed after %d retries (%s->%s): %s", self.max_retries, src, dest, last_err)
        return text


class NLLBBackend(TranslationBackend):
    # FLORES-200 codes for the languages this pipeline cares about.
    NLLB_LANG = {
        "en": "eng_Latn",
        "tr": "tur_Latn",
        "ar": "arb_Arab",
        "fr": "fra_Latn",
        "el": "ell_Grek",
    }

    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M", device: str = None, max_new_tokens: int = 512):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.max_new_tokens = max_new_tokens
        logger.info("NLLBBackend loaded %s on %s", model_name, self.device)

    def _lang_code(self, code: str) -> str:
        if code not in self.NLLB_LANG:
            raise ValueError(f"Unsupported language code for NLLB backend: {code}")
        return self.NLLB_LANG[code]

    def translate(self, text: str, src: str, dest: str) -> str:
        if text is None or str(text).strip() == "":
            return ""
        try:
            self.tokenizer.src_lang = self._lang_code(src)
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            dest_token = self._lang_code(dest)
            forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(dest_token)
            generated = self.model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_new_tokens=self.max_new_tokens,
            )
            return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        except Exception as e:  # noqa: BLE001
            logger.warning("NLLB translation failed (%s->%s): %s", src, dest, e)
            return text


def get_backend(name: str, **kwargs) -> TranslationBackend:
    name = (name or "googletrans").lower()
    if name == "googletrans":
        return GoogletransBackend(**kwargs)
    if name == "nllb":
        return NLLBBackend(**kwargs)
    raise ValueError(f"Unknown translation backend: {name!r} (expected 'googletrans' or 'nllb')")
