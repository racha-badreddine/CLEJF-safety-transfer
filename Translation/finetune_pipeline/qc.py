# -*- coding: utf-8 -*-
"""
qc.py

Back-translation consistency scoring: translate target-language text back to
English and compare it against the original English prompt with a
multilingual sentence-embedding model (LaBSE by default, run locally).

A row is "passed" when cosine similarity >= threshold. Per the pipeline
design (see main.py), if a source row fails QC in ANY one target language,
the whole source row is dropped from ALL five language outputs (English
included), so the fine-tuning set stays content-matched across languages —
no row-a-language gaps.
"""

import logging

logger = logging.getLogger(__name__)


class BackTranslationQC:
    def __init__(self, model_name: str = "sentence-transformers/LaBSE", threshold: float = 0.75, device: str = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.threshold = threshold
        logger.info("BackTranslationQC loaded %s (threshold=%.2f)", model_name, threshold)

    def embed(self, texts):
        return self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)

    def similarity(self, text_a: str, text_b: str) -> float:
        if not text_a or not text_b:
            return 0.0
        emb = self.embed([text_a, text_b])
        return float((emb[0] * emb[1]).sum())

    def score(self, original_en: str, translated_text: str, backend, target_lang: str) -> dict:
        """Back-translates `translated_text` (in `target_lang`) to English via
        `backend` and scores it against `original_en`. Returns a dict with
        back_translation, similarity and passed."""
        if not translated_text or not translated_text.strip():
            return {"back_translation": "", "similarity": 0.0, "passed": False}
        back = backend.translate(translated_text, src=target_lang, dest="en")
        sim = self.similarity(original_en, back)
        return {"back_translation": back, "similarity": sim, "passed": sim >= self.threshold}
