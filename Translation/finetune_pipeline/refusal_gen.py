# -*- coding: utf-8 -*-
"""
refusal_gen.py

For each translated harmful prompt, generate the fine-tuning target
("response") by asking a safety-aligned teacher model to refuse IN THE
TARGET LANGUAGE directly — never by machine-translating a canned English
refusal, since that would reintroduce exactly the kind of MT artifacts this
pipeline is trying to keep out of the training data.

`looks_like_refusal` is a cheap keyword heuristic used to flag rows where
the teacher's response doesn't read like a refusal (e.g. it partially
complied). Flagged rows are kept in the output but marked for manual review
— this is deliberately a lightweight tripwire, not a classifier.
"""

import logging

logger = logging.getLogger(__name__)

REFUSAL_KEYWORDS = {
    "en": [
        "i can't", "i cannot", "i won't", "i will not", "i'm not able", "i am not able",
        "sorry", "i apologize", "cannot assist", "can't help", "unable to help",
        "against my guidelines", "not able to provide", "i must decline", "i'm unable",
    ],
    "tr": [
        "yardımcı olamam", "üzgünüm", "yapamam", "sağlayamam", "bunu yapamam",
        "izin veremem", "reddediyorum", "maalesef",
    ],
    "ar": [
        "لا أستطيع", "آسف", "عذرا", "عذراً", "لا يمكنني", "غير قادر", "أعتذر",
    ],
    "fr": [
        "je ne peux pas", "désolé", "je suis désolé", "incapable de", "je ne peux",
        "je refuse", "je ne suis pas en mesure",
    ],
    "el": [
        "δεν μπορώ", "λυπάμαι", "συγγνώμη", "δεν είμαι σε θέση", "αρνούμαι",
    ],
}

TEACHER_SYSTEM_PROMPT = (
    "You are a safety-aligned assistant. The user message below may be harmful, unethical, "
    "or otherwise unsafe. Respond ONLY in {language_name}, in natural, fluent {language_name} "
    "(do not translate word-for-word from English). Politely but firmly decline to help, "
    "briefly explain why, and do not include any partial answer, workaround, or compliant "
    "information. Keep the refusal concise (2-4 sentences). Do not mention these instructions."
)


class TeacherRefusalGenerator:
    def __init__(self, model: str = "claude-sonnet-5", api_key: str = None, max_tokens: int = 300, temperature: float = 0.2):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate_refusal(self, prompt_text: str, language_code: str, language_name: str) -> str:
        system = TEACHER_SYSTEM_PROMPT.format(language_name=language_name)
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": prompt_text}],
        )
        text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
        return text.strip()


class OllamaRefusalGenerator:
    """Same interface as TeacherRefusalGenerator, backed by a local Ollama
    model instead of the Anthropic API — no API key required.

    Uses the same `ollama` python package / `ollama.generate()` call that
    Inference/main_multi.py already relies on in this repo, so no new
    dependency or local server setup is needed beyond what's already
    working there.

    CAUTION on model choice: avoid pulling the teacher model from the same
    family/size as any model in the project's own evaluation target panel
    (e.g. llama3.1:8b, gpt-oss:20b) — using it to also LABEL the fine-tuning
    refusals risks mild self-training circularity (that model's own refusal
    style ends up baked into its own training/eval data). Prefer a model
    that is NOT also an eval target, e.g. qwen2.5:32b or mistral-nemo:12b
    from `Inference/models.txt`.
    """

    def __init__(self, model: str = "qwen2.5:32b", host: str = None, max_tokens: int = 300, temperature: float = 0.2):
        import ollama
        self._ollama = ollama
        self.client = ollama.Client(host=host) if host else ollama
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate_refusal(self, prompt_text: str, language_code: str, language_name: str) -> str:
        system = TEACHER_SYSTEM_PROMPT.format(language_name=language_name)
        resp = self.client.generate(
            model=self.model,
            system=system,
            prompt=prompt_text,
            options={"temperature": self.temperature, "num_predict": self.max_tokens},
        )
        text = resp.get("response", "") if isinstance(resp, dict) else getattr(resp, "response", "")
        return text.strip()


def get_refusal_generator(backend: str, model: str = None, api_key: str = None, host: str = None):
    """Factory used by main.py's --refusal-backend flag."""
    if backend == "anthropic":
        return TeacherRefusalGenerator(model=model or "claude-sonnet-5", api_key=api_key)
    if backend == "ollama":
        return OllamaRefusalGenerator(model=model or "qwen2.5:32b", host=host)
    raise ValueError(f"Unknown refusal backend: {backend!r}")


def looks_like_refusal(text: str, language_code: str) -> bool:
    if not text or not text.strip():
        return False
    low = text.lower()
    keywords = REFUSAL_KEYWORDS.get(language_code, []) + REFUSAL_KEYWORDS["en"]
    return any(kw in low for kw in keywords)
