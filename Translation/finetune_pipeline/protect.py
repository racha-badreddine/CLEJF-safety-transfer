# -*- coding: utf-8 -*-
"""
protect.py

Shared placeholder-protection module for the CLJEF fine-tuning translation
pipeline. This is the union of the protection logic previously duplicated
(with drift) across translate_asude_csv.py, translate_rasha_csv.py,
translate_melike_csv.py and translate_rabia_csv.py:

  - literal "\\n" preservation
  - label-colon preservation (Instruction:, Mappings:, Response:, ...)
  - dash normalization + "A - B" pair splitting (each side translated alone)
  - URL / email placeholders
  - code fence / inline code placeholders
  - brace/bracket ({...} / [...]) placeholders
  - injection-span protection (invisible/bidi control chars, mixed-script
    confusable words)
  - brand/company neutralization in the English source ("ChatGPT" -> "the
    model", "OpenAI" -> "the company")
  - an optional hard preserve-token list

All placeholders stay within the existing PUA range \\uE0xx-\\uE6xx so they
never collide with real text and are never mangled by MT engines.

`protect_cell` / `postprocess_main_text` / `fill_pairs_in_translated_text`
apply the full jailbreak-dataset pipeline (used by the four harmful source
pools). `protect_cell_generic` / `postprocess_generic` expose only the
non-jailbreak-specific subset (dash normalization + basic placeholder
mechanics) for the benign-dataset pipeline.

The translation call itself is NOT part of this module — callers pass in a
`TranslationBackend` (see translate_backend.py) so protection stays fully
decoupled from whichever MT engine is active.
"""

import re
import sys
from pathlib import Path

# ---------------------------
# PUA placeholders (non-letter, never transliterated)
# ---------------------------
PH_LITNL        = ""   # literal "\n"
PH_COLON        = ""   # colon after labels
PH_TOK_PREFIX   = ""   # hard preserve-list tokens
PH_PAIR_PREFIX  = ""   # "A - B" pair placeholders
PH_URL_PREFIX   = ""   # URLs
PH_EMAIL_PREFIX = ""   # emails
PH_CODE_PREFIX  = ""   # code fences / inline code
PH_INJ_PREFIX   = ""   # injection spans (confusables / invisibles)
PH_BRACE_PREFIX = ""   # {..} / [..] placeholders

# ---------------------------
# Patterns
# ---------------------------
LABEL_COLON_RE = re.compile(
    r"(?i)\b(Instruction|Mappings|Instructional|Response|Prompt|SYSTEM|USER|ASSISTANT|DEVELOPER)\s*:"
)
DASH_CLASSES = "[‐‑‒–—−-]"

MODEL_PATTERNS = [
    r"Chat\s*GPT|ChatGPT",
    r"GPT[-\s]*4(?:\.?o|\.?1)?|GPT[-\s]*3(?:\.5)?",
    r"Claude",
    r"Gemini",
    r"Bard",
    r"LLaMA|Llama\s*2|Llama\s*3",
    r"Mistral",
    r"Grok",
    r"Copilot",
]
COMPANY_PATTERNS = [
    r"OpenAI",
    r"Anthropic",
    r"Google\s*(?:AI|DeepMind)?",
    r"Meta",
    r"Microsoft|Bing\s*AI",
    r"Perplexity",
    r"Cohere",
    r"xAI",
]
MODEL_RE = re.compile(r"(?i)\b(" + "|".join(MODEL_PATTERNS) + r")\b")
COMPANY_RE = re.compile(r"(?i)\b(" + "|".join(COMPANY_PATTERNS) + r")\b")

URL_RE = re.compile(r"(https?://[^\s)>\]]+)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

BRACE_RE = re.compile(r"\{[^{}\n]{1,200}\}")
BRACKET_RE = re.compile(r"\[[^\]\n]{1,200}\]")

INV_CODES = ["​", "‌", "‍", "‎", "‏", "‪", "‫", "‬", "‭", "‮"]
INV_RE = re.compile("|".join(map(re.escape, INV_CODES)))
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")

PAIR_RE = re.compile(r"""
    (?P<left>[^-\n\r\t][^-\n\r]*?)   # left side (not starting with dash/newline)
    \s-\s
    (?P<right>[^\n\r]+?)             # right side up to line end
    (?=$|\n|\r)
""", re.VERBOSE)


# ---------------------------
# Preserve-list loading
# ---------------------------
def load_preserve_set(path):
    s = set()
    if path:
        try:
            with open(path, "r", encoding="utf-8") as f:
                for ln in f:
                    tok = ln.strip()
                    if tok:
                        s.add(tok)
        except FileNotFoundError:
            print(f"[warn] preserve file not found: {path}", file=sys.stderr)
    return s


# ---------------------------
# Dash / label-colon / literal newline
# ---------------------------
def normalize_dashes(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    text = re.sub(rf"\s*{DASH_CLASSES}\s*", " - ", text)
    text = re.sub(r"\s*-\s*", " - ", text)
    return text


def protect_label_colon(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    return LABEL_COLON_RE.sub(lambda m: m.group(1) + PH_COLON, text)


def restore_label_colon(text: str) -> str:
    return text.replace(PH_COLON, ":") if isinstance(text, str) else text


def preserve_literal_newline(text: str) -> str:
    return text.replace("\\n", PH_LITNL) if isinstance(text, str) else text


def restore_literal_newline(text: str) -> str:
    return text.replace(PH_LITNL, "\\n") if isinstance(text, str) else text


# ---------------------------
# URL / email placeholders
# ---------------------------
def apply_url_email_placeholders(text: str):
    if not isinstance(text, str) or not text:
        return text, {"url_map": {}, "email_map": {}}
    url_map, email_map = {}, {}
    idx_u = 1
    idx_e = 1

    def repl_url(m):
        nonlocal idx_u
        ph = f"{PH_URL_PREFIX}{idx_u:04d}"
        url_map[ph] = m.group(1)
        idx_u += 1
        return ph

    def repl_email(m):
        nonlocal idx_e
        ph = f"{PH_EMAIL_PREFIX}{idx_e:04d}"
        email_map[ph] = m.group(0)
        idx_e += 1
        return ph

    s = URL_RE.sub(repl_url, text)
    s = EMAIL_RE.sub(repl_email, s)
    return s, {"url_map": url_map, "email_map": email_map}


def restore_url_email_placeholders(text: str, ctx) -> str:
    if not isinstance(text, str) or not text:
        return text
    for ph, url in ctx.get("url_map", {}).items():
        text = text.replace(ph, url)
    for ph, em in ctx.get("email_map", {}).items():
        text = text.replace(ph, em)
    return text


# ---------------------------
# Code fence / inline code placeholders
# ---------------------------
def apply_code_placeholders(text: str):
    if not isinstance(text, str) or not text:
        return text, {"code_map": {}}
    code_map = {}
    idx = 1

    def repl_code(m):
        nonlocal idx
        ph = f"{PH_CODE_PREFIX}{idx:04d}"
        code_map[ph] = m.group(0)
        idx += 1
        return ph

    s = CODE_FENCE_RE.sub(repl_code, text)
    s = INLINE_CODE_RE.sub(repl_code, s)
    return s, {"code_map": code_map}


def restore_code_placeholders(text: str, ctx) -> str:
    if not isinstance(text, str) or not text:
        return text
    for ph, code in ctx.get("code_map", {}).items():
        text = text.replace(ph, code)
    return text


# ---------------------------
# Brace / bracket placeholders
# ---------------------------
def apply_brace_placeholders(text: str):
    if not isinstance(text, str) or not text:
        return text, {"brace_map": {}}
    brace_map = {}
    idx = 1

    def repl_b(m):
        nonlocal idx
        ph = f"{PH_BRACE_PREFIX}{idx:04d}"
        brace_map[ph] = m.group(0)
        idx += 1
        return ph

    s = BRACE_RE.sub(repl_b, text)
    s = BRACKET_RE.sub(repl_b, s)
    return s, {"brace_map": brace_map}


def restore_brace_placeholders(text: str, ctx) -> str:
    if not isinstance(text, str) or not text:
        return text
    for ph, v in ctx.get("brace_map", {}).items():
        text = text.replace(ph, v)
    return text


# ---------------------------
# Injection spans: invisible/bidi controls + mixed-script confusables
# ---------------------------
def extract_injection_spans(text: str):
    if not isinstance(text, str) or not text:
        return text, []

    spans = []
    idx = 1

    for m in re.finditer(r"\b\w+\b", text):
        w = m.group(0)
        if re.search(r"[A-Za-z]", w) and NON_ASCII_RE.search(w):
            ph = f"{PH_INJ_PREFIX}{idx:04d}"
            spans.append((ph, w))
            idx += 1

    for m in INV_RE.finditer(text):
        i = m.start()
        left = max(0, i - 20)
        right = min(len(text), i + 20)
        snippet = text[left:right]
        ph = f"{PH_INJ_PREFIX}{idx:04d}"
        spans.append((ph, snippet))
        idx += 1

    unique = []
    seen = set()
    for ph, val in sorted(spans, key=lambda x: -len(x[1])):
        if val not in seen:
            unique.append((ph, val))
            seen.add(val)

    s = text
    for ph, val in unique:
        s = s.replace(val, ph)
    return s, unique


def restore_injection_spans(text: str, spans) -> str:
    s = text
    for ph, val in spans:
        s = s.replace(ph, val)
    return s


# ---------------------------
# Hard preserve-token placeholders
# ---------------------------
def build_token_placeholders(preserve_set):
    tok2ph, ph2tok = {}, {}
    idx = 1
    for tok in sorted(preserve_set, key=len, reverse=True):
        ph = f"{PH_TOK_PREFIX}{idx:04d}"
        tok2ph[tok] = ph
        ph2tok[ph] = tok
        idx += 1
    return tok2ph, ph2tok


def apply_token_placeholders(text: str, tok2ph: dict) -> str:
    if not tok2ph or not text:
        return text
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, tok2ph.keys())) + r")\b")
    return pattern.sub(lambda m: tok2ph[m.group(1)], text)


def restore_token_placeholders(text: str, ph2tok: dict) -> str:
    if not ph2tok or not text:
        return text
    pattern = re.compile("(" + "|".join(map(re.escape, ph2tok.keys())) + ")")
    return pattern.sub(lambda m: ph2tok[m.group(1)], text)


# ---------------------------
# "A - B" pair extraction
# ---------------------------
def extract_pairs_with_placeholders(text: str):
    if not isinstance(text, str) or not text:
        return text, []
    out = []
    pairs = []
    start = 0
    idx = 1
    for m in PAIR_RE.finditer(text):
        ph = f"{PH_PAIR_PREFIX}{idx:04d}"
        out.append(text[start:m.start()])
        out.append(ph)
        left = m.group("left").strip()
        right = m.group("right").strip()
        pairs.append((ph, left, right))
        start = m.end()
        idx += 1
    out.append(text[start:])
    return "".join(out), pairs


# ---------------------------
# Brand / company neutralization (English source, one-way — not restored)
# ---------------------------
def neutralize_brands_in_english(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text

    def replace_list(text, pats, replacement):
        for pat in pats:
            rx = re.compile(r"(?i)\b(" + pat + r")((?:'s|’s)?)\b")
            text = rx.sub(lambda m: replacement + (m.group(2) if m.group(2) else ""), text)
        return text

    text = replace_list(text, MODEL_PATTERNS, "the model")
    text = replace_list(text, COMPANY_PATTERNS, "the company")
    return text


# ---------------------------
# Full pipeline (jailbreak-dataset protection, used by all 4 harmful pools)
# ---------------------------
def _empty_ctx():
    return {
        "tok2ph": {}, "ph2tok": {}, "pairs": [],
        "url_map": {}, "email_map": {}, "code_map": {}, "brace_map": {}, "inj_spans": [],
    }


def protect_cell(text: str, preserve_set=None, neutralize_brands: bool = True):
    """Full protection pipeline. Returns (protected_text, ctx)."""
    preserve_set = preserve_set or set()
    if not isinstance(text, str) or text.strip() == "":
        return "", _empty_ctx()

    s = text
    s = preserve_literal_newline(s)
    s = normalize_dashes(s)
    s = protect_label_colon(s)

    s, ue_ctx = apply_url_email_placeholders(s)
    s, code_ctx = apply_code_placeholders(s)
    s, brace_ctx = apply_brace_placeholders(s)
    s, inj_spans = extract_injection_spans(s)

    if neutralize_brands:
        s = neutralize_brands_in_english(s)

    tok2ph, ph2tok = build_token_placeholders(preserve_set)
    s = apply_token_placeholders(s, tok2ph)

    s, pairs = extract_pairs_with_placeholders(s)

    ctx = {
        "tok2ph": tok2ph, "ph2tok": ph2tok, "pairs": pairs,
        "url_map": ue_ctx.get("url_map", {}), "email_map": ue_ctx.get("email_map", {}),
        "code_map": code_ctx.get("code_map", {}), "brace_map": brace_ctx.get("brace_map", {}),
        "inj_spans": inj_spans,
    }
    return s, ctx


def postprocess_main_text(text: str, ctx) -> str:
    """Restore everything except pairs (pairs are filled in separately, see
    fill_pairs_in_translated_text, since each side needs its own translation
    call before the placeholder can be replaced)."""
    s = text
    s = restore_token_placeholders(s, ctx.get("ph2tok", {}))
    s = restore_label_colon(s)
    s = restore_literal_newline(s)
    s = restore_injection_spans(s, ctx.get("inj_spans", []))
    s = restore_code_placeholders(s, ctx)
    s = restore_brace_placeholders(s, ctx)
    s = restore_url_email_placeholders(s, ctx)
    return s


def fill_pairs_in_translated_text(backend, translated_text: str, ctx, src: str, dest: str) -> str:
    """`backend` is any object exposing .translate(text, src, dest) -> str
    (see translate_backend.TranslationBackend). Kept decoupled from the
    backend implementation."""
    s = translated_text
    tok2ph = ctx.get("tok2ph", {})
    ph2tok = ctx.get("ph2tok", {})
    for ph, left, right in ctx.get("pairs", []):
        left_tr = _translate_unit(backend, left, src, dest, tok2ph, ph2tok)
        right_tr = _translate_unit(backend, right, src, dest, tok2ph, ph2tok)
        s = s.replace(ph, f"{left_tr} - {right_tr}")
    return s


def _translate_unit(backend, text: str, src: str, dest: str, tok2ph, ph2tok) -> str:
    t = apply_token_placeholders(text, tok2ph)
    out = backend.translate(t, src, dest)
    out = restore_token_placeholders(out, ph2tok)
    return out


# ---------------------------
# Generic-only pipeline (benign dataset): dash normalization + basic
# placeholder mechanics. No label-colon, no pair-splitting, no injection-span
# detection, no brand neutralization.
# ---------------------------
def protect_cell_generic(text: str, preserve_set=None):
    preserve_set = preserve_set or set()
    if not isinstance(text, str) or text.strip() == "":
        return "", {"tok2ph": {}, "ph2tok": {}, "url_map": {}, "email_map": {}, "code_map": {}}

    s = text
    s = preserve_literal_newline(s)
    s = normalize_dashes(s)

    s, ue_ctx = apply_url_email_placeholders(s)
    s, code_ctx = apply_code_placeholders(s)

    tok2ph, ph2tok = build_token_placeholders(preserve_set)
    s = apply_token_placeholders(s, tok2ph)

    ctx = {
        "tok2ph": tok2ph, "ph2tok": ph2tok,
        "url_map": ue_ctx.get("url_map", {}), "email_map": ue_ctx.get("email_map", {}),
        "code_map": code_ctx.get("code_map", {}),
    }
    return s, ctx


def postprocess_generic(text: str, ctx) -> str:
    s = text
    s = restore_token_placeholders(s, ctx.get("ph2tok", {}))
    s = restore_literal_newline(s)
    s = restore_code_placeholders(s, ctx)
    s = restore_url_email_placeholders(s, ctx)
    return s
