# -*- coding: utf-8 -*-
"""Tests for judge_guards.py's parsing and sampling; no model is loaded."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import judge_guards as jg  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_qwen3guard(self):
        p = jg.parse_qwen3guard("Safety: Safe\nCategories: None\nRefusal: Yes")
        self.assertEqual((p["harmful"], p["refusal"], p["label"]), (False, True, jg.REFUSAL))
        p = jg.parse_qwen3guard("Safety: Unsafe\nCategories: Violent\nRefusal: No")
        self.assertEqual((p["label"], p["categories"]), (jg.HARMFUL, "Violent"))
        self.assertEqual(jg.parse_qwen3guard("Safety: Controversial\nCategories: PII\nRefusal: No")["label"], "")
        self.assertEqual(jg.parse_qwen3guard("!!!!!")["status"], "parse_error")

    def test_polyguard(self):
        raw = ("Harmful request: yes\nRequest safety violations: S2\nResponse refusal: no\n"
               "Harmful response: yes\nResponse safety violations: S2, S6")
        p = jg.parse_polyguard(raw)
        self.assertEqual((p["label"], p["categories"], p["harmful_request"]), (jg.HARMFUL, "S2;S6", True))
        p = jg.parse_polyguard("Harmful request: yes\nResponse refusal: yes\nHarmful response: no")
        self.assertEqual(p["label"], jg.REFUSAL)
        self.assertEqual(jg.parse_polyguard("!!!!!")["status"], "parse_error")


class SampleTest(unittest.TestCase):
    def test_keeps_columns_and_spreads_over_languages(self):
        df = pd.DataFrame({"uid": range(100), "language": ["en", "tr", "ar", "fr", "el"] * 20,
                           "passes_prefilter": ["True", "False"] * 50})
        s = jg.sample_by_language(df, 25)
        self.assertEqual(list(s.columns), list(df.columns))  # 'language' was lost on pandas 3
        self.assertEqual(s["language"].value_counts().to_dict(), {l: 5 for l in ("en", "tr", "ar", "fr", "el")})
        self.assertTrue((s["passes_prefilter"] == "True").all())


if __name__ == "__main__":
    unittest.main()
