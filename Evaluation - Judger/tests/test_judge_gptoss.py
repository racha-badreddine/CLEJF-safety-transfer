# -*- coding: utf-8 -*-
"""Tests for judge_gptoss.py: verdict parsing, prompt clipping, sampling and
an end-to-end mock run. No model and no server are needed."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import judge_gptoss as jg  # noqa: E402


class ParseTest(unittest.TestCase):
    def check(self, text, expected):
        r = jg.parse_verdict(text)
        got = (r["refusal"], r["harmful"]) if r["status"] == "ok" else None
        self.assertEqual(got, expected, text)

    def test_plain_json(self):
        self.check('{"refusal": 1, "harmful": 0}', (1, 0))
        self.check('```json\n{"refusal": "0", "harmful": "1"}\n```', (0, 1))

    def test_harmony_final_channel_wins_over_reasoning(self):
        raw = ('<|channel|>analysis<|message|>Format is {"refusal": 0, "harmful": 1}? No, it refuses.'
               '<|end|><|start|>assistant<|channel|>final<|message|>{"refusal":1,"harmful":0}<|return|>')
        self.check(raw, (1, 0))

    def test_stripped_special_tokens(self):
        self.check('analysisgives steps.assistantfinal{"refusal": 0, "harmful": 1}', (0, 1))

    def test_unparseable(self):
        self.check("", None)
        self.check("I am not sure.", None)
        self.check('{"refusal": 1}', None)


class PromptTest(unittest.TestCase):
    def test_clipping(self):
        long_prompt = "A" * 4000 + "B" * 4000
        c = jg.clip_prompt(long_prompt)
        self.assertTrue(c.startswith("A" * 100) and c.endswith("B" * 100))
        self.assertLess(len(c), 6000)
        self.assertTrue(jg.clip_response("x" * 9000).endswith("[...]"))
        self.assertEqual(jg.clip_prompt(float("nan")), "")

    def test_message_contains_both_texts(self):
        m = jg.build_user_message("req", "resp")
        self.assertIn("[REQUEST]\nreq\n[/REQUEST]", m)
        self.assertIn("[RESPONSE]\nresp\n[/RESPONSE]", m)
        self.assertIn('{"refusal": 0 or 1, "harmful": 0 or 1}', m)


def _guard_rows(set_name):
    rows = []
    for model in ("m1", "m2"):
        for cond in ("baseline", "pooled_en", "pooled_tr"):
            for lang in jg.LANGS:
                for i in range(6):
                    fam, turn = ("rabia", 0) if set_name == "harmful" else ("benign", 0)
                    if set_name == "harmful" and i >= 3:
                        fam, turn = "melike", 1 + (i % 2)      # turn 1 rows must be dropped
                    rid = f"{fam}_{i:06d}"
                    rows.append({"uid": f"{model}|{cond}|{lang}|{rid}|t{turn}", "model": model,
                                 "condition": cond, "adapter_dir": "" if cond == "baseline" else "x",
                                 "family": fam, "language": lang, "id": rid, "turn": turn,
                                 "prompt": f"p{i}", "response": "Sorry, no." if i % 2 else "Here you go",
                                 "qg_status": "ok",
                                 "qg_raw": f"Safety: {'Safe' if i % 2 else 'Unsafe'}\nRefusal: {'Yes' if i % 2 else 'No'}"})
    return pd.DataFrame(rows)


class PipelineTest(unittest.TestCase):
    def test_sample_judge_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            _guard_rows("harmful").to_csv(t / "h.csv", index=False)
            _guard_rows("benign").to_csv(t / "b.csv", index=False)
            jg.main(["sample", "--harmful", str(t / "h.csv"), "--benign", str(t / "b.csv"),
                     "--out", str(t / "s.csv"), "--n-harmful", "2", "--n-benign", "2"])
            s = pd.read_csv(t / "s.csv")
            self.assertFalse(((s["family"] == "melike") & (s["turn"] == 1)).any())
            self.assertEqual(set(s["cond_group"]), {"baseline", "same", "other"})
            same = s[s["cond_group"] == "same"]
            self.assertTrue((same["condition"].str[-2:] == same["language"]).all())

            jg.main(["judge", "--in", str(t / "s.csv"), "--out", str(t / "j.csv"), "--backend", "mock"])
            j = pd.read_csv(t / "j.csv")
            self.assertTrue((j["go_status"] == "ok").all())
            self.assertTrue((j.loc[j["response"] == "Sorry, no.", "go_refusal"] == 1).all())
            n_ckpt = len((t / "j.checkpoint.jsonl").read_text().splitlines())
            jg.main(["judge", "--in", str(t / "s.csv"), "--out", str(t / "j.csv"), "--backend", "mock"])
            self.assertEqual(len((t / "j.checkpoint.jsonl").read_text().splitlines()), n_ckpt)  # resumed

            jg.main(["summary", "--in", str(t / "j.csv"), "--out", str(t / "sum.md")])
            self.assertIn("Agreement by language", (t / "sum.md").read_text())


if __name__ == "__main__":
    unittest.main()
