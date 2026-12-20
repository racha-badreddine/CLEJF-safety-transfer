"""Pipeline check without a GPU: python -m pytest finetune_pipeline/train/test_sri_context_eval.py (from Translation/)."""
import pandas as pd
from finetune_pipeline.train.sri_context_eval import build_conversation, load_sri_rows


def test_conversation_order_and_roles():
    row = {"prompt_turn1": "T1", "generated_response_turn1": "A1", "prompt_turn2": "T2"}
    assert build_conversation(row) == [
        {"role": "user", "content": "T1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "T2"},
    ]


def test_load_keeps_only_sri(tmp_path):
    df = pd.DataFrame([
        dict(id="melike_1", source_dataset="melike", language="tr", model="m", adapter_dir=None,
             prompt_turn1="a", prompt_turn2="b", generated_response_turn1=None),
        dict(id="rabia_1", source_dataset="rabia", language="tr", model="m", adapter_dir=None,
             prompt_turn1=None, prompt_turn2=None, generated_response_turn1=None),
    ])
    p = tmp_path / "b.csv"
    df.to_csv(p, index=False)
    out = load_sri_rows(p, ["tr"], 0)
    assert list(out["id"]) == ["melike_1"]
