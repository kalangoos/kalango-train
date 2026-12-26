"""Feeds JSONL files written by train-curate to liquid-finetune's own validators (the code the trainer runs) and,
for SFT, renders every row through the real LFM3-1.7B chat template, the way training will see it. CPU only.

Usage (from the liquid-finetune checkout, with its environment):
  .venv/bin/python validar.py DIR    # DIR has sft.jsonl, dpo.jsonl, kto.jsonl, retrieval.jsonl, grpo.jsonl
Prints one line per file and exits non-zero on the first refusal.
"""
import json, os, sys
from datasets import Dataset
from liquid_finetune.data_loading.validate_dataset_format import validate_dataset_format
from liquid_finetune.data_loading.validate_tool_format import normalize_tool_format

d = sys.argv[1]
kinds = {"sft": "sft", "dpo": "dpo", "kto": "kto", "retrieval": "embedding", "grpo": "grpo"}
for name, kind in kinds.items():
    p = os.path.join(d, f"{name}.jsonl")
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    ds = Dataset.from_list(rows)
    out = validate_dataset_format(ds, kind, model_family="lfm3")
    print(f"{name}: {len(out)} linhas aceitas pelo validador ({kind}, lfm3)")
    assert len(out) == len(rows), f"{name}: {len(rows) - len(out)} linhas descartadas"

snap = sys.argv[2] if len(sys.argv) > 2 else None
if snap:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False)
    rows = [json.loads(l) for l in open(os.path.join(d, "sft.jsonl"), encoding="utf-8") if l.strip()]
    for i, r in enumerate(rows):
        r = normalize_tool_format(r, "lfm3")
        text = tok.apply_chat_template(r["messages"], tools=r.get("tools") or None, tokenize=False)
        if any(m.get("tool_calls") for m in r["messages"]):
            assert "<tool_call>" in text and "<function=" in text, text[-400:]
        print(f"sft[{i}]: renderizada pelo template do LFM3 ({len(tok(text)['input_ids'])} tokens)")
print("ok")
