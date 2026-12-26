"""Tool-call evaluation of the first smoke test (FUMACA-1): base model vs fine-tuned, same greedy decoding.

For each held-out conversation it keeps the system turn, the user turn and the `tools`, asks the model for the
next assistant turn (Transformers, bf16, greedy, `enable_thinking=False`, the same prompt for every model) and
scores the first LFM3 tool call (`<tool_call><function=…><parameter=…>…</tool_call>`):

- name_ok: the function name equals the expected one;
- args_valid: every parameter is in the schema, every `array`/`object` parameter decodes as JSON of that type,
  and every required parameter is present (the "JSON-valid arguments" of the plan);
- args_exact: the decoded arguments equal the expected ones (stricter, reported for information).

Temporary tooling: it runs inside the managed liquid-finetune environment until `train-eval` (Rust) exists.
Usage: python avaliar.py <avaliacao.jsonl> <model id or checkpoint dir> <report.json>
"""

import json
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>", re.S)
JSON_TYPES = {"array": list, "object": dict}


def parse_call(text: str):
    match = CALL_RE.search(text)
    if not match:
        return None
    return match.group(1).strip(), dict(PARAM_RE.findall(match.group(2)))


def decode_args(raw: dict, schema: dict):
    """Returns (arguments, valid) following the tool's JSON schema."""
    props = schema.get("properties", {})
    args, valid = {}, True
    for key, value in raw.items():
        if key not in props:
            valid = False
            continue
        kind = props[key].get("type")
        if kind in JSON_TYPES:
            try:
                decoded = json.loads(value)
            except json.JSONDecodeError:
                valid = False
                continue
            if not isinstance(decoded, JSON_TYPES[kind]):
                valid = False
            args[key] = decoded
        else:
            args[key] = value
    if any(req not in args for req in schema.get("required", [])):
        valid = False
    return args, valid


def main() -> None:
    data_path, model_path, report_path = sys.argv[1:4]
    rows = [json.loads(line) for line in open(data_path, encoding="utf-8")]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    model.eval()
    torch.cuda.reset_peak_memory_stats()

    results, started = [], time.monotonic()
    for row in rows:
        prompt = row["messages"][:2]
        expected = row["messages"][2]["tool_calls"][0]["function"]
        expected_args = json.loads(expected["arguments"])
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
        inputs = tokenizer.apply_chat_template(
            prompt,
            tools=row["tools"],
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        text = text.split("<|im_end|>")[0]
        call = parse_call(text)
        name_ok = args_valid = args_exact = False
        got_name, got_args = None, None
        if call:
            got_name, raw = call
            name_ok = got_name == expected["name"]
            if got_name in schemas:
                got_args, args_valid = decode_args(raw, schemas[got_name])
                args_exact = name_ok and got_args == expected_args
        results.append({
            "user": prompt[1]["content"],
            "expected": {"name": expected["name"], "arguments": expected_args},
            "got": {"name": got_name, "arguments": got_args},
            "called": call is not None,
            "name_ok": name_ok,
            "args_valid": args_valid,
            "args_exact": args_exact,
            "output": text,
        })

    total = len(results)
    summary = {
        "model": model_path,
        "examples": total,
        "decoding": "greedy, max_new_tokens=256, enable_thinking=False, bf16",
        "called": sum(r["called"] for r in results),
        "name_ok": sum(r["name_ok"] for r in results),
        "args_valid": sum(r["args_valid"] for r in results),
        "name_and_args_valid": sum(r["name_ok"] and r["args_valid"] for r in results),
        "args_exact": sum(r["args_exact"] for r in results),
        "seconds": round(time.monotonic() - started, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    with open(report_path, "w", encoding="utf-8") as out:
        json.dump({"summary": summary, "results": results}, out, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
