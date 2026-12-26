"""Sends held-out prompts to a running llama-server (OpenAI API, `--jinja`) and checks the answers are tool calls.

The request is the one kalango-agente makes (`tools` + `messages`, the server parses the LFM3 tool call into
`tool_calls`), with greedy decoding and `enable_thinking: false` as in avaliar.py. Standard library only.
Usage: python3 testar_llama_server.py <avaliacao.jsonl> <base url> <report.json> [indices, default 0,6,8]
"""

import json
import sys
import time
import urllib.request


def main() -> None:
    data_path, base_url, report_path = sys.argv[1:4]
    picks = [int(i) for i in (sys.argv[4] if len(sys.argv) > 4 else "0,6,8").split(",")]
    rows = [json.loads(line) for line in open(data_path, encoding="utf-8")]
    results = []
    for index in picks:
        row = rows[index]
        expected = row["messages"][2]["tool_calls"][0]["function"]
        body = {
            "messages": row["messages"][:2],
            "tools": row["tools"],
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=300) as response:
            reply = json.load(response)
        message = reply["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        name, args, args_json_ok = None, None, False
        if calls:
            name = calls[0]["function"]["name"]
            try:
                args = json.loads(calls[0]["function"]["arguments"])
                args_json_ok = isinstance(args, dict)
            except (TypeError, json.JSONDecodeError):
                args = calls[0]["function"]["arguments"]
        results.append({
            "index": index,
            "user": row["messages"][1]["content"],
            "expected": {"name": expected["name"], "arguments": json.loads(expected["arguments"])},
            "tool_calls": len(calls),
            "name": name,
            "name_ok": name == expected["name"],
            "arguments": args,
            "arguments_json_ok": args_json_ok,
            "content": message.get("content"),
            "finish_reason": reply["choices"][0].get("finish_reason"),
            "seconds": round(time.monotonic() - started, 2),
            "timings": reply.get("timings"),
        })
        print(json.dumps({k: results[-1][k] for k in ("index", "name", "name_ok", "arguments_json_ok", "arguments")},
                         ensure_ascii=False))
    with open(report_path, "w", encoding="utf-8") as out:
        json.dump(results, out, ensure_ascii=False, indent=2)
    ok = all(r["name_ok"] and r["arguments_json_ok"] for r in results)
    print("OK" if ok else "FALHOU")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
