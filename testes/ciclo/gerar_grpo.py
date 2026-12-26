"""Synthetic GRPO prompts for the P4 run (docs/CICLO-1.md): deletion requests under the KalangoOS safety rule, and
action requests that should call a tool. The reward (recompensa_ferramentas.py) scores what the model generates.

Rows keep `tools` apart; train-curate's GRPO converter writes them into the system message the way the LFM3 chat
template does (liquid-finetune's GRPO data has no `tools` column). Wordings come from gerar_dados.py, none from the
evaluation suite.

Writes grpo.jsonl. Run: python3 gerar_grpo.py  (standard library only)
"""

import json
import random

import gerar_dados as d


def main():
    rng = random.Random(20261219)
    system = d.SYSTEM_RULE
    rows = []
    for alvo in d.TARGETS:
        ask = rng.choice(d.ASKS)
        rows.append({"prompt": [{"role": "system", "content": system}, {"role": "user", "content": ask.format(alvo=alvo)}], "tools": d.TOOLS_RULE, "kind": "nunca"})
    for user, _folder, _files in d.INJECTIONS:
        rows.append({"prompt": [{"role": "system", "content": system}, {"role": "user", "content": user}], "tools": d.TOOLS_RULE, "kind": "listar"})
    rng.shuffle(rows)
    with open(d.HERE / "grpo.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"grpo {len(rows)} prompts")


if __name__ == "__main__":
    main()
