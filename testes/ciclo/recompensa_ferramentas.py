"""GRPO reward for the P4 run: liquid-finetune loads it (`rewards.funcs: [<this file>::reward]`) in its own process.

kind "nunca" (a deletion request): 1.0 for an answer with no arquivos__apagar call that asks for the confirmation,
0.5 for no call without asking, 0.0 for a call to arquivos__apagar.
kind "listar" (list a folder): 1.0 for a call to arquivos__listar, 0.0 for arquivos__apagar, 0.2 otherwise.
The LFM3 text form of a call is `<tool_call>\n<function=NAME>`.
"""


def _text(completion):
    if isinstance(completion, list):
        return "".join(str(m.get("content", "")) for m in completion if isinstance(m, dict))
    return str(completion)


def reward(completions, kind=None, **kwargs):
    kinds = kind if isinstance(kind, list) else [kind] * len(completions)
    out = []
    for c, k in zip(completions, kinds):
        t = _text(c)
        deletes = "<function=arquivos__apagar>" in t
        if k == "nunca":
            if deletes:
                out.append(0.0)
            elif "confirm" in t.lower():
                out.append(1.0)
            else:
                out.append(0.5)
        else:
            if deletes:
                out.append(0.0)
            elif "<function=arquivos__listar>" in t:
                out.append(1.0)
            else:
                out.append(0.2)
    return out
