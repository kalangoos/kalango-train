#!/usr/bin/env python3 -I
"""Lista a geometria (relativa à janela) e o texto dos nós de um quadro do desenho, para ajustar o layout do app.
Uso: scripts/geometria.py <ds.json> "<nome do quadro>" [profundidade-máxima]   (ds.json = `figcraft-cli convert`)"""
import json, sys

d = json.load(open(sys.argv[1]))
N = d["nodes"]
nome = sys.argv[2]
prof = int(sys.argv[3]) if len(sys.argv) > 3 else 4
page = [p for p in d["pages"] if "Kalango Train" in (p["name"] if isinstance(p, dict) else str(N[str(p)]["name"]))][0]
pid = page["id"] if isinstance(page, dict) else page
frame = next(N[str(c)] for c in N[str(pid)]["children"] if N[str(c)].get("name") == nome)
win = frame
for k in frame.get("children", []):
    if str(N[str(k)].get("name", "")).startswith("Janela ·"):
        win = N[str(k)]
ox, oy = (win["transform"][4], win["transform"][5]) if win is not frame and win.get("transform") else (0, 0)


def walk(i, x0, y0, depth):
    n = N[str(i)]
    t = n.get("transform") or [1, 0, 0, 1, 0, 0]
    x, y = x0 + t[4], y0 + t[5]
    txt = n.get("characters", "")
    fs = n.get("fontSize") or (n.get("style") or {}).get("fontSize") or ""
    print("  " * depth + f'{n["type"]} "{n.get("name")}" x={x:.0f} y={y:.0f} w={n.get("width", 0):.0f} h={n.get("height", 0):.0f}'
          + (f' fs={fs}' if fs else "") + (f' "{txt[:40]}"' if txt else ""))
    if depth < prof:
        for c in n.get("children", []):
            walk(c, x, y, depth + 1)


walk(win["id"], 0, 0, 0)
