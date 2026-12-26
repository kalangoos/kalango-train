#!/usr/bin/env python3 -I
"""Exporta os ouros (goldens) das telas do Kalango Train do KalangoOS-DesignSystem.figcraft (página "38 · Kalango Train").

Só lê o arquivo de design (nunca o edita). `figcraft-cli convert` gera o JSON; `figcraft-cli export --node` o PNG 1x da
JANELA de cada quadro largo (1640x930, sem papel de parede, barra superior nem dock) ou do quadro inteiro do estreito
(480x860). Escreve testes/design/<variante>.png e o manifesto testes/design/manifesto.json com o SHA-256 da origem.

Uso: scripts/exportar-ouros.py <arquivo.figcraft> <filtro-de-nome> [<json-ja-convertido>]
"""
import hashlib, json, os, re, subprocess, sys, tempfile, unicodedata

src, flt = sys.argv[1], sys.argv[2]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "testes", "design")
os.makedirs(out, exist_ok=True)


def slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.replace("Train", "").replace("(480 px)", "480")
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


if len(sys.argv) > 3:
    js = sys.argv[3]
else:
    js = os.path.join(tempfile.mkdtemp(prefix="train-ouros-"), "ds.json")
    subprocess.run(["figcraft-cli", "convert", src, js], check=True)
d = json.load(open(js))
N = d["nodes"]
page = [p for p in d["pages"] if "Kalango Train" in (p["name"] if isinstance(p, dict) else str(N[str(p)]["name"]))]
page_id = page[0]["id"] if isinstance(page[0], dict) else page[0]
sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
mp = os.path.join(out, "manifesto.json")
manifest = json.load(open(mp)) if os.path.exists(mp) else {"variants": {}}
manifest.update(figcraft_sha256=sha, scale=1)
for c in N[str(page_id)]["children"]:
    f = N[str(c)]
    nm = f.get("name", "")
    if f.get("type") != "frame" or not nm.startswith("Train ·") or flt not in nm:
        continue
    node = f
    for k in f.get("children", []):
        if str(N[str(k)].get("name", "")).startswith("Janela ·"):
            node = N[str(k)]
    key = slug(nm)
    png = os.path.join(out, key + ".png")
    subprocess.run(["figcraft-cli", "export", src, "--node", str(node["id"]), "-o", png, "--scale", "1"], check=True)
    manifest["variants"][key] = {"frame": nm, "frame_id": f["id"], "node_id": node["id"], "w": node["width"], "h": node["height"]}
    print(key, int(node["width"]), int(node["height"]))
manifest["variants"] = dict(sorted(manifest["variants"].items()))
json.dump(manifest, open(mp, "w"), ensure_ascii=False, indent=1)
