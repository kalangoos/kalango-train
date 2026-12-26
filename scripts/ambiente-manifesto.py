#!/usr/bin/env python3
"""Escreve crates/train-setup/src/manifesto.json: o que o instalador do ambiente de treino baixa, com SHA-256.

  python3 -I scripts/ambiente-manifesto.py [<liquid-finetune>] [<cache do Hugging Face>]

Não usa a rede. As rodas saem do uv.lock do liquid-finetune no commit fixado: de cada pacote do ambiente que já
treinou aqui, a roda da mesma versão e do mesmo tipo que está instalada. Os pesos e o resto do modelo saem do cache
local, na revisão que está nele.
"""

import base64
import email
import hashlib
import json
import pathlib
import sys
import tomllib

HERE = pathlib.Path(__file__).resolve().parent.parent
HOME = pathlib.Path.home()
TOOL = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HOME / ".cache/kalango-train/liquid-finetune"
HUB = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HOME / ".cache/huggingface/hub"
MODEL = "LiquidAI/LFM3-1.7B"

# python-build-standalone, com o SHA-256 que o uv 0.10.10 traz na lista dele; o tamanho não está nessa lista
PYTHON = {
    "version": "3.12.13",
    "file": "cpython-3.12.13-20260310-x86_64.tar.gz",
    "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20260310/"
    "cpython-3.12.13%2B20260310-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
    "sha256": "7e08911171bd1ea2af43ae9d54917d9b2179d2cba4057057e0fd3c8ac1469368",
    "license": "PSF-2.0",
    # ao trocar de versão, volta a False até alguém conferir: uma versão de publicação não instala sem isso
    "confirmed": True,
    "confirmation": "2026-12-19: igual ao SHA256SUMS da publicação 20260310 de astral-sh/python-build-standalone",
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tags(url):
    """The tags in a wheel's name: `x-1.0-py2.py3-none-any.whl` has two."""
    py, abi, plat = url.split("/")[-1].removesuffix(".whl").split("-")[-3:]
    return {(p, a, q) for p in py.split(".") for a in abi.split(".") for q in plat.split(".")}


def license_of(meta):
    said = meta.get("License-Expression") or meta.get("License") or ""
    said = said.strip().splitlines()[0].strip() if said.strip() else ""
    if not said or len(said) > 80:
        kinds = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
        said = "; ".join(kinds) or said[:80]
    return said


def wheels():
    lock = tomllib.loads((TOOL / "uv.lock").read_text())
    known = {(p["name"], p["version"]): p for p in lock["package"]}
    found = []
    site = next((TOOL / ".venv/lib").glob("python3*/site-packages"))
    for info in sorted(site.glob("*.dist-info")):
        meta = email.message_from_string((info / "METADATA").read_text(errors="replace"))
        name = meta["Name"].lower().replace("_", "-").replace(".", "-")
        if name == "liquid-finetune":
            continue
        package = known[name, meta["Version"]]
        assert package["source"] == {"registry": "https://pypi.org/simple"}, name
        installed = {tuple(t.split("-")) for t in email.message_from_string((info / "WHEEL").read_text()).get_all("Tag")}
        fits = [w for w in package["wheels"] if tags(w["url"]) & installed]
        if not fits:
            # some say `linux_x86_64` inside and `manylinux…_x86_64` in the name
            fits = [w for w in package["wheels"] if any((p, a) in {i[:2] for i in installed} and "manylinux" in q and q.endswith("x86_64") for p, a, q in tags(w["url"]))]
        assert len(fits) == 1, (name, [w["url"] for w in fits], installed)
        files = [l.rsplit(",", 2) for l in (info / "RECORD").read_text().splitlines()]
        found.append({
            "name": name,
            "version": meta["Version"],
            "url": fits[0]["url"],
            "size": fits[0]["size"],
            "sha256": fits[0]["hash"].removeprefix("sha256:"),
            "installed": sum(int(size) for _, _, size in files if size),
            "license": license_of(meta),
            # o Python executa esses arquivos ao iniciar: só entram os que já estão no ambiente que treinou aqui
            "pth": [f for f, _, _ in files if f.endswith(".pth") and "/" not in f],
        })
    return found


def model():
    repo = HUB / ("models--" + MODEL.replace("/", "--"))
    revision = (repo / "refs/main").read_text().strip()
    files = []
    for f in sorted((repo / "snapshots" / revision).rglob("*")):
        # figures and scores of the model's page are not needed to train
        rel = f.relative_to(repo / "snapshots" / revision)
        if f.is_file() and rel.parts[0] != "assets" and not rel.parts[0].startswith("."):
            files.append({"path": str(rel), "size": f.stat().st_size, "sha256": sha256(f)})
    return {"id": MODEL, "revision": revision, "license": "LFM Open License v1.0", "files": files}



def licenses():
    """Os textos de licença que vêm dentro de cada roda, conferidos com a lista da própria roda, e o do modelo. Nada é
    escrito aqui: o que não traz texto fica de fora."""
    texts, of = [], {}
    def add(name, title, raw):
        text = raw.decode("utf-8", "replace").replace("\r\n", "\n")
        if text not in texts:
            texts.append(text)
        of.setdefault(name, []).append([title, texts.index(text)])
    site = next((TOOL / ".venv/lib").glob("python3*/site-packages"))
    for info in sorted(site.glob("*.dist-info")):
        name = email.message_from_string((info / "METADATA").read_text(errors="replace"))["Name"].lower().replace("_", "-").replace(".", "-")
        for line in sorted((info / "RECORD").read_text().splitlines()):
            path, hash_, _ = line.rsplit(",", 2)
            file = pathlib.PurePosixPath(path)
            if name == "liquid-finetune" or file.parts[0] != info.name or not file.name.lower().startswith(("license", "licence", "copying", "notice", "eula")):
                continue
            raw = (site / path).read_bytes()
            got = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            assert hash_ == "sha256=" + got, path
            add(name, str(file.relative_to(info.name)), raw)
    repo = HUB / ("models--" + MODEL.replace("/", "--"))
    add(MODEL, "LICENSE", (repo / "snapshots" / (repo / "refs/main").read_text().strip() / "LICENSE").read_bytes())
    return {"texts": texts, "of": of}


out = HERE / "crates/train-setup/src/manifesto.json"
whole = {"python": PYTHON, "wheels": wheels(), "models": [model()]}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(whole, indent=1, ensure_ascii=False) + "\n")
texts = licenses()
out.with_name("licencas.json").write_text(json.dumps(texts, indent=0, ensure_ascii=False) + "\n")
w = whole["wheels"]
print("sem texto de licença:", [x["name"] for x in w if x["name"] not in texts["of"]])
print(len(w), "rodas,", sum(x["size"] for x in w), "bytes a baixar,", sum(x["installed"] for x in w), "instalados")
print(sum(f["size"] for f in whole["models"][0]["files"]), "bytes de modelo")
print("sem licença declarada:", [x["name"] for x in w if not x["license"]])
