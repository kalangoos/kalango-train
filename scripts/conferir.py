#!/usr/bin/env python3 -I
"""Captura cada tela contra os dados inventados e compara com o ouro (testes/design-figcraft-0.20), imprimindo diferença média e
% de pixels diferentes, no limite estrito e com a regra de menos de 1 px (docs/TELAS-STATUS.md §5). Uso: scripts/conferir.py [filtro] --display :N --saida pasta  (sai 1 se algo passar do limite)
Um arquivo da pasta de saída só é trocado quando o novo deu certo: uma captura que falha deixa a anterior como estava.
As telas ficam em TELAS: (nome do ouro sem forma/tema, cenário, página[, passos na janela aberta[, ambiente da cena]])."""
import argparse, json, os, subprocess, sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.join(AQUI, "..")
ALVO = os.environ.get("CARGO_TARGET_DIR", os.path.expanduser("~/.cache/kalango-targets/kalango-train")) + "/debug"
APP = os.path.join(ALVO, "kalango-train-app")
ID1 = "5a0000010000000000000000000000b1"
ID20 = "5a0000140000000000000000000000b1"
# (ouro-base, cenario, pagina)
# Regiões do ouro sem dado no armazém (x, y, largura, altura em px do ouro): ficam fora da comparação.
# Cada uma está explicada em docs/TELAS-STATUS.md (§6).
MASCARAS = json.load(open(os.path.join(AQUI, "mascaras.json")))
FORMAS = [("largo", "largo"), ("estreito", "estreito-480")]
TEMAS = [("escuro", ""), ("claro", "-claro")]


def comparar(png, ouro, mapa, mascaras, **ambiente):
    """O resultado de `--comparar`; o mapa novo só toma o lugar do anterior quando a comparação deu certo."""
    parcial = os.path.join(os.path.dirname(mapa), f".parcial-{os.getpid()}-{os.path.basename(mapa)}")
    try:
        r = subprocess.run([APP, "--comparar", png, ouro, parcial, *mascaras], capture_output=True, text=True, env=dict(os.environ, **ambiente))
        d = json.loads(r.stdout)
        if os.path.exists(parcial):
            os.replace(parcial, mapa)
        return d
    finally:
        if os.path.exists(parcial):
            os.remove(parcial)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("filtro", nargs="?", default="", help="só as telas com este texto no nome")
    p.add_argument("--display", required=True, help="o X virtual da captura, ex.: :151")
    p.add_argument("--saida", required=True, help="a pasta das capturas e dos mapas")
    p.add_argument("--telas", default=os.path.join(AQUI, "telas.json"), help="a lista das telas (scripts/telas-ciclo.json: o ciclo)")
    a = p.parse_args()
    flt, display, saida = a.filtro, a.display, a.saida
    telas = json.load(open(a.telas))
    os.makedirs(saida, exist_ok=True)
    ruim = total = estrito = regra = 0
    for base, cenario, pagina, *passos in telas:
        pagina = pagina.replace("$ID1", ID1).replace("$ID20", ID20)
        for forma, f_ouro in FORMAS:
            for tema, t_ouro in TEMAS:
                # o ouro se chama <base>-<forma>[-claro], ex.: rastros-largo-claro, rastros-estreito-480-claro
                nome = f"{base}-{f_ouro}{t_ouro}"
                if flt not in nome:
                    continue
                ouro = os.path.join(RAIZ, "testes", "design-figcraft-0.20", nome + ".png")
                if not os.path.exists(ouro):
                    continue
                png = os.path.join(saida, nome + ".png")
                # um quarto campo opcional: os passos que uma pessoa faria na janela aberta (capturar.py --passos)
                guia = ["--passos", passos[0]] if passos and passos[0] else []
                # e um quinto: as variáveis de ambiente da cena
                cap = subprocess.run([sys.executable, "-I", os.path.join(AQUI, "capturar.py"), cenario, pagina, forma, tema, png,
                                      "--display", display, "--geometria", png[:-4] + ".json", *guia], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                     env=dict(os.environ, **(passos[1] if len(passos) > 1 else {})))
                # rc 0 só quando a captura nova tomou o lugar da anterior: a de outra rodada nunca é comparada
                if cap.returncode != 0:
                    # uma captura que caiu reprova só a sua tela; as outras continuam
                    ruim += 1
                    total += 1
                    print(f"FALHA {nome:46} a captura falhou ({cap.returncode}): {cap.stderr.strip().splitlines()[-1:] }", flush=True)
                    continue
                masc = [",".join(map(str, m)) for m in MASCARAS.get(nome, [])]
                d = comparar(png, ouro, os.path.join(saida, nome + "-mapa.png"), masc)
                r4 = comparar(png, ouro, os.path.join(saida, nome + "-mapa4.png"), masc, KALANGO_TRAIN_RAIO="4")
                # "ok": passa no limite estrito; "ok<1px": só passa com a regra de menos de 1 px (pixel.rs, sub_pixel_rule)
                ok = "ok   " if d["ok"] else "ok<1p" if d["rule_ok"] else "FALHA"
                total += 1
                estrito += d["ok"]
                regra += d["rule_ok"]
                ruim += 0 if d["rule_ok"] else 1
                print(f'{ok} {nome:46} media {d["mean"]*100:5.2f}%  diferentes {d["different"]*100:5.2f}%  pior bloco {d["worst_block"]*100:5.1f}% em {d["worst_at"]}  | raio 4: {r4["different"]*100:5.2f}%'
                      + f'  | regra: {d["rule_different"]*100:5.2f}% pior {d["rule_worst_block"]*100:5.1f}% em {d["rule_worst_at"]}, {len(d["rule_accepted"])} blocos aceitos'
                      + (f'  | letras de outra cor em {d["letters"][:4]}' if d["letters"] else "")
                      + (f' tamanho {d["size_mismatch"]}' if d["size_mismatch"] else ""), flush=True)
    print(f"passam: {estrito} de {total} no limite estrito; {regra} de {total} com a regra de menos de 1 px")
    sys.exit(1 if ruim else 0)


main()
