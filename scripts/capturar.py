#!/usr/bin/env python3 -I
"""Captura a janela do Kalango Train contra dados 100 % inventados, em pastas temporárias (nunca o home real).

Uso: scripts/capturar.py <cenario> <pagina> <largo|estreito> <escuro|claro> <saida.png> --display :N
     [--espera ms] [--geometria arquivo] [--passos "passo;passo"]
A captura é escrita com um nome temporário e só toma o lugar de <saida.png> quando dá certo.
Cenários: dados (receptor ligado, amostra gravada e reenviada pelo socket), atrasada (dados com descartes da fila),
limpeza (dados e 37 candidatos ainda na limpeza de dados pessoais), sessoes (o exemplo da tela Sessões: 41c2, 3fa0,
2b7e e 19d4, com um item de 41c2 na divisão de treino), contaminacao (os cinco conjuntos do desenho, a avaliação
congelada pelo código de verdade e três itens do treino que a repetem), curadoria (dados e dois conjuntos inventados),
rastros, rastros-atrasada, rastros-carregando (os 1 284 rastros do desenho da lista; com descartes; com a lista
ainda carregando), carregando (a lista ainda sem a primeira página), parado (dados, receptor desligado),
vazio (pasta de dados nova: primeiro uso). Páginas: as de KALANGO_TRAIN_PAGINA (visao, rastros, rastro:<id>, ...).
O app desenha a si mesmo num PNG (WidgetPaintable) e fecha; X virtual (Xvfb) e render por software (cairo).
Tamanhos do ouro: largo 1640x930, estreito 480x860, com a borda de 1 px da janela e os cantos redondos (transparentes);
a janela pede o mesmo tamanho e a captura recorta a caixa da borda (sem o compositor o GTK põe 4 px de enchimento
dentro da borda, "solid-csd", que o estilo do app tira).
O app da captura é construído com os recursos de teste, que o binário de produção não tem: `test-geometry` (a
geometria viva que os --passos usam) e `test-person` (aprovar sem o diálogo da senha de login):
  cargo build -p train-cli && cargo build -p kalango-train-app --features test-geometry,test-person --bins --examples
"""
import argparse
import http.client, json, os, shutil, socket, subprocess, sys, tempfile, threading, time

AGORA = "1795790400"  # 2026-11-27 14:40:00 UTC

ALVO = os.environ.get("CARGO_TARGET_DIR", os.path.expanduser("~/.cache/kalango-targets/kalango-train")) + "/debug"
APP, CLI, AMOSTRA, CURADORIA = (os.path.join(ALVO, p) for p in ("kalango-train-app", "kalango-train", "examples/amostra", "examples/curadoria"))
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def assentado(antes, agora, nome):
    """O retângulo de `nome`, se o botão já está na tela e parado: igual em duas escritas seguidas da geometria viva.
    Um controle mapeado que o GTK ainda não posicionou aparece em (-7, -2): clicar ali era um clique no vazio."""
    r = agora.get(nome)
    return r if r and r == antes.get(nome) and r["x"] >= 0 and r["y"] >= 0 and r["w"] >= 4 and r["h"] >= 4 else None


def guiar(passos, geo_viva, display, parar, feito, falhas):
    """Cliques e digitação de verdade (xdotool) no X virtual; onde clicar vem da geometria viva do app.
    Passos: clicar:<nome ou classe[n]> · espera:<s> · tipo:<texto> · tecla:<tecla> · afastar (o ponteiro sai da janela) · deslocar:<dx>,<dy> (a janela fica a 5 px da borda)."""
    env = dict(os.environ, DISPLAY=display)

    def xdo(*a):
        subprocess.run(["xdotool", *a], env=env, check=False)

    def retangulo(nome):
        # `antes` e `agora` são duas escritas seguidas: o app troca o arquivo inteiro a cada 250 ms
        antes, agora, escrita = {}, {}, None
        fim = time.monotonic() + 30
        while time.monotonic() < fim and not parar.is_set():
            try:
                with open(geo_viva) as f:
                    esta = os.fstat(f.fileno()).st_mtime_ns
                    if esta != escrita:
                        antes, agora, escrita = agora, json.load(f), esta
                        r = assentado(antes, agora, nome)
                        if r:
                            return r
            except (OSError, ValueError):
                pass
            time.sleep(0.05)

    def janela():
        ids = subprocess.run(["xdotool", "search", "--onlyvisible", "--name", "Kalango Train"], capture_output=True, text=True, env=env).stdout.split()
        if not ids:
            return None
        g = subprocess.run(["xdotool", "getwindowgeometry", "--shell", ids[0]], capture_output=True, text=True, env=env).stdout
        d = dict(l.split("=") for l in g.split())
        return int(d["X"]), int(d["Y"])

    for passo in passos:
        if parar.is_set():
            return
        nome, _, arg = passo.partition(":")
        if nome == "espera":
            time.sleep(float(arg))
        elif nome == "tipo":
            xdo("type", "--delay", "30", arg)
        elif nome == "afastar":
            # o ponteiro fora da janela: nenhum controle fica realçado na captura
            # (logo depois do clique o GTK ainda o está tratando: tirar o ponteiro antes cancela o clique)
            time.sleep(0.5)
            xdo("mousemove", "1900", "1060")
        elif nome == "tecla":
            xdo("key", arg)
        elif nome == "clicar":
            r, o = retangulo(arg), janela()
            if r and o:
                xdo("mousemove", str(int(o[0] + 5 + r["x"] + r["w"] / 2)), str(int(o[1] + 5 + r["y"] + r["h"] / 2)))
                time.sleep(0.15)
                xdo("click", "1")
                print(f"clicou {arg} em {int(r['x'])},{int(r['y'])}", file=sys.stderr)
            elif not os.path.exists(geo_viva):
                falhas.append(arg)
                print(f"capturar: não achei {arg}: o app não escreveu a geometria viva (construído sem --features test-geometry?)", file=sys.stderr)
            else:
                falhas.append(arg)
                print(f"capturar: não achei {arg}", file=sys.stderr)
    # a captura espera por este arquivo, não por um tempo
    open(feito, "w").close()


def encher(db, tamanho):
    """O armazém inventado do tamanho do desenho (40 GB): um arquivo esparso, com o número de páginas do cabeçalho do
    SQLite acompanhando. O app mede o uso como sempre mede; nada é escrito nele à mão."""
    import sqlite3, struct
    c = sqlite3.connect(db)
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    pagina = c.execute("PRAGMA page_size").fetchone()[0]
    c.close()
    with open(db, "r+b") as f:
        f.truncate(tamanho)
        f.seek(24)
        mudanca = f.read(4)
        f.seek(28)
        f.write(struct.pack(">I", tamanho // pagina))
        # "version-valid-for" igual ao contador de mudanças: o SQLite confia no número de páginas
        f.seek(92)
        f.write(mudanca)


def argumentos():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("cenario")
    p.add_argument("pagina")
    p.add_argument("forma", choices=["largo", "estreito"])
    p.add_argument("tema", choices=["escuro", "claro"])
    p.add_argument("saida", help="o PNG da captura")
    # sem valor padrão: o DISPLAY do ambiente pode ser a tela da pessoa
    p.add_argument("--display", required=True, help="o X virtual da captura, ex.: :151")
    p.add_argument("--espera", type=int, default=2500, help="ms até a captura")
    p.add_argument("--geometria", help="onde gravar a geometria da tela")
    p.add_argument("--passos", default="", help="o que fazer na janela antes da captura, separado por ';'")
    return p.parse_args()


def main():
    a = argumentos()
    cenario, pagina, forma, tema, saida = a.cenario, a.pagina, a.forma, a.tema, os.path.abspath(a.saida)
    display, espera = a.display, str(a.espera)
    parcial = os.path.join(os.path.dirname(saida), f".parcial-{os.getpid()}-{os.path.basename(saida)}")
    base = tempfile.mkdtemp(prefix="kt", dir=os.environ.get("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid()))
    os.chmod(base, 0o700)
    # a pasta de dados no lugar de sempre dentro do HOME temporário: as Configurações mostram "~/.local/share/kalango-train"
    run, dados = os.path.join(base, "r"), os.path.join(base, ".local", "share", "kalango-train")
    os.makedirs(os.path.dirname(dados), mode=0o700)
    os.makedirs(os.path.join(run, "kalango"), mode=0o700)
    sock = os.path.join(run, "kalango", "traind.sock")
    # o HOME é temporário: sem isto o fontconfig não acharia a Inter do usuário e o texto sairia noutra fonte
    fontes = os.path.join(os.path.expanduser("~"), ".local", "share", "fonts")
    fc = os.path.join(base, "fonts.conf")
    open(fc, "w").write('<?xml version="1.0"?><fontconfig><include ignore_missing="yes">/etc/fonts/fonts.conf</include>'
                        f'<dir>{fontes}</dir><selectfont><rejectfont><glob>{fontes}/*/InterVariable*</glob><glob>{fontes}/*/inter/Inter-*.otf</glob>'
                        f'</rejectfont></selectfont><cachedir>{os.path.join(base, "fccache")}</cachedir></fontconfig>')
    # texto sem hinting (como o FigCraft desenha): larguras de letra sem arredondar ao pixel
    os.makedirs(os.path.join(base, ".config", "gtk-4.0"))
    open(os.path.join(base, ".config", "gtk-4.0", "settings.ini"), "w").write(
        "[Settings]\ngtk-xft-hinting=1\ngtk-xft-hintstyle=hintnone\ngtk-xft-antialias=1\ngtk-xft-rgba=none\ngtk-hint-font-metrics=0\n")
    env = dict(os.environ, FONTCONFIG_FILE=fc, XDG_RUNTIME_DIR=run, HOME=base, KALANGO_TRAIND_SOCKET=sock, KALANGO_TRAIN_BIN=CLI,
               DISPLAY=display, GDK_BACKEND="x11", GSK_RENDERER="cairo", GDK_SCALE="1", NO_AT_BRIDGE="1", GTK_A11Y="none",
               KALANGO_TRAIN_TAMANHO="1640x930" if forma == "largo" else "480x860", KALANGO_TRAIN_TEMA=tema,
               KALANGO_TRAIN_PAGINA=pagina, KALANGO_TRAIN_CAPTURA=parcial, KALANGO_TRAIN_CAPTURA_MS=espera,
               LANG="pt_BR.UTF-8", LANGUAGE="pt_BR",
               # o cofre inventado da captura (o app só o lê capturando): o desenho mostra o token do Hugging Face guardado
               KALANGO_TRAIN_COFRE="huggingface.token",
               # o relógio do desenho (sexta, 27/11/2026, 14:40 em UTC): "hoje 13:55" e as contas do dia saem iguais
               TZ="UTC", KALANGO_TRAIN_AGORA=AGORA)
    if a.geometria:
        env["KALANGO_TRAIN_GEOMETRIA"] = os.path.abspath(a.geometria)
    passos = a.passos.split(";") if a.passos else []
    parar, falhas = threading.Event(), []
    if passos:
        geo_viva = os.path.join(base, "viva.json")
        env["KALANGO_TRAIN_GEOMETRIA_VIVA"] = geo_viva
        feito = os.path.join(base, "passos-feitos")
        env["KALANGO_TRAIN_CAPTURA_APOS"] = feito
        # (daqui em diante é o limite, não a espera)
        env["KALANGO_TRAIN_CAPTURA_MS"] = str(int(60000 + 1000 * sum(float(p.partition(":")[2]) for p in passos if p.startswith("espera")) + 1200 * len(passos)))
        threading.Thread(target=guiar, args=(passos, geo_viva, display, parar, feito, falhas), daemon=True).start()
    daemon = None
    treinador = None
    amostra = os.path.join(base, "amostra.jsonl")
    try:
        if cenario == "vazio" or cenario.startswith("ciclo-janela"):
            os.makedirs(dados, mode=0o700)
        else:
            # cada cenário tem o seu exemplo do desenho (examples/amostra/); um nome desconhecido dá a amostra comum
            open(amostra, "w").write(subprocess.run([AMOSTRA, cenario], capture_output=True, text=True, check=True, env=env).stdout)
            subprocess.run([CLI, "--data-dir", dados, "ingest", amostra], env=env, check=True, stdout=subprocess.DEVNULL)
        if cenario.startswith("ciclo-janela"):
            # Compor, Execução, Modelos, Comparar… (scripts/telas-ciclo.json): os dados são os de scripts/dados-ciclo.py, com
            # a cena em KALANGO_TRAIN_CENA; o treino "em andamento" é um processo parado, e a placa é um nvidia-smi inventado
            treinador = subprocess.Popen(["sleep", "3600"])
            env["KALANGO_TRAIN_TREINADOR_PID"] = str(treinador.pid)
            binarios = os.path.join(base, "bin")
            os.makedirs(binarios)
            smi = os.path.join(binarios, "nvidia-smi")
            usada = os.environ.get("KALANGO_TRAIN_CAPTURA_VRAM_USADA", "2458")
            open(smi, "w").write('#!/bin/sh\ncase "$1" in\n*compute-apps*) ;;\n'
                                 f'*query-gpu=memory.total*) echo "24576, {int(usada)}" ;;\n'
                                 '*) echo "NVIDIA GeForce RTX 3090, 92, 17800, 24576, 71" ;;\nesac\n')
            os.chmod(smi, 0o755)
            env["PATH"] = binarios + os.pathsep + env["PATH"]
            env["KALANGO_TRAIN_CAPTURA_CONGELADA"] = "1"
            # o relógio do desenho também nos dados, que o leem de time.time_ns()
            relogio = ("import runpy, sys, time; t = int(sys.argv.pop(1)) * 10**9; time.time_ns = lambda: t; sys.argv.pop(0); "
                       "runpy.run_path(sys.argv[0], run_name='__main__')")
            subprocess.run([sys.executable, "-I", "-c", relogio, AGORA, os.path.join(RAIZ, "scripts", "dados-ciclo.py"), base, dados],
                           env=env, check=True, stdout=subprocess.DEVNULL)
        if cenario in ("visao-atrasada", "parado-visao-atrasada"):
            # o treino em andamento do desenho (DPO 66 %): a janela só mostra uma execução cujo processo vive, então um
            # processo parado faz de treinador enquanto a captura dura (examples/curadoria/visao.rs grava o resto)
            treinador = subprocess.Popen(["sleep", "3600"])
            env["KALANGO_TRAIN_TREINADOR_PID"] = str(treinador.pid)
        if cenario not in ("vazio", "ciclo-janela"):
            # o estado de curadoria do cenário (examples/curadoria/); um nome desconhecido não grava nada
            subprocess.run([CURADORIA, dados, cenario], env=env, check=True, stdout=subprocess.DEVNULL)
        if cenario == "ciclo":
            # as avaliações inventadas não têm a versão selada no banco, e sem isto a tela diria que não contam
            env["KALANGO_TRAIN_CAPTURA_CONGELADA"] = "1"
            # o ciclo com dados de verdade, tudo no HOME temporário: um conjunto exportado (32 conversas sintéticas
            # de testes/ciclo) e um registro com o modelo de fábrica (bytes inventados) e um candidato
            exp = os.path.join(dados, "exportacoes", "fumaca-sft-v1")
            os.makedirs(exp, mode=0o700)
            linhas = open(os.path.join(RAIZ, "testes", "ciclo", "conversas.jsonl")).read().splitlines()[:32]
            open(os.path.join(exp, "train.jsonl"), "w").write("\n".join(linhas) + "\n")
            modelos = os.path.join(base, ".local", "share", "kalango", "modelos")
            os.makedirs(modelos)
            open(os.path.join(modelos, "LFM3-1.7B-Q4_K_M.gguf"), "wb").write(b"GGUF fabrica inventada")
            cand = os.path.join(base, "candidato.gguf")
            open(cand, "wb").write(b"GGUF candidato inventado")
            subprocess.run([CLI, "modelos", "candidato", cand], env=env, check=True, stdout=subprocess.DEVNULL)
        if "atrasada" in cenario:
            # a ingestão descartou itens (fila cheia): o contador que o receptor mantém, num armazém inventado
            import sqlite3
            c = sqlite3.connect(os.path.join(dados, "train.db"))
            c.execute("INSERT OR REPLACE INTO counters(name, value) VALUES ('dropped', 620), ('dropped_traces', 31)")
            hoje = time.strftime("%Y%m%d", time.gmtime(int(AGORA)))
            c.execute("INSERT OR REPLACE INTO daily_counters(day, name, value) VALUES (?, 'dropped_traces', 31)", (hoje,))
            c.commit()
            c.close()
        ocupado = {"visao-atrasada": 41, "parado-visao-atrasada": 41, "configuracoes": 40, "configuracoes-ilegiveis": 1}.get(cenario)
        if ocupado:
            encher(os.path.join(dados, "train.db"), ocupado << 30)
        if "carregando" in cenario:
            # a lista pede a primeira página 60 s depois (um disco lento de propósito): o resumo já chegou (o total e a
            # ingestão aparecem) e a lista ainda mostra os esqueletos quando a janela é capturada
            env["KALANGO_TRAIN_ATRASO_LISTA_MS"] = "60000"
        if cenario != "vazio" and not cenario.startswith("parado") and os.path.exists(amostra):
            # sem a retenção: ela usa o relógio de verdade, e os rastros inventados são do dia do desenho. Quando rodava
            # depois do lote, apagava os mais velhos e a lista dizia "157 rastros" no lugar de 1 284
            daemon = subprocess.Popen([CLI, "--data-dir", dados, "daemon", "--no-retention"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(60):
                if os.path.exists(sock):
                    break
                time.sleep(0.1)
            # o mesmo lote pelo socket: os contadores da ingestão contam algo de verdade
            # (por este processo, que vive até o fim da captura: um rastro cujo emissor morreu aparece interrompido)
            emissor = http.client.HTTPConnection("traind")
            emissor.sock = socket.socket(socket.AF_UNIX)
            emissor.sock.connect(sock)
            for linha in open(amostra):
                emissor.request("POST", "/v1/traces", linha.rstrip("\n").encode(), {"Content-Type": "application/json"})
                emissor.getresponse().read()
            time.sleep(1.2)
        if cenario == "parado-visao-atrasada":
            # o receptor respondeu pela última vez às 14:02 do relógio do desenho
            open(os.path.join(dados, "ultimo-sinal"), "w").write(str((int(AGORA) - 38 * 60) * 10**9))
        if cenario == "rastro-em-andamento":
            # o relógio logo depois do começo da resposta (14:32:12): as barras abertas vão até agora
            env["KALANGO_TRAIN_AGORA"] = str(int(AGORA) - 468)
        # a captura com passos longos (um treino de verdade, por exemplo) espera o tempo dos passos
        # Configurações mostra o caminho do socket. O app o monta sozinho (sem KALANGO_TRAIND_SOCKET) a partir da pasta de
        # execução, que aqui é a temporária; só na tela o nome dela vira o da sessão, que é o que a pessoa vê
        env.pop("KALANGO_TRAIND_SOCKET")
        env["KALANGO_TRAIN_CAPTURA_SESSAO"] = f"/run/user/{os.getuid()}"
        r = subprocess.run([APP, "--data-dir", dados], env=env, timeout=max(90, int(env["KALANGO_TRAIN_CAPTURA_MS"]) // 1000 + 60))
        if r.returncode == 0:
            if falhas:
                sys.exit(f"passos sem alvo: {', '.join(falhas)}")
            if not os.path.exists(parcial):
                sys.exit("o app saiu sem escrever a captura")
            os.replace(parcial, saida)
        sys.exit(r.returncode)
    finally:
        if os.path.exists(parcial):
            os.remove(parcial)
        parar.set()
        if treinador:
            treinador.kill()
            treinador.wait()
        if daemon:
            daemon.terminate()
            try:
                daemon.wait(5)
            except subprocess.TimeoutExpired:
                daemon.kill()
        shutil.rmtree(base, ignore_errors=True)


main()
