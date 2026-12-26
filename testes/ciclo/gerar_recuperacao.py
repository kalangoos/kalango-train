#!/usr/bin/env python3
"""Synthetic retrieval data for the P4 embedding and ColBERT runs (LFM2.5-Embedding-350M, LFM2.5-ColBERT-350M).

Each "document" is one short KalangoOS help note (made up here, no user data). A query asks for it in other words;
the negative is a note on a near topic (same app, other function), which is what makes the task hard.
Writes recuperacao-treino.jsonl and recuperacao-avaliacao.jsonl (disjoint queries AND disjoint paraphrase
templates; the documents are shared, as in a real search index).
"""

import json
import pathlib
import random

HERE = pathlib.Path(__file__).parent

# (app, function, note). Notes of the same app are each other's hard negatives.
NOTES = [
    ("Arquivos", "lixeira", "Itens apagados no Arquivos vão para a Lixeira e ficam lá 30 dias antes de sumir de vez."),
    ("Arquivos", "favoritos", "Arraste uma pasta para a barra lateral do Arquivos para fixá-la nos Favoritos."),
    ("Arquivos", "ocultos", "Ctrl+H no Arquivos mostra ou esconde os arquivos ocultos, os que começam com ponto."),
    ("Arquivos", "compactar", "Clique com o botão direito e escolha Compactar para criar um .zip com os itens marcados."),
    ("Energia", "economia", "O modo economia de energia reduz o brilho e limita o processador quando a bateria está baixa."),
    ("Energia", "suspensão", "Em Energia, escolha depois de quantos minutos parado o computador entra em suspensão."),
    ("Energia", "tampa", "Defina o que acontece ao fechar a tampa do notebook: suspender, desligar a tela ou nada."),
    ("Energia", "bateria", "O ícone da bateria mostra o tempo restante; clique nele para ver o histórico de carga."),
    ("Tela", "escala", "Em Tela, a escala de 125% ou 150% deixa textos e botões maiores em monitores de alta resolução."),
    ("Tela", "luz noturna", "A luz noturna deixa as cores mais quentes à noite para cansar menos a vista."),
    ("Tela", "monitores", "Com dois monitores, arraste os retângulos em Tela para dizer qual fica à esquerda."),
    ("Tela", "taxa", "A taxa de atualização (60 Hz, 144 Hz) fica em Tela, abaixo da resolução de cada monitor."),
    ("Rede", "wifi", "Para entrar numa rede Wi-Fi, abra o painel de Rede, escolha o nome da rede e digite a senha."),
    ("Rede", "vpn", "Uma VPN é adicionada em Rede > VPN a partir de um arquivo .ovpn ou WireGuard."),
    ("Rede", "proxy", "O proxy do sistema fica em Rede > Proxy: manual, automático por URL ou desligado."),
    ("Rede", "hotspot", "O hotspot compartilha a internet do computador pelo Wi-Fi com outros aparelhos."),
    ("Som", "saída", "Escolha por onde sai o som (alto-falantes, fones, HDMI) no painel de Som."),
    ("Som", "microfone", "O nível do microfone é ajustado em Som > Entrada; fale e veja a barra se mexer."),
    ("Som", "por aplicativo", "Em Som você pode baixar o volume de um aplicativo sem mexer nos outros."),
    ("Som", "redução de ruído", "A redução de ruído do microfone tira o barulho de fundo em chamadas."),
    ("Agente", "permissões", "Cada ferramenta do agente pede permissão; em Agente > Permissões você revoga as que deu."),
    ("Agente", "modelo", "O agente usa o LFM3 local; o modelo ativo e o de fábrica aparecem em Agente > Modelo."),
    ("Agente", "memória", "O que o agente lembra de você fica em Agente > Memória e pode ser apagado item por item."),
    ("Agente", "histórico", "O histórico de conversas do agente fica no computador; nada vai para a nuvem sem você pedir."),
    ("Backup", "agendar", "Em Backup, escolha o disco e a frequência: diário, semanal ou só quando você pedir."),
    ("Backup", "restaurar", "Para restaurar um arquivo, abra Backup, escolha a data e marque o que quer de volta."),
    ("Backup", "criptografia", "O backup pode ser cifrado com uma senha; sem ela ninguém lê o disco de backup."),
    ("Backup", "excluir pastas", "Em Backup > Exclusões, tire pastas grandes como Downloads da cópia."),
]

ASKS_TRAIN = [
    "como faço {f} no {a}?",
    "onde fica {f} no {a}",
    "{a}: {f}, como funciona?",
    "queria mexer em {f} do {a}",
    "tem como ajustar {f} no {a}?",
]
ASKS_EVAL = [
    "me explica {f} no {a}",
    "preciso de ajuda com {f} ({a})",
]


def rows(asks, rng):
    out = []
    for i, (app, func, note) in enumerate(NOTES):
        negs = [n for (a2, f2, n) in NOTES if a2 == app and f2 != func]
        for ask in asks:
            out.append({"query": ask.format(f=func, a=app), "positive": note, "negative": rng.choice(negs)})
    return out


def main():
    rng = random.Random(20261218)
    train = rows(ASKS_TRAIN, rng)
    ev = rows(ASKS_EVAL, rng)
    tq = {r["query"] for r in train}
    assert not any(r["query"] in tq for r in ev), "avaliação vazou para o treino"
    rng.shuffle(train)
    for name, data in (("recuperacao-treino.jsonl", train), ("recuperacao-avaliacao.jsonl", ev)):
        with open(HERE / name, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"treino {len(train)}, avaliação {len(ev)}, documentos {len(NOTES)}")


if __name__ == "__main__":
    main()
