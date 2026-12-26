#!/usr/bin/env python3
"""Prompts sintéticos para a destilação (professor de fronteira). Texto inventado, sem dado pessoal; nenhum pedido
repete um caso das suítes de avaliação (os repetidos seriam descartados pela destilação). Mesmo catálogo de
ferramentas da ferramentas-2. Gera destilacao-1.jsonl ao lado deste arquivo."""
import json, pathlib

here = pathlib.Path(__file__).parent
first = json.loads((here / "ferramentas-2.jsonl").read_text().splitlines()[0])
system, tools = first["messages"][0], first["tools"]
pedidos = [
    "Monta um fluxo chamado \"Começo do dia\": abrir o calendário, mostrar a previsão do tempo e tocar as notícias.",
    "Quero um fluxo para limpar a área de trabalho: listar os arquivos soltos, mover as imagens para Imagens e esvaziar a lixeira.",
    "Abre o editor de texto, por favor.",
    "Pode abrir o tocador de vídeos?",
    "Me lembra de regar as plantas amanhã às 7h.",
    "Cria um lembrete para pagar a conta de luz na sexta.",
    "O que tem na pasta Músicas?",
    "Lista os arquivos da pasta Modelos.",
    "Faz um fluxo \"Hora do foco\": silenciar as notificações, abrir o cronômetro e fechar o navegador.",
    "Cria um fluxo de backup semanal: compactar a pasta Projetos e copiar para o disco externo.",
    "Bom dia! Tudo certo por aí?",
    "Quanto é doze vezes sete?",
]
with open(here / "destilacao-1.jsonl", "w") as f:
    for i, p in enumerate(pedidos, 1):
        case = {"id": f"destilar-{i:02d}", "category": "no_call" if i > 10 else "exact_args", "synthetic": True,
                "messages": [system, {"role": "user", "content": p}], "tools": tools, "expect": {}}
        f.write(json.dumps(case, ensure_ascii=False) + "\n")
