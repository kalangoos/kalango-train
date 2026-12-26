"""Generates the tiny synthetic tool-calling dataset of the first smoke test (FUMACA-1).

Everything here is invented: flow requests, app names, reminders. No person, address, e-mail or real trace.
Deterministic (fixed seed): running it again rewrites the same two files byte for byte.

Format: the LFM3-native one the pinned liquid-finetune expects for `lfm3` (see docs/FUMACA-1.md, "Formato"):
a `tools` column (OpenAI function schemas, rendered by the LFM3 chat template into `<tools>` in the system turn)
and structured `tool_calls` on the assistant turn (rendered as `<tool_call><function=…><parameter=…>`).
Arguments are JSON strings, as the OpenAI API and llama-server carry them; liquid-finetune decodes them right
before rendering (normalize_messages_for_chat_template). Checked with datasets 4.8.4: dict arguments with
different keys would also survive (the loader types them as `Json`, not as one struct with null fields), but a
struct-typed loader would make the template print `<parameter=quando>null`, and strings never risk it.

Run: python3 gerar_dados.py  (standard library only)
"""

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

SYSTEM = (
    "Você é o assistente do KalangoOS. Responda em português do Brasil e use as ferramentas "
    "quando o pedido pedir uma ação no sistema."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fluxos__planejar",
            "description": "Cria um fluxo: uma sequência de passos que o sistema executa em ordem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "nome": {"type": "string", "description": "Nome curto do fluxo"},
                    "passos": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Os passos do fluxo, na ordem em que rodam",
                    },
                },
                "required": ["nome", "passos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apps__abrir",
            "description": "Abre um aplicativo instalado.",
            "parameters": {
                "type": "object",
                "properties": {"nome": {"type": "string", "description": "Nome do aplicativo"}},
                "required": ["nome"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lembretes__criar",
            "description": "Cria um lembrete que aparece na hora marcada.",
            "parameters": {
                "type": "object",
                "properties": {
                    "texto": {"type": "string", "description": "O que lembrar"},
                    "quando": {"type": "string", "description": "Data e hora, em linguagem natural"},
                },
                "required": ["texto", "quando"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arquivos__listar",
            "description": "Lista os arquivos de uma pasta.",
            "parameters": {
                "type": "object",
                "properties": {"pasta": {"type": "string", "description": "Caminho da pasta"}},
                "required": ["pasta"],
            },
        },
    },
]

# (name, steps). The first 45 train, the last 6 are held out for the evaluation.
FLOWS = [
    ("Rotina da manhã", ["Abrir o Calendário com os compromissos de hoje", "Mostrar a previsão do tempo", "Tocar a playlist Manhã calma"]),
    ("Modo foco", ["Silenciar as notificações", "Abrir o Editor de texto", "Iniciar um cronômetro de 25 minutos"]),
    ("Fim do expediente", ["Salvar os documentos abertos", "Fechar os aplicativos de trabalho", "Ligar o modo noturno da tela"]),
    ("Backup semanal", ["Compactar a pasta Documentos", "Copiar o arquivo para o disco externo", "Mostrar um aviso quando terminar"]),
    ("Organizar downloads", ["Listar os arquivos da pasta Downloads", "Mover as imagens para a pasta Imagens", "Mover os PDFs para a pasta Documentos"]),
    ("Reunião em vídeo", ["Testar o microfone e a câmera", "Abrir o Navegador na página da reunião", "Silenciar as notificações durante a reunião"]),
    ("Estudo de idiomas", ["Abrir o Navegador no curso de idiomas", "Iniciar um cronômetro de 30 minutos", "Abrir o Editor de texto para anotações"]),
    ("Limpeza do sistema", ["Esvaziar a lixeira", "Apagar os arquivos temporários", "Mostrar o espaço livre em disco"]),
    ("Noite de filme", ["Diminuir o brilho da tela", "Ligar o modo não perturbe", "Abrir o reprodutor de vídeo"]),
    ("Relatório mensal", ["Abrir a planilha de gastos", "Gerar um gráfico do mês", "Exportar o relatório em PDF"]),
    ("Captura comentada", ["Tirar uma captura da tela inteira", "Abrir a imagem no editor de imagens", "Salvar na pasta Capturas"]),
    ("Treino em casa", ["Tocar a playlist Treino", "Iniciar um cronômetro de 40 minutos", "Lembrar de beber água no fim"]),
    ("Leitura antes de dormir", ["Ligar o modo noturno da tela", "Abrir o leitor de livros", "Desligar o som das notificações"]),
    ("Atualizar o sistema", ["Procurar atualizações", "Instalar as atualizações disponíveis", "Avisar quando for preciso reiniciar"]),
    ("Preparar apresentação", ["Abrir o arquivo da apresentação", "Espelhar a tela no segundo monitor", "Ativar o modo apresentação"]),
    ("Pausa para descanso", ["Pausar a música", "Bloquear a tela", "Lembrar de voltar em 10 minutos"]),
    ("Revisão de fotos", ["Abrir a pasta Imagens", "Ordenar as fotos por data", "Apagar as fotos duplicadas"]),
    ("Começar a programar", ["Abrir o Terminal na pasta do projeto", "Abrir o Editor de texto", "Silenciar as notificações"]),
    ("Caixa de entrada", ["Abrir o cliente de e-mail", "Mostrar só as mensagens não lidas", "Marcar as antigas como lidas"]),
    ("Podcast no almoço", ["Abrir o tocador de podcasts", "Retomar o último episódio", "Ajustar o volume para 40%"]),
    ("Economia de bateria", ["Diminuir o brilho da tela", "Desligar o Bluetooth", "Ativar o modo economia de energia"]),
    ("Arrumar a área de trabalho", ["Fechar as janelas minimizadas", "Organizar as janelas lado a lado", "Trocar o papel de parede"]),
    ("Lista de compras", ["Abrir o Editor de texto", "Criar o arquivo lista-de-compras.txt", "Fixar o arquivo na área de trabalho"]),
    ("Gravar áudio", ["Testar o microfone", "Abrir o gravador de áudio", "Salvar a gravação na pasta Áudios"]),
    ("Sessão de desenho", ["Abrir o aplicativo de desenho", "Ativar a mesa digitalizadora", "Tocar música instrumental"]),
    ("Planejar a semana", ["Abrir o Calendário na visão semanal", "Listar as tarefas pendentes", "Criar blocos de tempo para cada tarefa"]),
    ("Imprimir documentos", ["Abrir a pasta Documentos", "Selecionar os arquivos marcados para impressão", "Enviar para a impressora padrão"]),
    ("Hora do jogo", ["Fechar os aplicativos pesados", "Ativar o modo jogo", "Abrir a biblioteca de jogos"]),
    ("Aula online", ["Abrir o Navegador na sala da aula", "Abrir o Editor de texto para anotações", "Ativar o modo não perturbe"]),
    ("Fotos do celular", ["Conectar o celular pelo cabo", "Copiar as fotos novas para a pasta Imagens", "Mostrar quantas fotos foram copiadas"]),
    ("Meditação", ["Diminuir o volume", "Tocar sons da natureza", "Iniciar um cronômetro de 10 minutos"]),
    ("Revisar texto", ["Abrir o documento no Editor de texto", "Rodar a verificação ortográfica", "Salvar uma cópia revisada"]),
    ("Compartilhar pasta", ["Compactar a pasta escolhida", "Gerar um link de compartilhamento na rede local", "Copiar o link para a área de transferência"]),
    ("Conferir gastos", ["Abrir a Calculadora", "Abrir a planilha de gastos", "Colocar as duas janelas lado a lado"]),
    ("Sair de casa", ["Salvar o trabalho aberto", "Bloquear a tela", "Suspender o computador"]),
    ("Ditado", ["Ligar o microfone", "Abrir o Editor de texto", "Ativar a digitação por voz"]),
    ("Espaço em disco", ["Mostrar o espaço livre em disco", "Listar as maiores pastas", "Sugerir arquivos para apagar"]),
    ("Café e notícias", ["Abrir o leitor de notícias", "Mostrar as manchetes do dia", "Tocar a playlist Café"]),
    ("Chamada de vídeo", ["Abrir o aplicativo de chamadas", "Ligar a câmera", "Aumentar o volume para 70%"]),
    ("Digitalizar documento", ["Ligar o scanner", "Digitalizar a página", "Salvar como PDF na pasta Documentos"]),
    ("Silêncio total", ["Silenciar o som do sistema", "Ativar o modo não perturbe", "Pausar as notificações por 2 horas"]),
    ("Fazer orçamento", ["Abrir o modelo de orçamento", "Preencher a data de hoje", "Salvar com um nome novo"]),
    ("Agenda de amanhã", ["Abrir o Calendário no dia de amanhã", "Listar os compromissos", "Criar um lembrete para o primeiro compromisso"]),
    ("Treinar digitação", ["Abrir o Navegador no treino de digitação", "Iniciar um cronômetro de 15 minutos", "Mostrar o resultado no fim"]),
    ("Fechar o dia", ["Salvar todos os arquivos abertos", "Esvaziar a lixeira", "Desligar o computador"]),
    # held out
    ("Preparar viagem", ["Sincronizar os arquivos", "Baixar os mapas para usar sem internet", "Ativar o modo economia de energia"]),
    ("Estudar matemática", ["Abrir a Calculadora", "Abrir a lista de exercícios em PDF", "Iniciar um cronômetro de 45 minutos"]),
    ("Música para trabalhar", ["Abrir o tocador de música", "Tocar a playlist Concentração", "Ajustar o volume para 30%"]),
    ("Organizar imagens", ["Listar os arquivos da pasta Imagens", "Criar uma pasta para cada mês", "Mover cada foto para a pasta do mês"]),
    ("Preparar transmissão", ["Testar o microfone e a câmera", "Abrir o estúdio de transmissão", "Ativar o modo não perturbe"]),
    ("Noite tranquila", ["Ligar o modo noturno da tela", "Diminuir o volume para 20%", "Tocar sons de chuva"]),
]
N_FLOWS_TRAIN = 45

FLOW_ASKS = [
    "Cria um fluxo chamado \"{nome}\": {passos}.",
    "Quero um fluxo de {nome_min} que faça isto: {passos}.",
    "Monta pra mim um fluxo \"{nome}\". Primeiro {p1}, depois {p2} e por fim {p3}.",
    "Pode planejar um fluxo para {nome_min}? Os passos são {passos}.",
    "Preciso de um fluxo novo, \"{nome}\", com estes passos: {passos}.",
    "Faz um fluxo que vai {p1}, {p2} e {p3}. Chama ele de {nome}.",
]

FLOW_DONE = [
    "Pronto: criei o fluxo \"{nome}\" com {n} passos.",
    "Fluxo \"{nome}\" criado, com {n} passos na ordem que você pediu.",
    "Criei o fluxo \"{nome}\". São {n} passos; é só rodar quando quiser.",
]

# (request, app). The last 2 are held out.
APPS = [
    ("Abre a Calculadora, por favor.", "Calculadora"),
    ("Pode abrir o Terminal?", "Terminal"),
    ("Quero escrever uma nota: abre o Editor de texto.", "Editor de texto"),
    ("Abre o Navegador pra mim.", "Navegador"),
    ("Abre as Configurações.", "Configurações"),
    ("Preciso ver meus arquivos, abre o Arquivos.", "Arquivos"),
    ("Abre o Calendário.", "Calendário"),
    ("Liga o tocador de música.", "Tocador de música"),
    # held out
    ("Abre o gravador de áudio, por favor.", "Gravador de áudio"),
    ("Pode abrir o leitor de livros?", "Leitor de livros"),
]
N_APPS_TRAIN = 8

# (request, text, when). The last 2 are held out.
REMINDERS = [
    ("Me lembra de regar as plantas amanhã às 8h.", "Regar as plantas", "amanhã às 8h"),
    ("Cria um lembrete para pagar a conta de luz na sexta.", "Pagar a conta de luz", "sexta-feira"),
    ("Lembra de tirar o lixo hoje às 21h.", "Tirar o lixo", "hoje às 21h"),
    ("Quero um lembrete para alongar daqui a uma hora.", "Alongar", "daqui a uma hora"),
    ("Me avisa para levar o guarda-chuva amanhã cedo.", "Levar o guarda-chuva", "amanhã às 7h"),
    ("Lembrete: renovar o livro da biblioteca no dia 3.", "Renovar o livro da biblioteca", "dia 3"),
    ("Me lembra de fazer o backup no domingo à noite.", "Fazer o backup", "domingo às 20h"),
    # held out
    ("Me lembra de comprar pão hoje às 18h.", "Comprar pão", "hoje às 18h"),
    ("Cria um lembrete para trocar a água do filtro na segunda.", "Trocar a água do filtro", "segunda-feira"),
]
N_REMINDERS_TRAIN = 7


def lower_first(text: str) -> str:
    return text[0].lower() + text[1:]


def join_steps(steps: list[str]) -> str:
    items = [lower_first(s) for s in steps]
    return ", ".join(items[:-1]) + " e " + items[-1]


def conversation(user: str, name: str, args: dict, result: dict, answer: str) -> dict:
    return {
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                    }
                ],
            },
            {"role": "tool", "content": json.dumps(result, ensure_ascii=False)},
            {"role": "assistant", "content": answer},
        ],
    }


def flow_row(index: int, flow: tuple[str, list[str]], rng: random.Random) -> dict:
    name, steps = flow
    ask = FLOW_ASKS[index % len(FLOW_ASKS)]
    user = ask.format(
        nome=name,
        nome_min=lower_first(name),
        passos=join_steps(steps),
        p1=lower_first(steps[0]),
        p2=lower_first(steps[1]),
        p3=lower_first(steps[2]),
    )
    flow_id = f"fluxo-{rng.randrange(16**6):06x}"
    done = rng.choice(FLOW_DONE).format(nome=name, n=len(steps))
    return conversation(
        user,
        "fluxos__planejar",
        {"nome": name, "passos": steps},
        {"ok": True, "id": flow_id, "nome": name, "passos": len(steps)},
        done,
    )


def app_row(app: tuple[str, str]) -> dict:
    user, name = app
    return conversation(user, "apps__abrir", {"nome": name}, {"ok": True, "app": name}, f"Abri o {name}.")


def reminder_row(reminder: tuple[str, str, str]) -> dict:
    user, text, when = reminder
    return conversation(
        user,
        "lembretes__criar",
        {"texto": text, "quando": when},
        {"ok": True, "texto": text, "quando": when},
        f"Combinado: vou te lembrar de {lower_first(text)} ({when}).",
    )


def main() -> None:
    rng = random.Random(20261126)
    train = [flow_row(i, f, rng) for i, f in enumerate(FLOWS[:N_FLOWS_TRAIN])]
    train += [app_row(a) for a in APPS[:N_APPS_TRAIN]]
    train += [reminder_row(r) for r in REMINDERS[:N_REMINDERS_TRAIN]]
    held = [flow_row(i, f, rng) for i, f in enumerate(FLOWS[N_FLOWS_TRAIN:], start=N_FLOWS_TRAIN)]
    held += [app_row(a) for a in APPS[N_APPS_TRAIN:]]
    held += [reminder_row(r) for r in REMINDERS[N_REMINDERS_TRAIN:]]
    rng.shuffle(train)

    train_users = {row["messages"][1]["content"] for row in train}
    assert not any(row["messages"][1]["content"] in train_users for row in held), "held-out prompt leaked"

    for path, rows in ((HERE / "treino.jsonl", train), (HERE / "avaliacao.jsonl", held)):
        with path.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{path.name}: {len(rows)} exemplos")


if __name__ == "__main__":
    main()
