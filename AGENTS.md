# Kalango Train — instruções para agentes de código

As regras da casa, as licenças aceitas e os não negociáveis são os do KalangoOS: leia o
[AGENTS.md do KalangoOS](https://github.com/kalangoos/kalangoos/blob/main/AGENTS.md) antes de mexer aqui. O
`CLAUDE.md`, se existir, só aponta para cá. O plano completo (arquitetura, matriz de recursos, telas, fases) é
[`docs/PLANO.md`](docs/PLANO.md): leia a seção da fase em que você vai mexer e a lista "Não verificado".

O que vale a mais neste repositório:

- **Nada entra num conjunto de dados sem limpeza de dados pessoais e sem a aprovação da pessoa.** Nenhum caminho de
  código pode gravar um item em `dataset_items` aprovado por conta própria. Conteúdo externo (e-mail, web, arquivos de
  terceiros) é excluído por padrão: a procedência (`provenance`) viaja com o item e o filtro é testado.
- **Treino só na GPU local e só com consentimento** registrado por execução. Nenhum modelo novo substitui o ativo sem
  vencer a avaliação congelada de uso próprio **e** a suíte de segurança (aprovações, "nunca", níveis), com ponto de
  restauração e o botão "modelo de fábrica".
- **Python (liquid-finetune) é só uma ferramenta isolada**, num ambiente gerenciado, iniciado pelo app. Nunca no
  núcleo do sistema, nunca importado por um crate nosso. Sem rede durante o treino, salvo download de modelo ou
  conjunto de dados explicitamente permitido. **Segredos (token do HF, tokens do Modal) ficam no `kalangod`**, nunca
  com o agente nem com o processo Python de treino.
- **Modelos nunca entram no repositório, no pacote nem na ISO** (licença do LFM3: limite de US$ 10 milhões).
- **Rust em tudo o que é nosso.** `unsafe` só na fronteira FFI (NVML via `libloading`, `pidfd`, `landlock`), cada bloco
  com um comentário `SAFETY:`. Desempenho é requisito: meça antes e depois e diga os números.
- **Identificadores em inglês; textos para pessoas em pt-BR** por `tr("English")` com a tradução no catálogo.
- **Testes de modelo usam o modelo real** (LFM3 pelo llama.cpp), nunca um modelo falso; o que é determinístico vira
  teste de unidade de funções puras. **Testes nunca tocam a pasta pessoal real, os rastros reais, nem a GPU sem a
  variável que a liga** (`KALANGO_TRAIN_GPU=1`). Dados de teste são sempre inventados.
- **Design primeiro (FigCraft):** nenhuma tela existe em código antes de existir no Design System. Sem sombras;
  cantos 8 (janelas e painéis), 6 (cartões, chaves), 4 (controles); telas que se ajustam ao espaço.
- **Diga só o que rodou.** Recursos que exigem cluster ou conta (Modal, SLURM, Kubernetes) não podem ser verificados
  aqui: a matriz em `docs/PLANO.md` diz qual é qual; não marque como verificado o que só foi gerado.

## Construir e testar (quando houver código)

```sh
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
# a GPU de verdade (RTX 3090) e o ambiente Python gerenciado: o ciclo inteiro (curadoria, treino, GGUF, portão,
# registro); as outras rodadas na GPU estão em docs/CICLO-1.md, "Para repetir"
# (todo treino é isolado pelo kalango-train-sandbox, que precisa estar compilado ao lado)
cargo build -p train-runner
KALANGO_TRAIN_GPU=1 cargo test -p train-export --test fumaca_gpu -- --ignored --nocapture
```

Trabalho pesado (compilar, treinar) roda por `~/.local/bin/kalango-limitado`; o diretório de destino do cargo é
persistente e o `sccache` fica ligado. Nunca coloque ambientes, modelos ou imagens em `/mnt/servidores`.
