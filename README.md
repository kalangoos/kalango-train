# Kalango Train

> **Estado (0.1.0, em desenvolvimento):** o app, a linha de comando e o receptor de rastros têm código e testes, e entram na
> ISO do KalangoOS. O treino pede uma placa NVIDIA e um ambiente que a pessoa instala pelo app. O que cada tela faz, e o que
> ainda não faz, está em [`docs/TELAS-STATUS.md`](docs/TELAS-STATUS.md); o plano, em [`docs/PLANO.md`](docs/PLANO.md).
> Licença: GPL-3.0-only (`LICENSE`); terceiros em `NOTICE`.

O app de treino do [KalangoOS](https://github.com/kalangoos/kalangoos): nativo, em Rust + GTK 4, no mesmo desenho
dos outros apps (Remote, Audio, VirtualDesk, Fluxos, Cast). Ele:

1. **captura** toda chamada de agente do sistema num **armazém de rastros embutido** (SQLite, no modelo de dados do
   Langfuse: rastros, observações, pontuações, sessões, conjuntos de dados, execuções, prompts; ingestão OTLP/HTTP com as
   convenções GenAI do OpenTelemetry; importação e exportação opcionais compatíveis com o Langfuse);
2. **transforma** esses rastros em conjuntos de dados especialistas **do uso próprio**, só depois de limpeza de dados
   pessoais e da **aprovação da pessoa**;
3. **treina, avalia e exporta** modelos locais da família LFM3 (a única que o KalangoOS usa) com os recursos do
   liquid-finetune (SFT, LoRA, DPO, KTO, embedding, ColBERT, VLM, GRPO, QAT, avaliação, GGUF), na GPU local, com consentimento, e só troca o modelo ativo depois de
   vencer uma avaliação congelada de uso próprio **e** a suíte de segurança, com ponto de restauração e botão de
   "modelo de fábrica". Única exceção à família LFM3: embedding e ColBERT usam LFM2.5-Embedding-350M e
   LFM2.5-ColBERT-350M, permitidos até existir um modelo LFM3 de embedding. MoE fica sem suporte nesta versão: não
   existe modelo MoE LFM3.

O Python do liquid-finetune roda só como ferramenta isolada, num ambiente gerenciado pelo app, nunca no núcleo do
sistema. Os dados não saem da máquina; um modelo geral alimentado por dados de todas as pessoas **não** faz parte do
plano.

Fases: P0 desenho no FigCraft · P1 armazém + ingestão + explorador · P2 curadoria · P3 compositor de trabalhos
SFT/LoRA/DPO/KTO + execução local + avaliação + exportação GGUF + registro (o primeiro ciclo útil, na RTX 3090) ·
P4 embedding/ColBERT/VLM/GRPO/QAT · P5 SLURM/Modal/Kubernetes · P6 avaliação assíncrona, lmms-eval, avançado.
