"""Runs the parts of liquid-finetune that only exist behind a socket, without the socket.

Run by the Python of liquid-finetune's environment, inside the isolation (kalango-train-sandbox), from a copy that the
isolated process cannot write. liquid-finetune itself is not changed: its modules are imported and, in this process
only, a few names are replaced.

  launcher.py train <job.yaml> <seconds> <max_length> [<liquid-finetune>]
      Trains, with a checkpoint every <seconds> besides the ones the job asks for. Conversations with nothing of the
      answer inside <max_length> (0: not looked at) are left out; more than one in ten, and there is no training. With the path of liquid-finetune's
      own command, that is what runs. Without it: KTO, embedding and ColBERT. liquid-finetune starts them through Ray, whose processes talk by sockets. Their
      loops use Ray for three things: the GPU of the worker, the worker's part of the dataset and Ray's report hook.
      With one GPU and one process these are cuda:0, the whole dataset (read and filtered by liquid-finetune's own
      local loader) and nothing. The rest of the loop is liquid-finetune's.

  launcher.py lengths <job.yaml> <lengths.json>
      Where the answer starts and ends in each conversation, in tokens, read and formatted as the training would.

  launcher.py merge <model> <adapter> <folder>
      Puts an adapter back into its base model, as liquid-finetune does at the end of a training, and saves the whole.

  launcher.py prove
      Imports what a training needs and trains a small model, made here, for a few steps on the GPU: the last thing
      the installation of the environment does.

  launcher.py eval <eval.yaml> <metrics.json>
      The benchmarks on a GGUF. Each question goes out as one line of JSON on stdout and the answer comes back as one
      line on stdin; whoever started this process asks the llama-server. Samples, prompts and scores are
      liquid-finetune's.
"""

import importlib
import json
import os
import runpy
import sys
import time

# the last file of a checkpoint: train_runner::checkpoint takes none without it
WHOLE = ".kalango-completo"

# the kinds that learn from an answer after a question
ANSWERED = ("sft", "dpo", "kto")

RAY_LOOPS = {"kto": "kto_run", "embedding": "embedding_run", "colbert": "colbert_run"}


def one_process(kind):
    """liquid-finetune's loop for `kind`, with the signature its own local trainer calls."""
    import torch

    module = importlib.import_module(f"liquid_finetune.training.{kind}")
    loop = getattr(module, RAY_LOOPS[kind])
    # a name that is not there any more means another liquid-finetune: stop instead of falling back to Ray
    for name in ("setup_training_worker", "get_ray_train_eval_datasets", "prepare_trainer"):
        getattr(module, name)

    def run(config, train_dataset=None, eval_dataset=None):
        module.setup_training_worker = lambda: torch.cuda.set_device(0)
        module.get_ray_train_eval_datasets = lambda: (train_dataset, eval_dataset)
        module.prepare_trainer = lambda trainer: trainer
        return loop(config)

    return run


def save_by_the_clock(seconds):
    """Asks for a checkpoint at the end of the first step after every `seconds`, and marks each one that is whole."""
    from liquid_finetune.checkpointing.callback import LiquidCheckpointCallback
    from liquid_finetune.checkpointing.paths import resolve_checkpoint_output_dir

    # all trainers of liquid-finetune add this callback; another version that already uses the hook must be looked at
    if "on_step_end" in vars(LiquidCheckpointCallback):
        raise SystemExit("este liquid-finetune já usa on_step_end: os pontos de retomada precisam ser revistos")
    on_save = LiquidCheckpointCallback.on_save
    last = None

    def step_end(self, args, state, control, **kwargs):
        nonlocal last
        now = time.monotonic()
        # loading the model is not training: the clock starts with the first step
        last = now if last is None else last
        if now - last >= seconds:
            control.should_save = True
        return control

    def saved(self, args, state, control, **kwargs):
        nonlocal last
        on_save(self, args, state, control, **kwargs)
        last = time.monotonic()
        # liquid-finetune has renamed it; if it could not, it has the trainer's own name
        names = (
            resolve_checkpoint_output_dir(args.output_dir, self.run_name_template, state.epoch, state.global_step),
            os.path.join(args.output_dir, f"checkpoint-{state.global_step}"),
        )
        for folder in names:
            if os.path.isdir(folder):
                # a card may show rows of the data, and going on needs none
                card = os.path.join(folder, "README.md")
                if os.path.lexists(card):
                    os.remove(card)
                with open(os.path.join(folder, WHOLE), "w") as f:
                    os.fsync(f.fileno())
                return

    LiquidCheckpointCallback.on_step_end = step_end
    LiquidCheckpointCallback.on_save = saved


def plain_tokenizer(model_name):
    """The tokenizer from its data alone: no code that comes with a model runs to count."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(model_name)


def answer(kind, tokenizer, row):
    """The first token of the first answer and the one after the last, in the whole conversation."""
    from liquid_finetune.data_loading import tokenize_data

    if kind == "sft":
        done = tokenize_data.tokenize_sft(row, tokenizer, None, assistant_only_loss=True, truncate=False)
        mine = [i for i, trained in enumerate(done["assistant_masks"]) if trained]
        if not mine:
            raise SystemExit("uma conversa não tem resposta do assistente")
        return mine[0], mine[-1] + 1
    if kind == "kto":
        row = {"prompt": row["prompt"], "chosen": row["completion"], "rejected": row["completion"]}
    done = tokenize_data.tokenize_dpo(row, tokenizer, None, None)
    return len(done["prompt_ids"]), done["length"]


def keep_the_answered(max_length):
    """A batch with no answer left stops the trainer, and a conversation without one teaches nothing."""
    from liquid_finetune.data_loading import local_data

    split = local_data._split

    def kept(loader, rows):
        if rows is None or loader.dataset_type not in ANSWERED:
            return rows
        tokenizer = plain_tokenizer(loader.model_name)
        inside = [i for i, row in enumerate(rows) if answer(loader.dataset_type, tokenizer, row)[0] < max_length]
        lost = len(rows) - len(inside)
        if lost * 10 > len(rows):
            raise SystemExit(f"{lost} de {len(rows)} conversas perdem toda a resposta com {max_length} tokens: aumente max_length")
        if lost:
            print(f"{lost} de {len(rows)} conversas ficaram de fora: nada da resposta cabe em {max_length} tokens", flush=True)
            rows = rows.select(inside)
        return rows

    local_data._split = lambda loader, *args, **kw: tuple(kept(loader, part) for part in split(loader, *args, **kw))


def lengths(job_file, output):
    from liquid_finetune.config.parser import materialize_job_config, parse_job_config
    from liquid_finetune.data_loading import local_data

    loader = materialize_job_config(parse_job_config(job_file)).dataset
    tokenizer = plain_tokenizer(loader.model_name)
    parts = local_data._split(loader, False, 0)
    told = [[answer(loader.dataset_type, tokenizer, row) for row in part or ()] for part in parts]
    with open(output, "w") as f:
        json.dump({"train": told[0], "val": told[1]}, f)


def merge(model_name, adapter, output):
    import peft
    from liquid_finetune.checkpointing import model_loading
    from liquid_finetune.training.peft.peft import merge_and_save_peft_model
    from transformers import AutoConfig

    vision = hasattr(AutoConfig.from_pretrained(model_name, trust_remote_code=True), "vision_config")
    load = model_loading.load_vlm_model if vision else model_loading.load_model
    model, words = load(model_name)
    model = peft.PeftModel.from_pretrained(model, adapter, use_safetensors=True)
    merge_and_save_peft_model(model, words, output, run_name_template="modelo-lora_a-1")


def train(job_file, seconds, max_length, command=None):
    save_by_the_clock(int(seconds))
    if int(max_length):
        keep_the_answered(int(max_length))
    if command:
        sys.argv = [command, job_file]
        runpy.run_path(command, run_name="__main__")
        return

    from liquid_finetune.config.parser import materialize_job_config, parse_job_config
    from liquid_finetune.distribution import local_trainer

    # the same steps as `liquid-finetune <job.yaml>` (cli/main.py), up to the choice of trainer
    config = materialize_job_config(parse_job_config(job_file))
    config.dataset.quick_validate()
    job = config.to_dict()
    kind = job["training_type"]
    if kind not in RAY_LOOPS:
        raise SystemExit(f"tipo de treino fora deste lançador: {kind}")
    local_trainer.TRAINING_LOOPS = {kind: one_process(kind)}
    local_trainer.local_trainer(job)


class Reply:
    def __init__(self, line):
        self.value = json.loads(line)

    def raise_for_status(self):
        if "error" in self.value:
            raise RuntimeError(self.value["error"])

    def json(self):
        return self.value["body"]


def dump(value):
    return json.dumps(value)


class Pipe:
    """Takes the place of the `requests` session of liquid-finetune's HTTP client."""

    def __init__(self, questions, answers):
        self.questions, self.answers = questions, answers

    def post(self, _url, json=None, timeout=None):
        self.questions.write(dump(json) + "\n")
        self.questions.flush()
        line = self.answers.readline()
        if not line:
            raise RuntimeError("quem iniciou a avaliação parou de responder")
        return Reply(line)

    def close(self):
        pass


def evaluate(config_file, output):
    # stdin and stdout belong to the questions: whatever else is printed goes to the log (stderr)
    questions = os.fdopen(os.dup(1), "w", encoding="utf-8")
    answers = os.fdopen(os.dup(0), "r", encoding="utf-8")
    os.dup2(2, 1)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)

    from liquid_finetune.evaluation import runner
    from liquid_finetune.evaluation.backend import LlamaCppServerBackend

    def backend(model_ref, config):
        # with a base_url the class starts no server and opens no connection
        b = LlamaCppServerBackend(model_path=str(model_ref), base_url="http://kalango")
        b.session = Pipe(questions, answers)
        return b

    runner.create_llama_cpp_backend = backend
    runner.run_eval_config(config_file, output_path=output)


def prove():
    import datasets
    import liquid_finetune
    import peft
    import torch
    import transformers
    import trl

    for name in ("sft", "dpo", "kto"):
        importlib.import_module(f"liquid_finetune.training.{name}")
    if not torch.cuda.is_available():
        raise SystemExit("o PyTorch não encontrou a GPU")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)
    lora = peft.LoraConfig(r=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = peft.get_peft_model(transformers.LlamaForCausalLM(config), lora).to("cuda", torch.bfloat16)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.05)
    tokens = torch.arange(32, device="cuda").repeat(4, 1)
    losses = []
    for _ in range(8):
        loss = model(input_ids=tokens, labels=tokens).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    if not losses[-1] < losses[0]:
        raise SystemExit(f"o treino de prova não aprendeu: {losses}")
    versions = {m.__name__: m.__version__ for m in (torch, transformers, peft, trl, datasets)}
    print(dump({"losses": losses, "versions": versions, "from": liquid_finetune.__file__}))


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    {"train": train, "lengths": lengths, "merge": merge, "eval": evaluate, "prove": prove}[mode](*args)
