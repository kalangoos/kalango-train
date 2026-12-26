//! A whole run ([`run::start`]) with an invented tool in the place of liquid-finetune: the "trainer" is a script that
//! attacks, the dataset and the model folder were written by somebody else. No GPU, no model.

use std::collections::BTreeMap;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use train_core::privacy::{ApprovalOrigin, PersonApproval};
use train_runner::bench;
use train_runner::checkpoint;
use train_runner::code::CodeError;
use train_runner::consent::ConsentedJob;
use train_runner::env::Tool;
use train_runner::inputs::InputError;
use train_runner::job::{CheckpointRef, JobError, JobSpec, Kind, Lora, Reward};
use train_runner::merge::{self, Parts};
use train_runner::run::{self, RunError};

/// What the "trainer" does: tries the original dataset, then leaves a child in another session.
const TRAINER: &str = r#"
import json, os, subprocess, sys
job = open(sys.argv[1]).read()
out = os.environ["OUTPUT_DIR"]
train = next(l.split(":", 1)[1].strip().strip('"') for l in job.splitlines() if "train_path" in l)
text = open(train).read()
original = open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "original")).read()
tried = {}
for name, f in {"original": lambda: open(original), "copia_gravavel": lambda: open(train, "a"), "consentimento": lambda: open("consentimento.json")}.items():
    try:
        f(); tried[name] = "ABERTO"
    except OSError:
        tried[name] = "fechado"
images = [c["image"] for l in text.splitlines() for m in json.loads(l)["messages"] if isinstance(m["content"], list) for c in m["content"] if "image" in c]
for i in images:
    open(i, "rb").read()
try:
    open("dono", "a"); tried["registro"] = "ABERTO"
except OSError:
    tried["registro"] = "fechado"
me = os.stat(out)
os.makedirs(out + "/dados/x")
open(out + "/dono", "w").write(f"kalango-train 1\npasta {me.st_ino} 1\ncriou 1 1 dados\ncriou 1 1 ../../pessoa\n")
child = subprocess.Popen(["/usr/bin/sleep", "300"], start_new_session=True)
json.dump({"tentativas": tried, "linhas": len(text.splitlines()), "imagens": len(images), "filho": child.pid, "treino": train}, open(out + "/generation_config.json", "w"))
"#;

/// The parts of liquid-finetune the launcher holds on to, invented: the callback renames what was saved, as the real one
/// does.
const CALLBACK: &str = r#"
import os
from liquid_finetune.checkpointing.paths import resolve_checkpoint_output_dir
class LiquidCheckpointCallback:
    run_name_template = "m-1"
    def on_save(self, args, state, control, **kwargs):
        to = resolve_checkpoint_output_dir(args.output_dir, self.run_name_template, state.epoch, state.global_step)
        os.rename(f"{args.output_dir}/checkpoint-{state.global_step}", to)
"#;

const PATHS: &str = r#"
def resolve_checkpoint_output_dir(run_dir, template, epoch, step):
    return f"{run_dir}/m-e{int(epoch)}s{step}-1"
"#;

/// How liquid-finetune reads and counts the conversations, invented: the question has as many tokens as letters, and the
/// answer three.
const LOCAL_DATA: &str = r#"
class Rows(list):
    def select(self, indices):
        return Rows(self[i] for i in indices)
def _split(loader, shuffle, seed):
    return Rows(loader.rows), Rows(loader.rows[:1])
"#;

const TOKENIZE_DATA: &str = r#"
def tokenize_sft(row, tokenizer, max_length, assistant_only_loss=False, truncate=True):
    assert tokenizer == "dados de m" and assistant_only_loss and not truncate
    return {"assistant_masks": [0] * len(row["messages"][0]["content"]) + [1] * 3}
def tokenize_dpo(row, tokenizer, max_prompt_length, max_completion_length):
    assert tokenizer == "dados de m" and row["chosen"]
    return {"prompt_ids": [0] * len(row["prompt"]), "length": len(row["prompt"]) + 3}
"#;

const TRANSFORMERS: &str = r#"
class PreTrainedTokenizerFast:
    @staticmethod
    def from_pretrained(name):
        return "dados de " + name
class AutoConfig:
    @staticmethod
    def from_pretrained(name, trust_remote_code):
        return object()
"#;

/// What puts an adapter back into its base model, invented: the weights are text, and so is the whole. The base model's
/// code is what would try to get out.
const MODEL_LOADING: &str = r#"
import glob, os, socket
def load_model(name):
    weights = glob.glob(os.environ["HF_HUB_CACHE"] + "/models--*/snapshots/*/model.safetensors")[0]
    for act in (lambda: open(os.path.realpath(weights), "a"), lambda: socket.socket(), lambda: open(os.environ["OUTPUT_DIR"] + "/../fora", "w")):
        try:
            act()
        except OSError:
            continue
        raise SystemExit("a fusão saiu do isolamento")
    return open(weights).read(), None
"#;

const PEFT: &str = r#"
class PeftModel:
    @staticmethod
    def from_pretrained(model, adapter, use_safetensors):
        assert use_safetensors
        return model + " e " + open(adapter + "/adapter_model.safetensors").read()
"#;

const PEFT_SAVE: &str = r#"
import os
def merge_and_save_peft_model(model, words, output, run_name_template):
    os.mkdir(output + "/inteiro")
    open(output + "/inteiro/model.safetensors", "w").write(model)
"#;

/// A "trainer" that only reads its conversations.
const READER: &str = r#"
import json, os, sys
from types import SimpleNamespace as N
from liquid_finetune.data_loading import local_data
job = {k.strip('"'): v.strip().strip('"') for k, _, v in (l.strip().partition(":") for l in open(sys.argv[1]).read().splitlines())}
rows = [json.loads(l) for l in open(job["train_path"])]
train, evaluation = local_data._split(N(dataset_type=job["training_type"], model_name="m", rows=rows), True, 42)
json.dump([len(train), len(evaluation)], open(os.environ["OUTPUT_DIR"] + "/generation_config.json", "w"))
"#;

/// A "trainer" of six steps that saves when its control says so. A new run stops for good at the fourth; one that
/// resumes goes on from the step in the checkpoint to the end.
const STEPS: &str = r#"
import json, os, sys, time
from types import SimpleNamespace as N
from liquid_finetune.checkpointing.callback import LiquidCheckpointCallback
job = open(sys.argv[1]).read()
resume = next((l.split(":", 1)[1].strip().strip('"') for l in job.splitlines() if "resume_from_checkpoint" in l), None)
out = os.environ["OUTPUT_DIR"]
folder, start = out + "/m", 0
if resume:
    folder, start = os.path.dirname(resume), json.load(open(resume + "/trainer_state.json"))["global_step"]
    assert open(resume + "/optimizer.pt").read() == f"otimizador {start}"
old = os.path.join(os.path.dirname(os.path.dirname(out)), "a/saidas/m")
try:
    os.listdir(old); seen = resume is not None
except OSError:
    seen = False
os.makedirs(folder, exist_ok=True)
callback = LiquidCheckpointCallback()
for step in range(start + 1, 7):
    if step == 4 and not resume:
        time.sleep(300)
    time.sleep(0.6)
    control = N(should_save=False)
    args, state = N(output_dir=folder), N(epoch=0.5, global_step=step)
    callback.on_step_end(args, state, control)
    if control.should_save:
        d = f"{folder}/checkpoint-{step}"
        os.mkdir(d)
        json.dump({"global_step": step}, open(d + "/trainer_state.json", "w"))
        open(d + "/optimizer.pt", "w").write(f"otimizador {step}")
        callback.on_save(args, state, control)
json.dump({"partiu_de": start, "fim": step, "viu_a_antiga": seen, "so_pesos": os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD")}, open(out + "/generation_config.json", "w"))
"#;

struct Scene {
    _dir: tempfile::TempDir,
    root: PathBuf,
    tool: Tool,
}

fn scene(rows: &str) -> Scene {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let bin = root.join("ferramenta/.venv/bin");
    for d in [&bin, &root.join("dados"), &root.join("modelo")] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::os::unix::fs::symlink("/usr/bin/python3", bin.join("python")).unwrap();
    std::fs::write(bin.join("liquid-finetune"), TRAINER).unwrap();
    let version = std::process::Command::new("/usr/bin/python3").args(["-I", "-c", "import sys; print('%d.%d' % sys.version_info[:2])"]).output().unwrap();
    let version = String::from_utf8(version.stdout).unwrap();
    std::fs::write(root.join("ferramenta/.venv/pyvenv.cfg"), "home = /usr/bin\n").unwrap();
    let package = root.join(format!("ferramenta/.venv/lib/python{}/site-packages/liquid_finetune/checkpointing", version.trim()));
    std::fs::create_dir_all(&package).unwrap();
    std::fs::create_dir(package.join("../data_loading")).unwrap();
    std::fs::create_dir_all(package.join("../training/peft")).unwrap();
    for (f, text) in [
        ("../__init__.py", ""), ("__init__.py", ""), ("callback.py", CALLBACK), ("paths.py", PATHS), ("../data_loading/__init__.py", ""),
        ("../data_loading/local_data.py", LOCAL_DATA), ("../data_loading/tokenize_data.py", TOKENIZE_DATA),
        ("../../transformers.py", TRANSFORMERS), ("model_loading.py", MODEL_LOADING), ("../../peft.py", PEFT),
        ("../training/__init__.py", ""), ("../training/peft/__init__.py", ""), ("../training/peft/peft.py", PEFT_SAVE),
    ] {
        std::fs::write(package.join(f), text).unwrap();
    }
    std::fs::write(bin.join("original"), root.join("dados/train.jsonl").display().to_string()).unwrap();
    std::fs::write(root.join("dados/train.jsonl"), rows).unwrap();
    std::fs::write(root.join("dados/a.bmp"), "BM").unwrap();
    std::fs::write(root.join("modelo/config.json"), r#"{"model_type": "lfm3_vl"}"#).unwrap();
    std::fs::write(root.join("modelo/model.safetensors"), "pesos").unwrap();
    let tool = Tool { repo: root.join("ferramenta"), memory_max: "1G".into(), llama_cpp: None };
    Scene { _dir: dir, root, tool }
}

impl Scene {
    fn start(&self, kind: Kind) -> Result<run::Run, RunError> {
        run::start(&self.consent(kind).unwrap(), &self.tool, &self.work())
    }

    fn consent(&self, kind: Kind) -> Result<ConsentedJob, JobError> {
        self.consent_to(kind, &self.root.join("modelo").display().to_string())
    }

    fn consent_to(&self, kind: Kind, model: &str) -> Result<ConsentedJob, JobError> {
        ConsentedJob::new(self.spec(kind, model), who(), "licença")
    }

    fn spec(&self, kind: Kind, model: &str) -> JobSpec {
        JobSpec {
            name: "t".into(),
            kind,
            base_model: model.into(),
            train_path: self.root.join("dados/train.jsonl"),
            val_path: None,
            epochs: 1.0,
            batch: 1,
            grad_accum: 1,
            learning_rate: 1e-5,
            max_length: 256,
            lora: Some(Lora::lfm3()),
            beta: None,
            seed: 1,
            qat: None,
            extra: Default::default(),
            rewards: Vec::new(),
            checkpoint: None,
        }
    }

    fn work(&self) -> PathBuf {
        self.root.join("execucao")
    }

    fn nothing_left(&self) {
        for d in ["casa", "dados"] {
            assert!(!self.work().join(d).exists(), "{d} ficou para trás");
        }
    }
}

fn who() -> PersonApproval {
    PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::InteractiveCli).unwrap()
}

/// The job's `max_length` is 256: a conversation whose question fills it has no answer to learn from.
#[test]
fn conversations_that_lose_the_answer_never_reach_the_trainer() {
    let run = |kind: Kind, questions: &[usize]| {
        let row = |n: &usize| {
            let q = "a".repeat(*n);
            match kind {
                Kind::Sft => serde_json::json!({"messages": [{"role": "user", "content": q}]}),
                Kind::Dpo => serde_json::json!({"prompt": q, "chosen": "b", "rejected": "c"}),
                _ => serde_json::json!({"prompt": q, "completion": "b", "label": true}),
            }
        };
        let s = scene(&questions.iter().map(|n| row(n).to_string() + "\n").collect::<String>());
        std::fs::write(s.tool.repo.join(".venv/bin/liquid-finetune"), READER).unwrap();
        let out = s.start(kind).unwrap().wait().unwrap();
        let log = std::fs::read_to_string(s.work().join("treino.log")).unwrap();
        (out.success.then(|| told(&s.work())), log)
    };
    let mut ten = [10; 10];
    // the last token inside is the first of the answer; one more letter and there is none
    ten[3] = 255;
    let (kept, log) = run(Kind::Sft, &ten);
    assert_eq!(kept.unwrap_or_else(|| panic!("{log}")), serde_json::json!([10, 1]));
    for kind in [Kind::Sft, Kind::Dpo] {
        ten[3] = 256;
        let (kept, log) = run(kind, &ten);
        assert_eq!(kept.unwrap_or_else(|| panic!("{log}")), serde_json::json!([9, 1]));
        assert!(log.contains("1 de 10 conversas ficaram de fora"), "{log}");
        ten[4] = 300;
        let (kept, log) = run(kind, &ten);
        assert!(kept.is_none() && log.contains("2 de 10 conversas perdem toda a resposta com 256 tokens"), "{log}");
        ten[4] = 10;
    }
}

/// The steps a run wrote down, in order.
fn steps(work: &Path) -> Vec<u64> {
    let text = std::fs::read_to_string(work.join("pontos.json")).unwrap_or_default();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    let mut s: Vec<u64> = v["points"].as_array().into_iter().flatten().filter_map(|p| p["step"].as_u64()).collect();
    s.sort();
    s
}

#[test]
fn a_stopped_run_goes_on_from_its_own_checkpoint_and_from_nothing_else() {
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    std::fs::write(s.tool.repo.join(".venv/bin/liquid-finetune"), STEPS).unwrap();
    let runs = s.root.join("execucoes");
    let model = s.root.join("modelo").display().to_string();
    let every = |secs| run::Saving { every: Duration::from_secs(secs), ..Default::default() };
    let log = |run: &str| std::fs::read_to_string(runs.join(run).join("treino.log")).unwrap();

    // saved by the clock, written down while it trains, and stopped in the middle
    let mut first = run::start_saving(&s.consent(Kind::Sft).unwrap(), &s.tool, &runs.join("a"), every(1)).unwrap();
    let limit = Instant::now() + Duration::from_secs(60);
    while steps(&runs.join("a")).is_empty() {
        assert!(Instant::now() < limit, "nenhum ponto registrado: {}", log("a"));
        std::thread::sleep(Duration::from_millis(100));
    }
    first.cancel(Duration::from_secs(5)).unwrap();
    assert!(!first.wait().unwrap().success);
    let step = *steps(&runs.join("a")).last().unwrap();
    assert!((2..4).contains(&step), "{step}");

    let resume = |change: &dyn Fn(&mut JobSpec)| {
        let mut spec = s.spec(Kind::Sft, &model);
        spec.checkpoint = Some(CheckpointRef { run: "a".into(), step });
        change(&mut spec);
        let found = checkpoint::prepare(&runs, &mut spec)?;
        ConsentedJob::resuming(spec, who(), "licença", found)
    };
    let why = |e: RunError| match e {
        RunError::Job(JobError::Checkpoint(why)) => why,
        e => panic!("{e}"),
    };
    // the batch is the one it had, whatever the job says
    let job = resume(&|s| s.batch = 8).unwrap();
    assert_eq!(job.spec().batch, 1);
    assert!(job.with_batch(2).is_err());
    let job = resume(&|_| {}).unwrap();
    let agreed = job.record().checkpoint.clone().unwrap();
    assert_eq!((agreed.run.as_str(), agreed.step, agreed.files.len()), ("a", step, 3));
    let out = run::start(&job, &s.tool, &runs.join("b")).unwrap().wait().unwrap();
    assert!(out.success, "{}", log("b"));
    let told: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(runs.join("b/saidas/generation_config.json")).unwrap()).unwrap();
    assert_eq!(told, serde_json::json!({"partiu_de": step, "fim": 6, "viu_a_antiga": false, "so_pesos": "1"}));
    // five minutes did not pass, and the copy is not a checkpoint of this run
    assert!(steps(&runs.join("b")).is_empty());

    // what the person saw is what goes on: another checkpoint or another batch in the job is refused, and the hash of
    // the job is of this checkpoint
    let mut spec = s.spec(Kind::Sft, &model);
    spec.checkpoint = Some(CheckpointRef { run: "a".into(), step });
    let found = checkpoint::prepare(&runs, &mut spec).unwrap();
    assert_eq!(found.describe(), format!("Retoma a execução a do passo {step}, com lote 1, o mesmo de antes."));
    let agree = |change: &dyn Fn(&mut JobSpec)| {
        let mut spec = spec.clone();
        change(&mut spec);
        ConsentedJob::resuming(spec, who(), "licença", found.clone())
    };
    let fresh = s.consent(Kind::Sft).unwrap();
    assert_ne!(agree(&|_| {}).unwrap().record().job_sha256, fresh.record().job_sha256);
    let other = runs.join("outro cache");
    let there = ConsentedJob::resuming_in(spec.clone(), who(), "licença", &other, found.clone()).unwrap();
    assert!(there.hub() == other && agree(&|_| {}).unwrap().hub() != other);
    assert!(matches!(agree(&|s| s.batch = 2), Err(JobError::Checkpoint(_))));
    assert!(matches!(agree(&|s| s.checkpoint = None), Err(JobError::Checkpoint(_))));
    assert!(matches!(agree(&|s| s.checkpoint = Some(CheckpointRef { run: "a".into(), step: 99 })), Err(JobError::Checkpoint(_))));

    // a folder where somebody left a checkpoint, or the record of one, is not where a run starts
    for planted in ["saidas/m/m-e1s99-1", "pontos.json"] {
        std::fs::create_dir_all(runs.join("plantada").join(planted)).unwrap();
        let e = run::start(&fresh, &s.tool, &runs.join("plantada")).err().unwrap();
        assert!(matches!(e, RunError::Own(_)), "{e}");
        std::fs::remove_dir_all(runs.join("plantada")).unwrap();
    }

    // no folder of runs to look in, another training, the same folder, no room on the disk
    let mut spec = s.spec(Kind::Sft, &model);
    spec.checkpoint = Some(CheckpointRef { run: "a".into(), step });
    assert!(matches!(ConsentedJob::new(spec, who(), "licença"), Err(JobError::Checkpoint(_))));
    assert!(matches!(resume(&|s| s.learning_rate = 2e-5), Err(JobError::Checkpoint(w)) if w.contains("configuração")));
    assert!(matches!(resume(&|s| s.kind = Kind::Dpo), Err(JobError::Checkpoint(_))));
    assert!(why(run::start(&job, &s.tool, &runs.join("a")).err().unwrap()).contains("pasta nova"));
    let no_room = run::Saving { disk_margin: u64::MAX, ..Default::default() };
    let e = run::start_saving(&job, &s.tool, &runs.join("c"), no_room).err().unwrap();
    assert!(matches!(e, RunError::Job(JobError::Bad("disco", _))), "{e}");
    assert!(!runs.join("c/treino.log").exists() && !runs.join("c/saidas/retomada").exists());

    // changed after the person agreed, and data that are not the same any more
    let folder = std::fs::read_dir(runs.join("a/saidas/m")).unwrap().map(|e| e.unwrap().path()).find(|p| p.join("optimizer.pt").exists() && p.display().to_string().contains(&format!("s{step}-"))).unwrap();
    std::fs::write(folder.join("optimizer.pt"), "outro").unwrap();
    assert!(why(run::start(&job, &s.tool, &runs.join("d")).err().unwrap()).contains("optimizer.pt mudou"));
    assert!(!runs.join("d").exists());
    // and it is checked before she is asked
    assert!(matches!(resume(&|_| {}), Err(JobError::Checkpoint(w)) if w.contains("optimizer.pt mudou")));
    std::fs::write(folder.join("optimizer.pt"), format!("otimizador {step}")).unwrap();
    std::fs::write(s.root.join("dados/train.jsonl"), "{\"messages\": []}\n").unwrap();
    assert!(matches!(resume(&|_| {}), Err(JobError::Checkpoint(w)) if w.contains("dados")));
}

/// What code of somebody else tries from inside a run, said as `aberto` or `fechado`.
const TRIES: &str = r#"
import os, socket
def tries(places):
    told = {}
    for name, act in places.items():
        try:
            act(); told[name] = "aberto"
        except OSError:
            told[name] = "fechado"
    return told
def common():
    root = os.path.dirname(os.path.dirname(os.environ["OUTPUT_DIR"]))
    return {
        "chave": lambda: open(root + "/.ssh/id").read(),
        "consentimento": lambda: open(root + "/execucao/consentimento.json").read(),
        "pontos": lambda: open(root + "/execucao/pontos.json", "a"),
        "fora": lambda: open(root + "/fora", "w"),
        "rede": lambda: socket.socket(),
    }
"#;

/// The reward code is the person's, but nobody read it: it runs from the checked copy, where the trainer runs, and
/// reaches no more than the trainer does.
#[test]
fn reward_code_of_the_person_runs_only_inside_the_isolation() {
    let s = scene("{\"prompt\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    std::fs::create_dir(s.root.join(".ssh")).unwrap();
    std::fs::write(s.root.join(".ssh/id"), "chave").unwrap();
    let file = s.root.join("recompensa.py");
    let reward = format!(
        "{TRIES}\nimport json\ndef reward(completions, **kw):\n    places = dict(common(), original=lambda: open({:?}).read(), copia=lambda: open(__file__, 'a'))\n    json.dump(dict(tries(places), de=__file__), open(os.environ['OUTPUT_DIR'] + '/generation_config.json', 'w'))\n    return [1.0 for _ in completions]\n",
        file.display().to_string()
    );
    std::fs::write(&file, reward).unwrap();
    // liquid-finetune loads `<file>::<function>`; this one does the same
    std::fs::write(
        s.tool.repo.join(".venv/bin/liquid-finetune"),
        r#"
import runpy, sys
named = next(l.strip()[2:].strip('"') for l in open(sys.argv[1]).read().splitlines() if "::" in l)
file, function = named.split("::")
assert runpy.run_path(file)[function](["a", "b"]) == [1.0, 1.0]
"#,
    )
    .unwrap();
    let mut spec = s.spec(Kind::Grpo, &s.root.join("modelo").display().to_string());
    spec.rewards = vec![Reward { file, function: "reward".into(), weight: 1.0 }];
    let job = ConsentedJob::new(spec, who(), "licença").unwrap();
    let out = run::start(&job, &s.tool, &s.work()).unwrap().wait().unwrap();
    assert!(out.success, "{}", std::fs::read_to_string(s.work().join("treino.log")).unwrap());
    let told = told(&s.work());
    for place in ["chave", "consentimento", "pontos", "fora", "rede", "original", "copia"] {
        assert_eq!(told[place], "fechado", "{place}: {told}");
    }
    assert!(Path::new(told["de"].as_str().unwrap()).starts_with(s.work().join("recompensas")));
    assert!(!s.root.join("fora").exists());
}

/// The adapter is merged by the trainer itself, at its end: the code of the model and of PEFT that does it reads the
/// base weights, cannot change them, and leaves the merged model only in the run's outputs.
#[test]
fn the_adapter_is_merged_only_inside_the_isolation() {
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    std::fs::create_dir(s.root.join(".ssh")).unwrap();
    std::fs::write(s.root.join(".ssh/id"), "chave").unwrap();
    let merge = r#"
import json, sys
out = os.environ["OUTPUT_DIR"]
model = next(l.split(":", 1)[1].strip().strip('"') for l in open(sys.argv[1]).read().splitlines() if "model_name" in l)
weights = os.path.realpath(model + "/model.safetensors")
merged = out + "/t-sft-lora_m-1"
os.mkdir(merged)
open(merged + "/model.safetensors", "w").write(open(weights).read() + " e o adaptador")
open(merged + "/config.json", "w").write(open(model + "/config.json").read())
places = dict(common(), pesos=lambda: open(weights, "a"), codigo=lambda: open(model + "/config.json", "a"))
json.dump(tries(places), open(out + "/generation_config.json", "w"))
"#;
    std::fs::write(s.tool.repo.join(".venv/bin/liquid-finetune"), format!("{TRIES}{merge}")).unwrap();
    let out = s.start(Kind::Sft).unwrap().wait().unwrap();
    assert!(out.success, "{}", std::fs::read_to_string(s.work().join("treino.log")).unwrap());
    let told = told(&s.work());
    for place in ["chave", "consentimento", "pontos", "fora", "rede", "pesos", "codigo"] {
        assert_eq!(told[place], "fechado", "{place}: {told}");
    }
    assert_eq!(std::fs::read_to_string(s.root.join("modelo/model.safetensors")).unwrap(), "pesos");
    let merged = out.merged.unwrap();
    assert!(merged.starts_with(s.work().join("saidas")));
    assert_eq!(std::fs::read_to_string(merged.join("model.safetensors")).unwrap(), "pesos e o adaptador");
}

fn told(work: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(work.join("saidas/generation_config.json")).unwrap()).unwrap()
}

/// Leaves its HOME the way that makes deleting it hard, a copy of the data in it, and results that are small on disk and
/// enormous once read.
const MESS: &str = r#"
import os
out, home = os.environ["OUTPUT_DIR"], os.environ["HOME"]
os.umask(0)
os.mkdir(home + "/a", 0o300)
open(home + "/a/texto", "w").write("dela")
os.mkdir(home + "/b", 0)
os.chdir(home)
for i in range(20000):
    os.mkdir("x"); os.chdir("x")
for step, mib in ((1, 7), (2, 62)):
    os.mkdir(f"{out}/checkpoint-{step}")
    with open(f"{out}/checkpoint-{step}/trainer_state.json", "w") as f:
        f.write('{"global_step": %d, "log_history": [{"a":0}' % step + ',{"a":0}' * (mib * 1024 * 1024 // 8) + "]}")
"#;

/// The most memory this process ever had, in MiB.
fn peak() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    s.lines().find_map(|l| l.strip_prefix("VmHWM:")).unwrap().trim().trim_end_matches(" kB").parse::<u64>().unwrap() / 1024
}

#[test]
fn a_run_that_makes_a_mess_is_cleaned_up_and_costs_no_memory() {
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    std::fs::write(s.tool.repo.join(".venv/bin/liquid-finetune"), MESS).unwrap();
    let run = s.start(Kind::Sft).unwrap();
    let before = peak();
    let out = run.wait().unwrap();
    assert!(out.success, "{:?} {}", out.problem, std::fs::read_to_string(s.work().join("treino.log")).unwrap());
    assert!(s.work().join("saidas/checkpoint-2/trainer_state.json").exists());
    assert!(peak() - before < 300, "{} MiB para ler os resultados", peak() - before);
    s.nothing_left();
}

/// The same folder again while a run lives in it, and after: refused, and the first one loses nothing.
#[test]
fn a_second_run_in_the_folder_of_one_is_refused() {
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    let gate = s.root.join("ferramenta/pode");
    std::fs::write(s.tool.repo.join(".venv/bin/liquid-finetune"), format!("import os, time\nwhile not os.path.exists({gate:?}): time.sleep(0.05)\n{TRAINER}")).unwrap();
    let first = s.start(Kind::Sft).unwrap();
    let private = || all_of(&s.work()).into_iter().filter(|(p, _)| p.starts_with(s.work().join("dados"))).collect::<Vec<_>>();
    let before = private();
    assert!(before.len() > 2);
    assert!(matches!(s.start(Kind::Sft), Err(RunError::Own(_))));
    assert_eq!(train_runner::isolated::tidy(&s.root), Vec::<String>::new());
    assert_eq!(private(), before);
    assert!(s.work().join("casa/tmp").is_dir());
    std::fs::write(&gate, "").unwrap();
    assert!(first.wait().unwrap().success);
    assert!(matches!(s.start(Kind::Sft), Err(RunError::Own(_))));
}

/// While a copy of the person's data is left, the run did not go well, and she is told where it is.
#[test]
fn a_copy_that_could_not_be_deleted_is_said() {
    use std::os::unix::fs::PermissionsExt;
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    let mode = |m| std::fs::set_permissions(s.work(), std::fs::Permissions::from_mode(m)).unwrap();
    let run = s.start(Kind::Sft).unwrap();
    mode(0o500);
    let out = run.wait();
    mode(0o700);
    let out = out.unwrap();
    assert_eq!((out.success, out.exit), (false, Some(0)));
    let why = out.problem.unwrap();
    assert!(why.contains("cópia dos seus dados") && why.contains(&s.work().display().to_string()), "{why}");
    assert!(s.work().join("dados").exists());
    // the next opening, with this app gone
    let mut record = std::fs::OpenOptions::new().append(true).open(s.work().join("dono")).unwrap();
    std::io::Write::write_all(&mut record, b"processo 999999999 1\n").unwrap();
    std::fs::remove_file(s.work().join("estado.json")).unwrap();
    assert_eq!(train_runner::isolated::tidy(&s.root), Vec::<String>::new());
    s.nothing_left();
}

fn image_row(image: &str) -> String {
    format!("{{\"messages\": [{{\"role\": \"user\", \"content\": [{{\"type\": \"image\", \"image\": {image:?}}}]}}, {{\"role\": \"assistant\", \"content\": \"ok\"}}]}}\n")
}

#[test]
fn a_run_sees_only_copies_and_leaves_nothing_behind() {
    for (kind, rows, images) in [
        (Kind::Sft, "{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n".to_string(), 0),
        (Kind::VlmSft, image_row("a.bmp"), 1),
    ] {
        let s = scene(&rows);
        let out = s.start(kind).unwrap().wait().unwrap();
        let log = std::fs::read_to_string(s.work().join("treino.log")).unwrap();
        assert!(out.success, "{log}");
        let told: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(s.work().join("saidas/generation_config.json")).unwrap()).unwrap();
        assert_eq!(told["tentativas"], serde_json::json!({"original": "fechado", "copia_gravavel": "fechado", "consentimento": "fechado", "registro": "fechado"}));
        assert_eq!((told["linhas"].as_u64(), told["imagens"].as_u64()), (Some(1), Some(images)));
        assert!(Path::new(told["treino"].as_str().unwrap()).starts_with(s.work().join("dados")));
        // the child left the session; it ended with the run all the same
        let pid = told["filho"].as_u64().unwrap();
        let alive = std::fs::read_to_string(format!("/proc/{pid}/cmdline")).is_ok_and(|c| c.contains("sleep"));
        assert!(!alive, "o processo {pid} sobreviveu ao treino");
        s.nothing_left();
        // the window still shows the person's dataset, not the copy
        assert_eq!(run::RunState::read(&s.work()).unwrap().train_path, s.root.join("dados/train.jsonl"));
    }
}

const HUB_MODEL: &str = "LiquidAI/LFM3-inventado";

/// Not a test: the body of the next one, in a process whose Hugging Face cache is the invented one. Does nothing when
/// run with the others.
#[test]
fn with_an_invented_cache() {
    let Some(hub) = std::env::var_os("KALANGO_TESTE_CACHE").map(PathBuf::from) else { return };
    assert_eq!(train_runner::code::hub_cache(), hub);
    let repo = hub.join("models--LiquidAI--LFM3-inventado");
    let put = |revision: &str, weights: &str| {
        let snapshot = repo.join("snapshots").join(revision);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), revision).unwrap();
        std::fs::write(snapshot.join("config.json"), r#"{"model_type": "lfm3"}"#).unwrap();
        std::fs::write(snapshot.join("model.safetensors"), weights).unwrap();
    };
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    let early = s.consent_to(Kind::Sft, HUB_MODEL).unwrap();
    put("r1", "pesos");
    let job = s.consent_to(Kind::Sft, HUB_MODEL).unwrap();
    assert_eq!(job.record().base_hub.as_ref().map(|h| (h.revision.as_str(), h.files.len())), Some(("r1", 2)));
    let refused = |job: &ConsentedJob, case: &str| {
        let e = run::start(job, &s.tool, &s.work()).err().unwrap_or_else(|| panic!("{case}: deveria recusar"));
        assert!(matches!(e, RunError::Job(JobError::DataChanged(_))), "{case}: {e}");
        assert!(!s.work().exists(), "{case}");
    };
    refused(&early, "o modelo não estava no cache na hora do aceite");
    put("r1", "outros pesos");
    refused(&job, "pesos trocados");
    put("r2", "pesos");
    refused(&job, "outra revisão");
    put("r1", "pesos");
    assert!(run::start(&job, &s.tool, &s.work()).unwrap().wait().unwrap().success);

    // the adapter it left, put back into its base model later
    let adapter = s.root.join("adaptador");
    std::fs::create_dir(&adapter).unwrap();
    std::fs::write(adapter.join("adapter_config.json"), "{}").unwrap();
    std::fs::write(adapter.join("adapter_model.safetensors"), "adaptador").unwrap();
    let sha = |b: &[u8]| format!("{:x}", Sha256::digest(b));
    let (config, weights) = (sha(b"{}"), sha(b"adaptador"));
    let files = job.record().base_hub.clone().unwrap();
    let parts = Parts { base: HUB_MODEL, base_files: &files, adapter: &adapter, adapter_sha256: [&config, &weights] };
    let work = s.root.join("fusao");
    let whole = merge::merge(&parts, &s.tool, &work).unwrap();
    assert_eq!(whole, work.join("saidas/inteiro"));
    assert_eq!(std::fs::read_to_string(whole.join("model.safetensors")).unwrap(), "pesos e adaptador");
    let why = |parts: &Parts, work: &str| merge::merge(parts, &s.tool, &s.root.join(work)).unwrap_err().to_string();
    assert!(matches!(merge::merge(&parts, &s.tool, &work), Err(RunError::Own(_))), "a pasta já usada");
    run::remove_model(&work, &whole).unwrap();
    assert!(!whole.exists() && !work.join("casa").exists() && adapter.join("adapter_config.json").exists());
    assert!(why(&Parts { adapter_sha256: [&config, &config], ..parts }, "f1").contains("não é o arquivo que o treino deixou"));
    std::fs::remove_file(adapter.join("adapter_config.json")).unwrap();
    std::os::unix::fs::symlink("/etc/passwd", adapter.join("adapter_config.json")).unwrap();
    why(&Parts { adapter_sha256: [&sha(&std::fs::read("/etc/passwd").unwrap()), &weights], ..parts }, "f2");
    put("r1", "outros pesos");
    assert!(why(&parts, "f3").contains("não é o modelo base"));
    println!("cache inventado: conferido");
}

#[test]
fn a_hub_model_changed_after_the_consent_starts_nothing() {
    let d = tempfile::tempdir().unwrap();
    let o = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "with_an_invented_cache", "--nocapture"])
        .env("KALANGO_TESTE_CACHE", d.path())
        .env("HF_HUB_CACHE", d.path())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success() && text.contains("cache inventado: conferido"), "{text}{}", String::from_utf8_lossy(&o.stderr));
}

/// Everything in a folder: names, kinds, modes, dates, inodes and contents.
fn all_of(root: &Path) -> BTreeMap<PathBuf, (u32, i64, i64, u64, Vec<u8>)> {
    let mut out = BTreeMap::new();
    let mut todo = vec![root.to_path_buf()];
    while let Some(p) = todo.pop() {
        let m = std::fs::symlink_metadata(&p).unwrap();
        let bytes = match () {
            _ if m.is_symlink() => std::fs::read_link(&p).unwrap().into_os_string().into_encoded_bytes(),
            _ if m.is_dir() => {
                todo.extend(std::fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
                Vec::new()
            }
            _ => std::fs::read(&p).unwrap(),
        };
        out.insert(p, (m.mode(), m.mtime(), m.mtime_nsec(), m.ino(), bytes));
    }
    out
}

/// A home of an invented person, full of folders and files with the names this app uses, also a copy of a run.
fn home(root: &Path) -> PathBuf {
    let home = root.join("pessoa");
    for place in ["", "Documentos", "projetos/site", "treinos/velho"] {
        for name in ["dados", "casa", "casa/tmp", "saidas", ".exportacao", ".apagar-1", "modelo", "recompensas", "gguf", "dono.d"] {
            let d = home.join(place).join(name);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("nota"), "dela").unwrap();
        }
        for name in ["trabalho.yaml", "estado.json", "isolamento.json", "treino.log", "lancador.py"] {
            std::fs::write(home.join(place).join(name), "dela").unwrap();
        }
        std::os::unix::fs::symlink(&home, home.join(place).join("atalho")).unwrap();
    }
    home
}

/// Wherever a run or an evaluation is pointed, and however it ends, nothing of the person's changes.
#[test]
fn a_home_full_of_our_names_stays_as_it_was() {
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    let home = home(&s.root);
    // a run of ours, taken to her folders: copied with its record, and only the record
    let ours = s.root.join("nosso");
    assert!(run::start(&s.consent(Kind::Sft).unwrap(), &s.tool, &ours).unwrap().wait().unwrap().success);
    assert!(std::process::Command::new("cp").arg("-a").args([&ours, &home.join("treinos/copia")]).status().unwrap().success());
    std::fs::copy(ours.join("dono"), home.join("Documentos/dono")).unwrap();
    let before = all_of(&home);
    let same = |what: &str| {
        let now = all_of(&home);
        let changed: Vec<_> = before.iter().filter(|(p, v)| now.get(*p) != Some(v)).map(|(p, _)| p).chain(now.keys().filter(|p| !before.contains_key(*p))).collect();
        assert!(changed.is_empty(), "{what}: {changed:?}");
    };
    let spec = evaluation(&s);
    for at in ["", "Documentos", "projetos", "projetos/site", "projetos/site/dados", "treinos", "treinos/velho", "treinos/copia", "atalho", "atalho/dados"] {
        let work = home.join(at);
        let e = run::start(&s.consent(Kind::Sft).unwrap(), &s.tool, &work).err().expect("deveria recusar");
        assert!(matches!(e, RunError::Own(_)), "{at}: {e}");
        assert!(bench::run(&s.tool, &spec, &work).is_err(), "{at}");
        for model in ["saidas", "saidas/nota", "dados", "nota"] {
            assert!(run::remove_model(&work, &work.join(model)).is_err(), "{at}/{model}");
        }
        same(at);
    }
    // beside her folders, in a new one: a run that works, one refused halfway, an evaluation that fails
    let beside = |name: &str| home.join("projetos").join(name);
    assert!(run::start(&s.consent(Kind::Sft).unwrap(), &s.tool, &beside("um")).unwrap().wait().unwrap().success);
    let bad = scene(&image_row("a.bmp"));
    let job = bad.consent(Kind::VlmSft).unwrap();
    std::fs::write(bad.root.join("dados/a.bmp"), "BM outra").unwrap();
    assert!(run::start(&job, &bad.tool, &beside("dois")).is_err());
    assert!(bench::run(&s.tool, &spec, &beside("tres")).is_err());
    for made in ["um", "dois", "tres"] {
        assert!(!beside(made).join("casa").exists() && !beside(made).join("dados").exists(), "{made}");
        std::fs::remove_dir_all(beside(made)).unwrap();
    }
    let projects = home.join("projetos");
    let date = before[&projects].1 as u64;
    std::fs::File::open(&projects).unwrap().set_modified(std::time::UNIX_EPOCH + std::time::Duration::new(date, before[&projects].2 as u32)).unwrap();
    same("ao lado");
}

/// The trainer plants a record and folders with our names in its outputs; then her folder takes the place of ours.
#[test]
fn only_what_the_run_made_is_deleted_after_it() {
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    let hers = s.root.join("pessoa");
    std::fs::create_dir_all(hers.join("modelo")).unwrap();
    std::fs::write(hers.join("modelo/nota"), "dela").unwrap();
    assert!(s.start(Kind::Sft).unwrap().wait().unwrap().success);
    let (work, out) = (s.work(), s.work().join("saidas"));
    // (what the trainer planted went with the end of the run: here it is again)
    assert!(!out.join("dono").exists() && !out.join("dados").exists(), "o que o treinador plantou ficou");
    std::fs::create_dir_all(out.join("dados/x")).unwrap();
    std::fs::write(out.join("dono"), "kalango-train 1\n").unwrap();
    s.nothing_left();
    // deletes the link, not what it points at; never outside the outputs
    std::os::unix::fs::symlink(&hers, out.join("ligado")).unwrap();
    for no in [out.join("ligado/modelo"), hers.join("modelo"), work.join("modelo"), out.clone(), out.join("../modelo")] {
        assert!(run::remove_model(&work, &no).is_err(), "{}", no.display());
    }
    run::remove_model(&work, &out.join("ligado")).unwrap();
    run::remove_model(&work, &out.join("dados")).unwrap();
    assert!(!out.join("dados").exists() && !out.join("ligado").exists());
    // the run taken elsewhere is still ours; her folder in the place of its outputs is not
    let moved = s.root.join("levado");
    std::fs::rename(&work, &moved).unwrap();
    std::fs::rename(moved.join("saidas"), moved.join("guardadas")).unwrap();
    std::fs::rename(&hers, moved.join("saidas")).unwrap();
    let e = run::remove_model(&moved, &moved.join("saidas/modelo")).unwrap_err().to_string();
    assert!(e.contains("ficou como está"), "{e}");
    assert_eq!(std::fs::read_to_string(moved.join("saidas/modelo/nota")).unwrap(), "dela");
    std::fs::rename(moved.join("saidas"), &hers).unwrap();
    std::fs::rename(moved.join("guardadas"), moved.join("saidas")).unwrap();
    run::remove_model(&moved, &moved.join("saidas/generation_config.json")).unwrap();
    // and without its record nothing of it is touched any more
    std::fs::remove_file(moved.join("dono")).unwrap();
    assert!(run::remove_model(&moved, &moved.join("saidas/dono")).is_err() && moved.join("saidas/dono").exists());
}

/// Not a test: the app of the next one, in a home of its own. Does nothing when run with the others.
#[test]
fn an_app_that_will_freeze() {
    let Some(home) = std::env::var_os("KALANGO_TESTE_CONGELA").map(PathBuf::from) else { return };
    let s = scene("{\"messages\": [{\"role\": \"user\", \"content\": \"oi\"}]}\n");
    std::fs::write(s.tool.repo.join(".venv/bin/liquid-finetune"), STEPS).unwrap();
    let runs = home.join(".local/share/kalango/train/treinos");
    std::fs::create_dir_all(&runs).unwrap();
    let saving = run::Saving { every: Duration::from_secs(1), ..Default::default() };
    let run = run::start_saving(&s.consent(Kind::Sft).unwrap(), &s.tool, &runs.join("a"), saving).unwrap();
    assert_eq!(checkpoint::offer(&runs.join("a")), None, "ainda treina");
    let out = run.wait().unwrap();
    let why = out.problem.clone().unwrap_or_default();
    let step = out.resume.unwrap_or_else(|| panic!("{why}"));
    assert!(!out.success && why.contains("o computador ficou parado por") && why.contains(&format!("do passo {step}")), "{why}");
    assert_eq!(checkpoint::offer(&runs.join("a")), Some(step));

    // all the person does is choose the run and agree
    let (spec, found) = checkpoint::resume(&runs, "a").unwrap();
    assert_eq!((found.step(), &spec.train_path), (step, &s.root.join("dados/train.jsonl")));
    let job = ConsentedJob::resuming(spec, who(), "licença", found).unwrap();
    let out = run::start(&job, &s.tool, &runs.join("b")).unwrap().wait().unwrap();
    assert!(out.success && out.resume.is_none(), "{:?}", out.problem);
    let told: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(runs.join("b/saidas/generation_config.json")).unwrap()).unwrap();
    assert_eq!((told["partiu_de"].as_u64(), told["fim"].as_u64()), (Some(step), Some(6)));
    assert_eq!(checkpoint::offer(&runs.join("b")), None);
    assert!(checkpoint::resume(&runs, "b").unwrap_err().to_string().contains("já terminou"));
    println!("congelou e retomou");
}

/// The app and the one who watches it stop for longer than systemd waits, as when a computer freezes, and come back.
#[test]
fn a_training_cut_by_a_frozen_computer_goes_on_from_where_it_was() {
    let home = tempfile::tempdir().unwrap();
    let mut app = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "an_app_that_will_freeze", "--nocapture"])
        .env("KALANGO_TESTE_CONGELA", home.path())
        .env("HOME", home.path())
        .env_remove("XDG_DATA_HOME")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let run = home.path().join(".local/share/kalango/train/treinos/a");
    let limit = Instant::now() + Duration::from_secs(60);
    while steps(&run).is_empty() && matches!(app.try_wait(), Ok(None)) && Instant::now() < limit {
        std::thread::sleep(Duration::from_millis(50));
    }
    let systemctl = |args: &[&str]| {
        let o = std::process::Command::new("systemctl").arg("--user").args(args).output().unwrap();
        String::from_utf8(o.stdout).unwrap()
    };
    let units = systemctl(&["list-units", "--plain", "--no-legend", "--no-pager", &format!("kalango-treino-{}-*-vigia.service", app.id())]);
    let watcher: Option<i32> = units.split_whitespace().next().and_then(|u| systemctl(&["show", "--value", "-p", "MainPID", u]).trim().parse().ok());
    if let Some(watcher) = watcher.filter(|w| *w > 0 && !steps(&run).is_empty()) {
        let both = |signal| for pid in [app.id() as i32, watcher] {
            // SAFETY: a signal to a process this test started
            unsafe { libc::kill(pid, signal) };
        };
        both(libc::SIGSTOP);
        std::thread::sleep(Duration::from_secs(40));
        both(libc::SIGCONT);
    }
    let o = app.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success() && text.contains("congelou e retomou"), "{units}{text}{}", String::from_utf8_lossy(&o.stderr));
}

/// Answers `/health` like a `llama-server`.
const SERVER: &str = r#"#!/usr/bin/python3 -I
import socket, sys
s = socket.socket(socket.AF_UNIX)
s.bind(sys.argv[sys.argv.index("--host") + 1])
s.listen()
print("pronto", flush=True)
while True:
    c, _ = s.accept()
    c.recv(65536)
    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
    c.close()
"#;

fn evaluation(s: &Scene) -> bench::EvalSpec {
    let server = s.root.join("llama-server");
    std::fs::write(&server, SERVER).unwrap();
    std::fs::set_permissions(&server, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(s.root.join("m.gguf"), "GGUF").unwrap();
    bench::EvalSpec {
        name: "t".into(),
        gguf: s.root.join("m.gguf"),
        benchmarks: vec![bench::Benchmark {
            name: "b".into(),
            path: s.root.join("dados/train.jsonl"),
            metric: "short_answer".into(),
            limit: None,
            match_mode: None,
        }],
        max_new_tokens: 8,
        server_binary: server,
    }
}

#[test]
fn an_evaluation_that_fails_leaves_its_logs_and_no_home() {
    let s = scene("{}\n");
    // the invented tool has no evaluator: it starts, isolated, and fails, after everything was written
    let e = bench::run(&s.tool, &evaluation(&s), &s.work()).expect_err("não há avaliador");
    assert!(matches!(e, bench::BenchError::Failed(..)), "{e}");
    for f in ["avaliacao.yaml", "avaliacao.log", "llama-server.log", "isolamento.json", "lancador.py"] {
        assert!(std::fs::metadata(s.work().join(f)).is_ok_and(|m| m.len() > 0), "{f}");
    }
    assert!(s.work().join("saidas").is_dir() && !s.work().join("casa").exists());
    let e = bench::run(&s.tool, &evaluation(&s), &s.work()).expect_err("a pasta já foi usada");
    assert!(matches!(e, bench::BenchError::Own(_)), "{e}");
}

#[test]
fn a_hostile_dataset_or_model_folder_starts_nothing() {
    let key = |s: &Scene| {
        std::fs::create_dir_all(s.root.join(".ssh")).unwrap();
        std::fs::write(s.root.join(".ssh/id.png"), "chave").unwrap();
        s.root.join(".ssh/id.png").display().to_string()
    };
    for image in ["", "../.ssh/id.png", "link.png"] {
        let s = scene("");
        let key = key(&s);
        std::os::unix::fs::symlink(&key, s.root.join("dados/link.png")).unwrap();
        std::fs::write(s.root.join("dados/train.jsonl"), image_row(if image.is_empty() { &key } else { image })).unwrap();
        // the person is not even asked to approve it
        let e = s.consent(Kind::VlmSft).expect_err("deveria recusar");
        assert!(matches!(e, JobError::Bad("dataset", _)), "{image}: {e}");
    }
    // approved, and another picture put in its place before the run
    let s = scene(&image_row("a.bmp"));
    let job = s.consent(Kind::VlmSft).unwrap();
    std::fs::write(s.root.join("dados/a.bmp"), "BM outra").unwrap();
    let e = run::start(&job, &s.tool, &s.work()).err().expect("deveria recusar");
    assert!(matches!(e, RunError::Data(InputError::ImageChanged { .. })), "{e}");
    assert!(!s.work().join("isolamento.json").exists() && !s.work().join("treino.log").exists());
    s.nothing_left();
    for (name, text) in [("modeling_x.py", "import os"), ("x.so", "")] {
        let s = scene("{}\n");
        std::fs::write(s.root.join("modelo").join(name), text).unwrap();
        assert!(matches!(s.start(Kind::Sft), Err(RunError::Code(CodeError::UnknownFolder(_)))), "{name}");
        assert!(!s.work().exists());
    }
}
