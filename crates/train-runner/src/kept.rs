//! What a run may leave behind: numbers and weights, never the words it read.
//!
//! The libraries under a trainer print and save samples on their own (the completions of GRPO, the examples of a model
//! card, the value an error complains about), each in its own way and with its own defaults. So nothing is searched for
//! here: what is known to carry no text stays, and everything else goes.
//!
//! - What the trainer prints is read by this app through a pipe and written to the log line by line, rebuilt from the
//!   lines that are known ([`Filter`]). The others are only counted: no file ever has them.
//! - Of its outputs, when it ends, only the files named in [`keeps`] stay ([`tidy`]), and of `trainer_state.json` only
//!   the numbers. Its temporary HOME, where every library keeps its caches and temporary files, goes whole, and so do
//!   the copies of the data. A run that stopped also keeps the checkpoints it wrote down ([`crate::checkpoint`]), whole:
//!   it can only go on from the very bytes that were recorded.

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::output::{Kind, Output, TEXT_MAX};
use crate::own::Own;
use crate::run::{OUTPUT_DIR, STATE_MAX};

/// Says, in a run's folder, that this was done there (with these rules).
pub const DONE: &str = "limpo";
const RULES: &str = "1";

/// How deep the outputs are looked into; what is deeper goes.
const DEPTH: usize = 12;

/// A line longer than this is not one of the known ones.
const LINE_MAX: usize = 4096;

/// Labels a progress bar may have: names the libraries give to their steps.
const BARS: &[&str] = &[
    "Map", "Filter", "Loading weights", "Loading checkpoint shards", "Writing model shards", "Batches", "Epoch", "Iteration", "Evaluating",
    "Tokenizing train dataset", "Tokenizing eval dataset", "Truncating train dataset", "Truncating eval dataset", "Saving the dataset",
];

/// What may stand beside the numbers of a bar.
const UNITS: &[&str] = &[" examples/s", " shards/s", "it/s", "s/it", "ba/s"];

/// Whole lines, and lines where `#` is a number.
const LINES: &[&str] = &[
    "Training environment configured ✅",
    "Launching liquid-finetune",
    "Training locally on 1 GPU without Ray Train",
    "Training completed successfully",
    "Applying fresh LoRA adapter",
    "✓ Schema validated",
    "Validating json schema (# samples)...",
    "✓ Local dataset ready: # train / # eval",
    "✓ Local dataset ready: # train",
    "trainable params: # || all params: # || trainable%: #",
    "# de # conversas ficaram de fora: nada da resposta cabe em # tokens",
    "# de # conversas perdem toda a resposta com # tokens: aumente max_length",
    "uma conversa não tem resposta do assistente",
    "este liquid-finetune já usa on_step_end: os pontos de retomada precisam ser revistos",
    "Traceback (most recent call last):",
    "During handling of the above exception, another exception occurred:",
    "The above exception was the direct cause of the following exception:",
];

/// Metrics with a name of their own. The others are known by how they start.
const METRICS: &[&str] = &[
    "loss", "grad_norm", "learning_rate", "epoch", "num_tokens", "mean_token_accuracy", "entropy", "aux_loss", "kl", "reward", "reward_std",
    "frac_reward_zero_std", "step_time", "clip_ratio", "total_flos", "num_input_tokens_seen", "base_loss",
];
const METRIC_STARTS: &[&str] =
    &["eval_", "train_", "rewards/", "completions/", "logps/", "logits/", "count/", "clip_ratio/", "sampling/", "moe/", "lr/", "objective/", "val_"];

/// Errors of Python itself, and the packages whose errors are known by their full name.
const ERRORS: &[&str] = &[
    "ArithmeticError", "AssertionError", "AttributeError", "BrokenPipeError", "ChildProcessError", "ConnectionError", "EOFError",
    "FileExistsError", "FileNotFoundError", "FloatingPointError", "ImportError", "IndexError", "IsADirectoryError", "KeyError",
    "KeyboardInterrupt", "MemoryError", "ModuleNotFoundError", "NameError", "NotADirectoryError", "NotImplementedError", "OSError",
    "OverflowError", "PermissionError", "RecursionError", "RuntimeError", "StopIteration", "SyntaxError", "SystemError", "SystemExit",
    "TimeoutError", "TypeError", "UnicodeDecodeError", "UnicodeEncodeError", "UnboundLocalError", "ValueError", "ZeroDivisionError",
];
const ERROR_HOMES: &[&str] =
    &["torch.", "transformers.", "datasets.", "pyarrow.", "huggingface_hub.", "safetensors_rust.", "jinja2.", "trl.", "peft.", "accelerate.", "liquid_finetune."];

/// What an error may say besides its name: nothing here comes from the data.
const REASONS: &[&str] = &["CUDA out of memory", "CUDA error: out of memory", "No CUDA GPUs are available", "CUDA error: device-side assert triggered"];

/// Reads what a trainer prints, line by line, and gives back only what carries no text of the data.
#[derive(Default)]
pub struct Filter {
    /// Lines that were not kept.
    pub dropped: u64,
    /// Something was printed already: from then on no line is the isolation's own.
    python: bool,
}

impl Filter {
    /// `raw` as the log keeps it, if it keeps it.
    pub fn line(&mut self, raw: &str) -> Option<String> {
        let plain = without_escapes(raw);
        let l = plain.trim_end();
        if l.trim().is_empty() {
            return None;
        }
        let known = (l.len() <= LINE_MAX).then(|| self.known(l.trim_start())).flatten();
        if known.is_none() {
            self.dropped += 1;
        }
        self.python = true;
        known
    }

    fn known(&self, l: &str) -> Option<String> {
        if !self.python && ["# isolamento: ", "isolamento recusado, nada foi executado: ", "isolamento: ", "kalango-train-sandbox: "].iter().any(|p| l.starts_with(p)) {
            return Some(crate::output::clean(l));
        }
        bar(l).or_else(|| metrics(l)).or_else(|| LINES.iter().any(|p| fits(p, l)).then(|| l.to_owned())).or_else(|| place(l)).or_else(|| error(l)).or_else(|| saved(l))
    }
}

/// Without the terminal's commands (colours, the cursor going up).
fn without_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\u{1b}' {
            if it.next() == Some('[') {
                for c in it.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else if !c.is_control() || c == '\t' {
            out.push(c);
        }
    }
    out
}

/// `pattern` with a number in the place of each `#`.
fn fits(pattern: &str, mut l: &str) -> bool {
    let mut parts = pattern.split('#');
    let Some(rest) = parts.next().and_then(|p| l.strip_prefix(p)) else { return false };
    l = rest;
    for p in parts {
        let n = l.find(|c: char| !(c.is_ascii_digit() || c == ',' || c == '.')).unwrap_or(l.len());
        let Some(rest) = (n > 0).then(|| l[n..].strip_prefix(p)).flatten() else { return false };
        l = rest;
    }
    l.is_empty()
}

/// ` 50%|█████     | 2/4 [00:03<00:03,  1.71s/it]`, with a known label before it or none.
fn bar(l: &str) -> Option<String> {
    let at = l.find("%|")?;
    let head = l[..at].trim_end_matches(|c: char| c.is_ascii_digit());
    if head.len() == at || !(head.trim().is_empty() || head.trim().strip_suffix(':').is_some_and(|b| BARS.contains(&b))) {
        return None;
    }
    let after = &l[at + 2..];
    let (drawn, rest) = after.split_once('|')?;
    let (counts, rest) = rest.split_once('[')?;
    let times = &rest[..rest.find(']')?];
    let mut clock = times.to_owned();
    for u in UNITS {
        clock = clock.replace(u, "");
    }
    let only = |s: &str, more: &str| s.chars().all(|c| c.is_ascii_digit() || more.contains(c));
    let whole = only(drawn, " #█▉▊▋▌▍▎▏") && only(counts, " /") && only(&clock, " :<,.?");
    // what follows the bar (the cursor's commands left a letter or nothing) is not part of it
    whole.then(|| l[..l.len() - rest.len() + times.len() + 1].to_owned())
}

/// `{'loss': '0.72', 'epoch': 0.5}`: all of it known names and numbers, or nothing.
fn metrics(l: &str) -> Option<String> {
    let (before, body) = match l.strip_prefix("Metrics: ") {
        Some(b) => ("Metrics: ", b),
        None => ("", l),
    };
    let inside = body.strip_prefix('{')?.strip_suffix('}')?;
    let mut out = Vec::new();
    for pair in inside.split(", ") {
        let (k, v) = pair.split_once(": ")?;
        let k = k.strip_prefix('\'')?.strip_suffix('\'')?;
        let quoted = v.strip_prefix('\'').and_then(|v| v.strip_suffix('\''));
        let n = quoted.unwrap_or(v);
        (metric(k) && number(n)).then_some(())?;
        out.push(format!("'{k}': {v}"));
    }
    Some(format!("{before}{{{}}}", out.join(", ")))
}

fn metric(k: &str) -> bool {
    let plain = k.len() <= 80 && k.bytes().all(|b| b.is_ascii_alphanumeric() || b"_/@.-".contains(&b));
    plain && (METRICS.contains(&k) || METRIC_STARTS.iter().any(|p| k.len() > p.len() && k.starts_with(p)))
}

fn number(s: &str) -> bool {
    s.len() <= 32 && s.parse::<f64>().is_ok()
}

/// `  File "/…/trainer.py", line 12, in train`: where an error passed.
fn place(l: &str) -> Option<String> {
    let (file, rest) = l.strip_prefix("File \"")?.split_once("\", line ")?;
    let (n, f) = rest.split_once(", in ").unwrap_or((rest, "<module>"));
    let word = |s: &str, more: &str| !s.is_empty() && s.len() <= 400 && s.bytes().all(|b| b.is_ascii_alphanumeric() || more.as_bytes().contains(&b));
    let ok = file.starts_with('/') && file.ends_with(".py") && word(file, "/._-+") && word(f, "_<>.") && n.len() < 9 && n.bytes().all(|b| b.is_ascii_digit());
    ok.then(|| format!("  File \"{file}\", line {n}, in {f}"))
}

/// The name of an error, and what it says only when that cannot be a piece of the data.
fn error(l: &str) -> Option<String> {
    let (name, said) = l.split_once(": ").unwrap_or((l.trim_end_matches(':'), ""));
    let dotted = name.len() <= 120 && name.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
    let ours = ERROR_HOMES.iter().any(|h| name.starts_with(h)) && ["Error", "Exception", "Invalid"].iter().any(|e| name.ends_with(e));
    if !dotted || !(ERRORS.contains(&name) || ours) {
        return None;
    }
    let module = said.strip_prefix("No module named '").and_then(|m| m.strip_suffix('\'')).filter(|m| m.len() <= 80 && m.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.".contains(&b)));
    let reason = REASONS.iter().find(|r| said.starts_with(**r));
    Some(match (module.filter(|_| name == "ModuleNotFoundError"), reason) {
        (Some(m), _) => format!("{name}: No module named '{m}'"),
        (_, Some(r)) => format!("{name}: {r}"),
        _ if said.is_empty() => name.to_owned(),
        _ => format!("{name} (a mensagem não foi guardada: pode citar os dados)"),
    })
}

/// A checkpoint was written: its step, not its path (which has the dataset's name).
fn saved(l: &str) -> Option<String> {
    let step = l.strip_prefix("Checkpoint saved: ")?.rsplit_once("/checkpoint-")?.1;
    (!step.is_empty() && step.len() < 12 && step.bytes().all(|b| b.is_ascii_digit())).then(|| format!("Checkpoint saved: checkpoint-{step}"))
}

/// Copies what a child prints to `log` through a [`Filter`] until it closes its end. Says at the end how much was left
/// out.
pub fn pump(mut from: impl Read, mut log: impl Write) {
    let mut f = Filter::default();
    let (mut line, mut long) = (Vec::new(), false);
    let mut put = |line: &mut Vec<u8>, long: &mut bool, sep: &str| {
        if let Some(l) = f.line(if *long { "…" } else { std::str::from_utf8(line).unwrap_or("…") }) {
            let _ = write!(log, "{l}{sep}").and_then(|_| log.flush());
        }
        line.clear();
        *long = false;
    };
    let mut buf = [0u8; 1 << 14];
    loop {
        let n = match from.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        for &b in &buf[..n] {
            match b {
                b'\n' => put(&mut line, &mut long, "\n"),
                b'\r' => put(&mut line, &mut long, "\r"),
                _ if line.len() < LINE_MAX + 64 => line.push(b),
                _ => long = true,
            }
        }
    }
    put(&mut line, &mut long, "\n");
    let left = f.dropped;
    if left > 0 {
        let _ = writeln!(log, "\n{}", left_out(left));
    }
}

fn left_out(n: u64) -> String {
    format!("{NOTE}{n} linhas do treinador não foram guardadas: não são números nem erros conhecidos")
}

/// How the app's own lines in a log start.
pub const NOTE: &str = "# kalango-train: ";

/// The log of an older run, as [`pump`] would have written it.
fn old_log(text: &str) -> String {
    let mut f = Filter::default();
    let (mut out, mut own) = (String::new(), None);
    for (i, l) in text.split(['\n', '\r']).enumerate() {
        if i == 0 && l.starts_with(NOTE) {
            own = Some(l);
        } else if let Some(l) = f.line(l) {
            out.push_str(&l);
            out.push('\n');
        }
    }
    let head = own.map(|l| format!("{l}\n")).unwrap_or_default();
    let tail = if f.dropped > 0 { format!("{}\n", left_out(f.dropped)) } else { String::new() };
    format!("{head}{out}{tail}")
}

/// The files of a run's outputs that stay: weights that are only data, the model's configuration and tokenizer, and
/// the numbers. Everything else goes, whatever it is: samples and completions, model cards (some show examples), the
/// trackers' files, and the trainer's own state, which only a resumed run would read.
fn keeps(rel: &Path) -> bool {
    const NAMES: &[&str] = &[
        "config.json", "generation_config.json", "adapter_config.json", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
        "chat_template.jinja", "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
        "modules.json", "sentence_bert_config.json", "config_sentence_transformers.json",
        STATE, "metricas.json",
    ];
    let name = rel.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    NAMES.contains(&name) || name.ends_with(".safetensors")
}

const STATE: &str = "trainer_state.json";
/// What is read of it. All but the history are numbers.
const STATE_NUMBERS: [&str; 9] =
    ["global_step", "epoch", "max_steps", "num_train_epochs", "logging_steps", "total_flos", "train_batch_size", "best_metric", "log_history"];

/// Python of the model, byte for byte one the manifest lists (it is copied next to the weights it saves).
fn known_code(out: &Output, rel: &Path) -> bool {
    let Some(name) = rel.file_name().and_then(|n| n.to_str()).filter(|n| n.ends_with(".py")) else { return false };
    let Ok(b) = out.bytes(rel, TEXT_MAX) else { return false };
    let sha = crate::consent::hex(&Sha256::digest(&b));
    crate::code::MANIFEST.iter().flat_map(|m| m.files).any(|(f, s)| *f == name && *s == sha)
}

/// The numbers of the trainer's state: how far it went and what it measured.
fn numbers(v: &Value) -> Value {
    let of = |m: &Map<String, Value>, all: bool| -> Map<String, Value> {
        m.iter().filter(|(k, v)| v.is_number() && (all || *k == "step" || metric(k))).map(|(k, v)| (k.clone(), v.clone())).collect()
    };
    let Some(m) = v.as_object() else { return Value::Object(Map::new()) };
    let mut out = Map::new();
    for k in STATE_NUMBERS.iter().filter(|k| **k != "log_history") {
        if let Some(n) = m.get(*k).filter(|n| n.is_number()) {
            out.insert((*k).into(), n.clone());
        }
    }
    let log = m.get("log_history").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    out.insert("log_history".into(), log.iter().filter_map(Value::as_object).map(|e| Value::Object(of(e, false))).collect());
    Value::Object(out)
}

/// Leaves in the outputs only what [`keeps`] names, and the folders `whole` as they are.
fn tidy_outputs(own: &Own, whole: &[PathBuf]) -> std::io::Result<()> {
    let Some(out) = own.folder(OUTPUT_DIR)? else { return Ok(()) };
    // names that cannot be shown: nothing of it is trusted
    let Ok(all) = out.list(DEPTH) else { return own.delete(OUTPUT_DIR) };
    let mut stay: BTreeSet<PathBuf> = BTreeSet::new();
    let (as_is, rest): (Vec<_>, Vec<_>) = all.iter().partition(|e| whole.iter().any(|w| e.rel.starts_with(w)));
    for e in as_is {
        stay.extend(e.rel.ancestors().filter(|a| !a.as_os_str().is_empty()).map(Path::to_path_buf));
    }
    for e in rest.into_iter().filter(|e| e.kind == Kind::File && (keeps(&e.rel) || known_code(&out, &e.rel))) {
        if e.rel.file_name().is_some_and(|n| n == STATE) {
            let v = out.json_fields(&e.rel, STATE_MAX, &STATE_NUMBERS).map(|v| numbers(&v)).unwrap_or_default();
            out.write(&e.rel, serde_json::to_string_pretty(&v).unwrap_or_default().as_bytes(), 0o600)?;
        }
        stay.extend(e.rel.ancestors().filter(|a| !a.as_os_str().is_empty()).map(Path::to_path_buf));
    }
    // sorted: what is inside a folder that went is gone with it
    for e in all.iter().filter(|e| !stay.contains(&e.rel)) {
        out.remove(&e.rel)?;
    }
    Ok(())
}

/// Whether a run's folder went through [`tidy`] already.
pub fn is_tidy(work: &Path) -> bool {
    Output::open(work).and_then(|o| o.bytes(Path::new(DONE), 64)).is_ok_and(|b| b == RULES.as_bytes())
}

/// The end of a run in its folder: the words it read go, its numbers and its weights stay. `log`: its log is rewritten
/// too (an older run's, written before it passed through a [`Filter`]). `resumable`: it did not finish, and what it wrote
/// down to go on from stays. The error is for the person.
pub fn tidy(own: &Own, log: Option<&str>, resumable: bool) -> Result<(), String> {
    let here = own.here();
    let whole = if resumable { crate::checkpoint::recorded(here) } else { Vec::new() };
    let private = crate::isolated::delete_private(own);
    let mut rest = tidy_outputs(own, &whole);
    if let Some(name) = log.map(Path::new) {
        let gone = |e: &std::io::Error| e.kind() == std::io::ErrorKind::NotFound;
        rest = rest.and(match here.bytes(name, OLD_LOG_MAX) {
            Ok(b) => here.write(name, old_log(&String::from_utf8_lossy(&b)).as_bytes(), 0o600),
            Err(e) if gone(&e) => Ok(()),
            // one that cannot be read may hold anything: nothing of it stays
            Err(_) => here.write(name, b"", 0o600),
        });
    }
    if private.is_ok() && rest.is_ok() {
        rest = here.write(Path::new(DONE), RULES.as_bytes(), 0o600);
    }
    let rest = rest.map_err(|e| format!("os resultados podem ter trechos dos seus dados, e não deu para limpar {}: {e}", own.path().display()));
    match (private, rest) {
        (Err(a), Err(b)) => Err(format!("{a}. {b}")),
        (a, b) => a.and(b),
    }
}

const OLD_LOG_MAX: u64 = 1 << 30;

#[cfg(test)]
mod tests {
    use super::*;

    fn all(lines: &str) -> String {
        let mut out = Vec::new();
        pump(lines.as_bytes(), &mut out);
        String::from_utf8(out).unwrap()
    }

    /// What the window reads (the bar, the numbers, an error) goes through whole.
    #[test]
    fn numbers_steps_and_errors_stay() {
        let log = "Training environment configured ✅\n\
                   Validating json schema (10 samples)...\n\
                   \rMap: 100%|██████████| 10/10 [00:00<00:00, 2348.70 examples/s]\n\
                   ✓ Local dataset ready: 60 train / 10 eval\n\
                   trainable params: 8,234,368 || all params: 1,737,035,904 || trainable%: 0.4740\n\
                   \r 33%|███▎      | 15/45 [00:41<00:24,  1.25it/s]\u{1b}[A\n\
                   {'loss': '1.084', 'grad_norm': '2.265', 'learning_rate': '4e-05', 'epoch': '0.1333'}\n\
                   {'loss': nan, 'eval_loss': inf, 'rewards/formato/mean': 0.5}\n\
                   Checkpoint saved: /x/LFM3-1.7B-sft-treino.jso-all/checkpoint-15\n\
                   {'train_runtime': '32.1', 'train_loss': '0.67', 'epoch': '3'}\n\
                   Traceback (most recent call last):\n\
                   \x20 File \"/x/site-packages/torch/nn/functional.py\", line 12, in forward\n\
                   torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has\n\
                   ModuleNotFoundError: No module named 'ray.train'\n";
        let got = all(log);
        assert_eq!(crate::run::progress(&got).map(|p| (p.done, p.total)), Some((15, 45)));
        assert_eq!(crate::run::final_metrics(&got), (Some(32.1), Some(0.67)));
        for s in ["10/10", "60 train / 10 eval", "8,234,368", "'loss': '1.084'", "nan", "rewards/formato/mean", "checkpoint-15", "line 12, in forward", "torch.OutOfMemoryError: CUDA out of memory", "'ray.train'"] {
            assert!(got.contains(s), "{s}: {got}");
        }
        assert!(!got.contains("treino.jso") && !got.contains(NOTE), "{got}");
    }

    /// Every shape a library gives a sample: none reaches the log, and how many lines were left out is said.
    #[test]
    fn no_word_of_the_data_gets_through() {
        let m = "pêssego azul";
        let shapes = [
            m.to_string(),
            format!("│ {m} │ resposta │ 0.50 │"),
            format!("{{'prompt': '{m}', 'loss': '0.5'}}"),
            format!("{{'{m}': 0.5}}"),
            format!("{{'loss': '0.5', 'extra': '{m}'}}"),
            format!("{m}: 100%|██████████| 10/10 [00:00<00:00, 1.0it/s]"),
            format!("Map: 100%|{m}| 10/10 [00:00<00:00, 1.0it/s]"),
            format!("Map: 100%|██████████| 10/10 [00:00<00:00, 1.0it/s, {m}]"),
            format!("Map: 100%|██████████| 10/10 [00:00<00:00, 1.0it/s] {m}"),
            format!("ValueError: {m}"),
            format!("torch.OutOfMemoryError: CUDA out of memory. {m}"),
            format!("pyarrow.lib.ArrowInvalid: {m}"),
            format!("KeyError: '{m}'"),
            format!("ModuleNotFoundError: No module named '{m}'"),
            format!("{m}Error: x"),
            format!("  File \"/x/{m}.py\", line 1, in f"),
            format!("Checkpoint saved: /x/{m}/checkpoint-3"),
            format!("Validating json schema ({m} samples)..."),
            format!("isolamento: {m}"),
            format!("{NOTE}{m}"),
            format!("\u{1b}[31m{m}\u{1b}[0m"),
            m.repeat(1000),
        ];
        let got = all(&format!("Launching liquid-finetune\n{}\n", shapes.join("\n")));
        assert!(!got.contains("pêssego") && !got.contains("azul"), "{got}");
        assert!(got.contains("linhas do treinador não foram guardadas"), "{got}");
        let old = old_log(&format!("{NOTE}t\n{}", shapes.join("\r")));
        assert!(!old.contains("pêssego") && old.starts_with(NOTE), "{old}");
        // an argument of a tool is a name and a number too, and not one of the trainer's
        assert_eq!(Filter::default().line("{'senha': 1234}"), None);
    }

    #[test]
    fn of_the_outputs_stay_the_weights_and_the_numbers() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap().join("w");
        let own = Own::begin(&root).unwrap();
        for made in [OUTPUT_DIR, crate::isolated::HOME_DIR, "dados"] {
            own.make(made).unwrap();
        }
        let put = |p: &str, b: &str| {
            let p = root.join(p);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b).unwrap();
        };
        let stay = ["saidas/m/checkpoint-3/adapter_model.safetensors", "saidas/m/checkpoint-3/adapter_config.json", "saidas/m/checkpoint-3/tokenizer.json", "saidas/m/checkpoint-3/trainer_state.json"];
        for p in stay {
            put(p, r#"{"global_step": 3, "best_model_checkpoint": "pêssego", "log_history": [{"loss": 0.5, "step": 1, "texto": "pêssego", "senha": 12}]}"#);
        }
        for p in ["saidas/m/completions/completions_1.parquet", "saidas/m/checkpoint-3/README.md", "saidas/m/checkpoint-3/optimizer.pt", "saidas/m/runs/events.out", "saidas/m/modelo.py", "casa/hf/datasets/x", "dados/treino/train.jsonl"] {
            put(p, "pêssego");
        }
        std::os::unix::fs::symlink("/etc/hostname", root.join("saidas/config.json")).unwrap();
        put("treino.log", "pêssego\n{'loss': '0.5'}\n");
        assert!(!is_tidy(&root));
        tidy(&own, Some("treino.log"), false).unwrap();
        assert!(is_tidy(&root));
        let left: Vec<String> = Output::open(&root).unwrap().list(9).unwrap().into_iter().filter(|e| e.kind != Kind::Dir).map(|e| e.rel.display().to_string()).collect();
        let mut want: Vec<String> = stay.iter().map(|s| s.to_string()).chain(["treino.log".into(), DONE.into(), crate::own::RECORD.into()]).collect();
        want.sort();
        assert_eq!(left, want);
        let state = std::fs::read_to_string(root.join(stay[3])).unwrap();
        let state: Value = serde_json::from_str(&state).unwrap();
        assert_eq!(state, serde_json::json!({"global_step": 3, "log_history": [{"loss": 0.5, "step": 1}]}));
        assert!(std::fs::read_to_string(root.join("treino.log")).unwrap().starts_with("{'loss': '0.5'}"));
    }
}
