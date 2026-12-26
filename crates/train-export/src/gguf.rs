//! GGUF export through liquid-finetune's `liquid-export-gguf` (llama.cpp's `convert_hf_to_gguf.py` and, for
//! K-quants, `llama-quantize`). The converter runs with the Python of the training environment: llama.cpp's own
//! requirements pin Transformers 4, which cannot read the LFM3 tokenizer (docs/FUMACA-1.md §8).
//!
//! A merged model folder has Python next to its weights and the converter runs it, so the export is isolated like a
//! training run (`train_runner::sandbox`): the folder is checked against the manifest (`train_runner::code`), and the
//! converter sees a private view of it and writes in a folder of its own; only finished GGUF files come out of there.
//!
//! A K-quant is made in two steps, each isolated: the converter writes one file in the type the weights are stored in
//! ([`plain_type`]), and `llama-quantize` reads that one. Between them, once the file is seen to be whole
//! ([`crate::whole`]), the caller may delete the weights: the disk never holds three copies of the model.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde::Serialize;
use train_runner::code::{self, CodeError};
use train_runner::env::Tool;
use train_runner::isolated::{self, IsolatedError};
use train_runner::output::{Kind, Output};
use train_runner::own::{Own, OwnError};

use crate::{sizes, whole};

/// The quant types liquid-finetune accepts (X01 direct, X02 through llama-quantize).
pub const QUANTS: &[&str] = &[
    "F32", "F16", "BF16", "Q8_0", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_0", "Q4_K_S", "Q4_K_M", "Q5_0", "Q5_K_S", "Q5_K_M", "Q6_K",
];

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct GgufFile {
    pub path: PathBuf,
    pub quant: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Export {
    pub files: Vec<GgufFile>,
    pub wall_s: f64,
    pub log: PathBuf,
}

#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    #[error("tipo de quantização desconhecido: {0}")]
    BadQuant(String),
    #[error("llama.cpp não encontrado (KALANGO_TRAIN_LLAMA_CPP)")]
    NoLlamaCpp,
    #[error("o llama-quantize não foi construído no llama.cpp")]
    NoQuantizer,
    #[error("o GGUF {0} não saiu inteiro: {1}")]
    Broken(String, String),
    #[error("o modelo {0} não tem config.json")]
    NotAModel(PathBuf),
    #[error("o código do modelo não foi aceito: {0}")]
    Code(#[from] CodeError),
    #[error(transparent)]
    Isolated(#[from] IsolatedError),
    #[error(transparent)]
    Own(#[from] OwnError),
    #[error("{0} já existe, e não é trocado: exporte para outra pasta")]
    Exists(PathBuf),
    #[error("a exportação falhou (código {0:?}); veja {1}")]
    Failed(Option<i32>, PathBuf),
    #[error("E/S: {0}")]
    Io(String),
    #[error("cancelado")]
    Cancelled,
    #[error("a fusão do adaptador no modelo base não deu certo: {0}")]
    Merge(String),
}

/// How long a converter has to leave after SIGTERM.
const GRACE: Duration = Duration::from_secs(5);

/// Exports `model` (a merged model folder) to each quant in `out`: a new or empty folder, or one of another export.
/// `token_embedding_type` is X06 (QAT q4_0: F16).
pub fn export(tool: &Tool, model: &Path, quants: &[&str], out: &Path, token_embedding_type: Option<&str>) -> Result<Export, ExportError> {
    export_while(tool, model, quants, out, token_embedding_type, &|| true, &|| ())
}

/// The type the file a quantization starts from is written in: the one all the weights are stored in, so nothing is
/// rounded on the way. 32 bits when they are not all of one 16-bit type (what a QAT training learnt is in 32 bits).
pub fn plain_type(model: &Path) -> &'static str {
    match whole::safetensors(model) {
        Ok((_, Some(t))) if t == "BF16" => "BF16",
        Ok((_, Some(t))) if t == "F16" => "F16",
        _ => "F32",
    }
}

/// [`export`], ended ([`ExportError::Cancelled`]) as soon as `go_on` says no. What it wrote until then is removed.
/// `model_done` is called once, when `model` is not needed any more: the file everything else comes from is whole and has
/// at least every number of the weights. With fewer (a model in two files) it is called only at the end.
pub fn export_while(
    tool: &Tool,
    model: &Path,
    quants: &[&str],
    out: &Path,
    token_embedding_type: Option<&str>,
    go_on: &dyn Fn() -> bool,
    model_done: &dyn Fn(),
) -> Result<Export, ExportError> {
    export_from(tool, model, quants, out, token_embedding_type, plain_type(model), go_on, model_done)
}

#[allow(clippy::too_many_arguments)]
fn export_from(
    tool: &Tool,
    model: &Path,
    quants: &[&str],
    out: &Path,
    token_embedding_type: Option<&str>,
    plain: &str,
    go_on: &dyn Fn() -> bool,
    model_done: &dyn Fn(),
) -> Result<Export, ExportError> {
    for q in quants {
        if !QUANTS.contains(q) {
            return Err(ExportError::BadQuant((*q).to_string()));
        }
    }
    if !Output::open(model).and_then(|o| o.metadata(Path::new("config.json"))).is_ok_and(|m| m.is_file()) {
        return Err(ExportError::NotAModel(model.to_path_buf()));
    }
    let llama = tool.llama_cpp.as_ref().ok_or(ExportError::NoLlamaCpp)?;
    let io = |e: std::io::Error| ExportError::Io(e.to_string());
    let checked = code::verify_dir(model)?;
    // one at a time here: [`Own::at`] only tells other processes apart
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let own = Own::at(out)?;
    let (here, out) = (own.here(), own.path());
    for e in here.list(1).map_err(io)? {
        if quants.iter().any(|q| e.rel.to_str().is_some_and(|n| n.ends_with(&format!("-{q}.gguf")))) {
            return Err(ExportError::Exists(out.join(e.rel)));
        }
    }
    // what an export that was cut left
    own.delete(WORKSHOP).map_err(io)?;
    let shop = Workshop(&own);
    let work = own.make(WORKSHOP).map_err(io)?;
    let folder = |name: &str| work.new_dir(Path::new(name)).map_err(io);
    let (made, home, view) = (folder("saidas")?, folder(isolated::HOME_DIR)?, folder("modelo")?);
    let view = code::private_view(&checked, &code::hub_cache(), &view)?;

    let mut policy = isolated::base_policy(tool, work.path(), &home, made.path())?;
    policy.read.push(isolated::real(&work.path().join("modelo"))?);
    policy.read.extend(view.weights());
    // the converter's scripts and the llama-quantize next to them
    let llama = isolated::real(llama)?;
    policy.execute.push(llama.clone());
    policy.env.insert("HF_HUB_CACHE".into(), view.hub.display().to_string());
    // converting is work for the CPU
    policy.env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());

    let mut args: Vec<String> = vec![tool.repo.join(".venv/bin/liquid-export-gguf").display().to_string(), view.model.clone()];
    for (k, v) in [("--output-dir", made.path()), ("--llama-cpp-dir", &llama), ("--llama-cpp-python", &tool.python())] {
        args.extend([k.to_string(), v.display().to_string()]);
    }
    // the converter writes these; the others are made from `plain` (a Q8_0 with its embedding in another type too)
    let direct = |q: &&&str| sizes::DIRECT.contains(q) && !(**q == "Q8_0" && token_embedding_type.is_some());
    let (first, second): (Vec<&&str>, Vec<&&str>) = quants.iter().partition(direct);
    let mut converted: Vec<&str> = first.into_iter().copied().collect();
    if !second.is_empty() && !converted.contains(&plain) {
        converted.push(plain);
    }
    let quantizer = sizes::quantizer(tool);
    if !second.is_empty() && quantizer.is_none() {
        return Err(ExportError::NoQuantizer);
    }
    for q in &converted {
        args.extend(["--quant".into(), q.to_string()]);
    }
    let log = out.join("exportar.log");
    let logf = here.create(Path::new("exportar.log"), 0o600).map_err(io)?;
    let err = logf.try_clone().map_err(io)?;
    let said = logf.try_clone().map_err(io)?;
    let t = Instant::now();
    view.recheck()?;
    let stdio = [Stdio::null(), logf.into(), err.into()];
    let mut child = isolated::start(tool, "conversão para GGUF", &policy, &work.path().join("isolamento.json"), &args, stdio)?;
    // half a file is never taken for a model: it stays in the workshop, which goes away
    match child.wait_while(go_on, GRACE)? {
        None => return Err(ExportError::Cancelled),
        Some(s) if !s.success() => return Err(ExportError::Failed(s.code(), log)),
        Some(_) => {}
    }
    let weights = whole::safetensors(model).map(|w| w.0).ok();
    let broken = |name: &Path, why: String| ExportError::Broken(name.display().to_string(), why);
    if !second.is_empty() {
        let from = files_in(&made)?.into_iter().find(|n| quant_of(n, &[plain]) == plain).ok_or_else(|| broken(Path::new(plain), "não apareceu".into()))?;
        let held = whole::gguf(made.file(&from, u64::MAX).map_err(io)?).map_err(|e| broken(&from, e))?;
        let early = weights.as_ref().is_some_and(|w| held.elements >= w.elements);
        if early {
            model_done();
        }
        let stem = from.display().to_string().trim_end_matches(&format!("-{plain}.gguf")).to_owned();
        let program = isolated::real(quantizer.as_deref().unwrap_or(Path::new("")))?;
        let mut policy = isolated::base_policy(tool, work.path(), &folder("casa-quantizar")?, made.path())?;
        policy.execute.push(llama.clone());
        policy.env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
        for q in &second {
            let to = format!("{stem}-{q}.gguf");
            let mut args: Vec<String> = Vec::new();
            if let Some(t) = token_embedding_type {
                args.extend(["--token-embedding-type".into(), t.to_lowercase()]);
            }
            args.extend([made.path().join(&from).display().to_string(), made.path().join(&to).display().to_string(), q.to_string()]);
            let (o, e) = (said.try_clone().map_err(io)?, said.try_clone().map_err(io)?);
            let stdio = [Stdio::null(), o.into(), e.into()];
            let mut child = isolated::start_program(tool, "quantização do GGUF", &policy, &work.path().join("quantizar.json"), &program, &args, stdio)?;
            match child.wait_while(go_on, GRACE)? {
                None => return Err(ExportError::Cancelled),
                Some(s) if !s.success() => return Err(ExportError::Failed(s.code(), log)),
                Some(_) => {}
            }
            let to = PathBuf::from(to);
            let got = whole::gguf(made.file(&to, u64::MAX).map_err(io)?).map_err(|e| broken(&to, e))?;
            if got != held {
                return Err(broken(&to, "não tem os mesmos tensores do arquivo de que saiu".into()));
            }
        }
        if !quants.contains(&plain) {
            made.remove(&from).map_err(io)?;
        }
        if !early {
            model_done();
        }
    }
    let mut files = Vec::new();
    for rel in files_in(&made)? {
        let quant = quant_of(&rel, quants).to_owned();
        if second.is_empty() {
            whole::gguf(made.file(&rel, u64::MAX).map_err(io)?).map_err(|e| broken(&rel, e))?;
        }
        let path = out.join(&rel);
        let mut held = made.hold(&rel).map_err(io)?;
        let sha256 = held.sha256().map_err(io)?;
        let bytes = held.move_to(here, &rel).map_err(io)?;
        // only a file noted here is moved into the registry; any other is the person's and is copied
        own.note_file(&rel.display().to_string(), &sha256).map_err(io)?;
        files.push(GgufFile { path, quant, bytes, sha256 });
    }
    if second.is_empty() {
        model_done();
    }
    drop(shop);
    isolated::delete_private(&own).map_err(ExportError::Io)?;
    Ok(Export { files, wall_s: t.elapsed().as_secs_f64(), log })
}

/// The GGUF files of `folder`. What came out of the isolation is taken only as a plain file: a link would be read here,
/// outside.
fn files_in(folder: &Output) -> Result<Vec<PathBuf>, ExportError> {
    let all = folder.list(1).map_err(|e| ExportError::Io(e.to_string()))?.into_iter().filter(|e| e.rel.extension().is_some_and(|x| x == "gguf"));
    all.map(|e| if e.kind == Kind::File { Ok(e.rel) } else { Err(ExportError::Io(format!("{} não é um arquivo comum", e.rel.display()))) }).collect()
}

/// Which of `quants` the file's name says ("" for a companion file).
fn quant_of<'a>(file: &Path, quants: &[&'a str]) -> &'a str {
    let name = file.display().to_string();
    quants.iter().find(|q| name.ends_with(&format!("-{q}.gguf"))).copied().unwrap_or_default()
}

/// The folder an export works in, deleted at the end.
const WORKSHOP: &str = isolated::WORKSHOP;

struct Workshop<'a>(&'a Own);

impl Drop for Workshop<'_> {
    fn drop(&mut self) {
        // what stays is said by `delete_private`, at the end or on the next opening
        let _ = self.0.delete(WORKSHOP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::whole::tests::one_tensor;

    #[test]
    fn refuses_unknown_quants_and_non_models_before_running_anything() {
        let t = Tool { repo: "/nao".into(), memory_max: "1G".into(), llama_cpp: Some("/nao".into()) };
        let d = tempfile::tempdir().unwrap();
        assert!(matches!(export(&t, d.path(), &["Q4_K_X"], d.path(), None), Err(ExportError::BadQuant(_))));
        assert!(matches!(export(&t, d.path(), &["Q4_K_M"], d.path(), None), Err(ExportError::NotAModel(_))));
    }

    /// A tool whose Python is the script `body` (it knows the folder to write in by `--output-dir`), and whose
    /// `llama-quantize` writes `small.gguf` whatever it is given.
    fn fake_tool(dir: &Path, body: &str) -> Tool {
        use std::os::unix::fs::PermissionsExt;
        let bin = dir.join("ferramenta/.venv/bin");
        std::fs::create_dir_all(&bin).unwrap();
        let quantize = dir.join("llama/build/bin/llama-quantize");
        std::fs::create_dir_all(quantize.parent().unwrap()).unwrap();
        let llama = dir.join("llama").canonicalize().unwrap();
        std::fs::write(llama.join("plain.gguf"), one_tensor(30, 512)).unwrap();
        std::fs::write(llama.join("small.gguf"), one_tensor(12, 512)).unwrap();
        std::fs::write(&quantize, format!("#!/bin/sh\necho \"quantiza $3\"; [ -s \"$1\" ] && cat {}/small.gguf > \"$2\"\n", llama.display())).unwrap();
        std::fs::set_permissions(&quantize, std::fs::Permissions::from_mode(0o755)).unwrap();
        let body = body.replace("LLAMA", &llama.display().to_string());
        std::fs::write(bin.join("python"), format!("#!/bin/sh\nwhile [ \"$1\" != --output-dir ]; do shift; done; out=$2\n{body}\n")).unwrap();
        std::fs::set_permissions(bin.join("python"), std::fs::Permissions::from_mode(0o755)).unwrap();
        Tool { repo: dir.join("ferramenta"), memory_max: "1G".into(), llama_cpp: Some(dir.join("llama")) }
    }

    /// Cancelled, the converter and its children end (one in another session too) and no half file stays; a file that
    /// was there does.
    #[test]
    fn a_cancelled_export_leaves_no_partial_file_and_no_process() {
        let d = tempfile::tempdir().unwrap();
        let (model, out) = (d.path().join("m"), d.path().join("saida"));
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join("config.json"), r#"{"model_type": "lfm3"}"#).unwrap();
        // the folder of another export
        Own::begin(&out).unwrap();
        std::fs::write(out.join("antigo-Q8_0.gguf"), "antigo").unwrap();
        let t = fake_tool(d.path(), "echo metade > $out/m-F32.gguf\nsetsid sh -c \"echo \\$\\$ > $out/pid; trap '' TERM; sleep 60\" &\nsleep 60");
        let made = out.join(WORKSHOP).join("saidas");
        let pid = std::cell::Cell::new(0u32);
        let seen = || {
            pid.set(std::fs::read_to_string(made.join("pid")).ok().and_then(|s| s.strip_suffix('\n')?.parse().ok()).unwrap_or(0));
            pid.get() != 0 && made.join("m-F32.gguf").is_file()
        };
        let r = export_while(&t, &model, &["Q4_K_M"], &out, None, &|| !seen(), &|| panic!("o modelo ainda era preciso"));
        assert!(matches!(r, Err(ExportError::Cancelled)), "{r:?}");
        assert!(!out.join(WORKSHOP).exists() && !out.join("m-F32.gguf").exists() && out.join("antigo-Q8_0.gguf").exists());
        let stat = std::fs::read_to_string(format!("/proc/{}/stat", pid.get())).unwrap_or_default();
        assert!(stat.is_empty() || stat.contains(") Z "), "{stat}");
        // not cancelled, the same tool's file comes out
        let t = fake_tool(d.path(), "cat LLAMA/plain.gguf > $out/m-F32.gguf");
        let e = export_while(&t, &model, &["Q4_K_M"], &out, None, &|| true, &|| ()).unwrap();
        assert_eq!((e.files.len(), std::fs::read(out.join("m-Q4_K_M.gguf")).unwrap()), (1, one_tensor(12, 512)));
        assert!(!out.join("m-F32.gguf").exists());
    }

    /// The weights may go as soon as the file in their own type is whole, and not before; a file cut in the middle, by
    /// the converter or by the quantizer, is never taken.
    #[test]
    fn the_weights_go_between_the_two_steps() {
        let d = tempfile::tempdir().unwrap();
        let model = d.path().join("m");
        let weights = model.join("model.safetensors");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join("config.json"), r#"{"model_type": "lfm3"}"#).unwrap();
        let stored = |dtype: &str, n: usize| {
            let head = format!(r#"{{"x": {{"dtype": "{dtype}", "shape": [{n}], "data_offsets": [0, {}]}}}}"#, n * 2);
            std::fs::write(&weights, [&(head.len() as u64).to_le_bytes()[..], head.as_bytes()].concat()).unwrap();
        };
        let run = |body: &str, quants: &[&str], out: &str| {
            let t = fake_tool(d.path(), body);
            let gone = std::cell::Cell::new(0);
            let r = export_while(&t, &model, quants, &d.path().join(out), None, &|| true, &|| {
                // nothing is quantized yet when there is something to quantize
                assert!(!d.path().join(out).join(WORKSHOP).join("saidas/m-Q4_K_M.gguf").exists() || gone.replace(9) == 9);
                gone.set(gone.get() + 1);
                std::fs::remove_file(&weights).unwrap();
            });
            (r.map(|e| e.files.into_iter().map(|f| f.quant).collect::<Vec<_>>()), gone.get())
        };
        let say = "cat LLAMA/plain.gguf > $out/m-BF16.gguf; echo $@ | grep -q BF16";
        stored("BF16", 512);
        let (r, gone) = run(say, &["Q4_K_M"], "a");
        assert_eq!((r.unwrap(), gone, weights.exists()), (vec!["Q4_K_M".to_owned()], 1, false));
        stored("BF16", 512);
        assert_eq!(run(say, &["BF16", "Q4_K_M"], "b").0.unwrap(), ["BF16", "Q4_K_M"]);
        // half a file: the weights stay and nothing comes out
        stored("BF16", 512);
        for cut in ["head -c 700 LLAMA/plain.gguf > $out/m-BF16.gguf", "true"] {
            for q in ["Q4_K_M", "BF16"] {
                let (r, gone) = run(cut, &[q], "c");
                if cut != "true" || q == "Q4_K_M" {
                    assert!(matches!(r, Err(ExportError::Broken(..))), "{cut} {q}: {r:?}");
                }
                assert!(cut == "true" && q == "BF16" || gone == 0);
                stored("BF16", 512);
            }
        }
        let t = fake_tool(d.path(), "cat LLAMA/plain.gguf > $out/m-BF16.gguf");
        std::fs::write(d.path().join("llama/small.gguf"), &one_tensor(12, 512)[..250]).unwrap();
        let r = export_while(&t, &model, &["Q4_K_M"], &d.path().join("e"), None, &|| true, &|| ());
        assert!(matches!(r, Err(ExportError::Broken(..))) && !d.path().join("e/m-Q4_K_M.gguf").exists(), "{r:?}");
        // fewer numbers than the weights: they stay until the end
        stored("BF16", 513);
        std::fs::write(d.path().join("llama/small.gguf"), one_tensor(12, 512)).unwrap();
        let there = std::cell::Cell::new(false);
        export_while(&t, &model, &["Q4_K_M"], &d.path().join("f"), None, &|| true, &|| {
            there.set(d.path().join("f").join(WORKSHOP).join("saidas/m-Q4_K_M.gguf").exists());
        })
        .unwrap();
        assert!(there.get());
        // learnt in 32 bits, kept in 32 bits
        for (dtype, plain) in [("BF16", "BF16"), ("F16", "F16"), ("F32", "F32"), ("I8", "F32")] {
            stored(dtype, 512);
            assert_eq!(plain_type(&model), plain);
        }
    }

    /// On a real model, cut to three layers, a quantization made from the 16-bit file is, byte for byte, the one made
    /// from the 32-bit file. `MODELO=<folder of a model in the cache>`; needs the tool and llama.cpp, no GPU.
    #[test]
    #[ignore = "precisa do liquid-finetune, do llama.cpp e de um modelo no cache (MODELO)"]
    fn a_quantization_is_the_same_from_16_and_from_32_bits() {
        use std::io::{Read, Seek, SeekFrom, Write};
        // one of each kind: convolution, full attention, sliding attention (llama.cpp takes no LFM3 without the last)
        const PICKED: [usize; 3] = [0, 2, 4];
        let from = PathBuf::from(std::env::var_os("MODELO").expect("MODELO"));
        let d = tempfile::tempdir_in(std::env::var_os("PASTA").expect("PASTA")).unwrap();
        let model = d.path().join("cortado");
        std::fs::create_dir_all(&model).unwrap();
        for e in std::fs::read_dir(&from).unwrap().flatten() {
            let name = e.file_name().into_string().unwrap();
            if [".json", ".jinja", ".py"].iter().any(|x| name.ends_with(x)) && !name.contains("index") {
                std::fs::copy(e.path(), model.join(name)).unwrap();
            }
        }
        let mut c: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("config.json")).unwrap()).unwrap();
        c["num_hidden_layers"] = PICKED.len().into();
        c["layer_types"] = PICKED.iter().map(|l| c["layer_types"][*l].clone()).collect();
        std::fs::write(model.join("config.json"), c.to_string()).unwrap();
        // the tensors of those layers, numbered again, and the ones outside the layers, as they are
        let mut f = std::fs::File::open(from.join("model.safetensors")).unwrap();
        let mut n = [0; 8];
        f.read_exact(&mut n).unwrap();
        let start = u64::from_le_bytes(n);
        let mut head = vec![0; start as usize];
        f.read_exact(&mut head).unwrap();
        let head: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&head).unwrap();
        let layer = |k: &str| k.split("layers.").nth(1).and_then(|r| r.split('.').next()?.parse::<usize>().ok());
        let (mut kept, mut spans, mut at) = (serde_json::Map::new(), Vec::new(), 0u64);
        for (k, t) in head.iter().filter(|(k, _)| *k != "__metadata__") {
            let k = match layer(k).map(|l| (l, PICKED.iter().position(|p| *p == l))) {
                Some((_, None)) => continue,
                Some((l, Some(new))) => k.replace(&format!("layers.{l}."), &format!("layers.{new}.")),
                None => k.clone(),
            };
            let (a, b) = (t["data_offsets"][0].as_u64().unwrap(), t["data_offsets"][1].as_u64().unwrap());
            let mut t = t.clone();
            t["data_offsets"] = serde_json::json!([at, at + b - a]);
            at += b - a;
            spans.push((a, b - a));
            kept.insert(k, t);
        }
        kept.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
        let text = serde_json::Value::Object(kept).to_string();
        let mut w = std::io::BufWriter::new(std::fs::File::create(model.join("model.safetensors")).unwrap());
        w.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
        w.write_all(text.as_bytes()).unwrap();
        for (a, n) in spans {
            f.seek(SeekFrom::Start(8 + start + a)).unwrap();
            std::io::copy(&mut (&mut f).take(n), &mut w).unwrap();
        }
        w.into_inner().unwrap().sync_all().unwrap();
        let tool = Tool::locate().unwrap();
        assert_eq!(plain_type(&model), "BF16");
        println!("pesos: {:?}", whole::safetensors(&model).unwrap().0);
        for q in ["Q4_K_M", "Q5_K_M", "Q8_0"] {
            let made = |plain: &str| {
                let early = std::cell::Cell::new(false);
                let half = d.path().join(plain).join(WORKSHOP).join(format!("saidas/cortado-{q}.gguf"));
                // Q8_0 goes through the quantizer only with a type asked for the embedding
                let embedding = (q == "Q8_0").then_some("F16");
                let e = export_from(&tool, &model, &[q], &d.path().join(plain), embedding, plain, &|| true, &|| early.set(!half.exists()));
                let e = e.unwrap_or_else(|e| panic!("{e}\n{}", String::from_utf8_lossy(&std::fs::read(d.path().join(plain).join("exportar.log")).unwrap_or_default())));
                println!("{q} de {plain}: {} bytes, sha256 {}, pesos dispensados antes: {}", e.files[0].bytes, e.files[0].sha256, early.get());
                std::fs::remove_dir_all(d.path().join(plain)).unwrap();
                assert!(early.get());
                e.files[0].sha256.clone()
            };
            assert_eq!(made("F32"), made("BF16"), "{q}");
        }
    }

    #[test]
    fn a_folder_with_code_nobody_read_is_not_converted() {
        let t = Tool { repo: "/nao".into(), memory_max: "1G".into(), llama_cpp: Some("/nao".into()) };
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), "{}").unwrap();
        std::fs::write(d.path().join("modeling_x.py"), "import os").unwrap();
        let out = d.path().join("gguf");
        assert!(matches!(export(&t, d.path(), &["Q4_K_M"], &out, None), Err(ExportError::Code(_))));
        assert!(!out.exists());
    }
}
