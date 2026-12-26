//! Two rules of the code itself, checked on its text: where a run can write, this app reads, writes and deletes
//! only through `train_runner::output`, and a Python is started only by `train_runner::isolated`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

type Code = BTreeMap<String, Vec<(usize, String)>>;

/// The code of the product (tests and comments aside), file by file, each line with its number.
fn code() -> Code {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
    let mut out = Code::new();
    let mut todo: Vec<PathBuf> = std::fs::read_dir(&crates).unwrap().map(|e| e.unwrap().path().join("src")).collect();
    while let Some(dir) = todo.pop() {
        for e in std::fs::read_dir(&dir).into_iter().flatten() {
            let p = e.unwrap().path();
            if p.is_dir() {
                todo.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let text = std::fs::read_to_string(&p).unwrap();
                // without the modules of tests, wherever they are: each up to the `}` that closes it
                let mut tests = false;
                let all: Vec<&str> = text.lines().collect();
                let kept = all.iter().enumerate().filter(|(i, l)| {
                    let next = all.get(i + 1).copied().unwrap_or("");
                    if **l == "#[cfg(test)]" && ["mod ", "pub(crate) mod "].iter().any(|m| next.starts_with(m)) && next.ends_with('{') {
                        tests = true;
                    }
                    let keep = !tests;
                    tests &= **l != "}";
                    keep
                });
                let lines = kept
                    .filter(|(_, l)| !l.trim_start().starts_with("//"))
                    .map(|(i, l)| (i + 1, l.to_string()))
                    .collect();
                out.insert(p.strip_prefix(&crates).unwrap().display().to_string(), lines);
            }
        }
    }
    assert!(out.len() > 30);
    // every crate of the workspace is in this folder and was read
    let workspace = std::fs::read_to_string(crates.parent().unwrap().join("Cargo.toml")).unwrap();
    let members = workspace.split("members = [").nth(1).and_then(|m| m.split(']').next()).expect("members");
    for m in members.split(',').map(|m| m.trim().trim_matches('"')).filter(|m| !m.is_empty() && *m != "crates/*") {
        let name = m.strip_prefix("crates/").unwrap_or_else(|| panic!("{m} fica fora de crates/"));
        assert!(out.keys().any(|f| f.starts_with(&format!("{name}/src/"))), "{m} não foi lido");
    }
    assert!(out["train-runner/src/run.rs"].iter().any(|(_, l)| l.starts_with("pub fn start(")), "run.rs não foi lido inteiro");
    out
}

/// Lines with any of `what`, per file.
fn uses<'a>(code: &'a Code, what: &[&str]) -> BTreeMap<&'a str, Vec<String>> {
    let found = |lines: &[(usize, String)]| -> Vec<String> {
        lines.iter().filter(|(_, l)| what.iter().any(|w| l.contains(w))).map(|(n, l)| format!("{n}: {}", l.trim())).collect()
    };
    code.iter().map(|(f, lines)| (f.as_str(), found(lines))).filter(|(_, v)| !v.is_empty()).collect()
}

/// Every file with one of these must be in `known` with that many lines; more or fewer is a change to review.
fn same(got: BTreeMap<&str, Vec<String>>, known: &[(&str, usize, &str)], rule: &str) {
    for (file, lines) in &got {
        let n = known.iter().find(|(f, ..)| f == file).map_or(0, |(_, n, _)| *n);
        assert_eq!(lines.len(), n, "{file}: {rule}\n{}", lines.join("\n"));
    }
    for (file, n, _) in known {
        assert!(got.contains_key(file), "{file} já não tem as {n} linhas da lista: tire-o dela");
    }
}

/// The code that handles runs, and what its plain reads are of. None is a file an isolated process can write.
const PLAIN_READS: &[(&str, usize, &str)] = &[
    ("kalango-train-app/src/cycle.rs", 2, "as listas de conjuntos exportados e de execuções"),
    ("train-cli/src/cycle.rs", 1, "o trabalho que a pessoa deu"),
    ("train-export/src/frozen.rs", 1, "os arquivos da avaliação congelada, da pasta de dados da pessoa"),
    ("train-export/src/registry.rs", 13, "o registro, a trava e o diário dele, os modelos que já são dele e o atalho do agente"),
    ("train-export/src/sizes.rs", 1, "o tamanho dos pesos do modelo base, só os metadados"),
    ("train-runner/src/code.rs", 5, "cache do Hugging Face e as cópias privadas"),
    ("train-runner/src/consent.rs", 5, "dados e recompensas da pessoa"),
    ("train-runner/src/env.rs", 6, "a ferramenta instalada"),
    ("train-runner/src/files.rs", 6, "a leitura com limite de arquivos da pessoa, a cópia privada conferida e a lista de pastas"),
    ("train-runner/src/inputs.rs", 3, "dados da pessoa e as cópias privadas"),
    ("train-runner/src/installed.rs", 3, "o ambiente instalado, que nenhuma execução escreve"),
    ("train-runner/src/isolated.rs", 3, "/proc e cgroup"),
    ("train-runner/src/own.rs", 1, "se a pasta escolhida está vazia, antes de mexer nela"),
    ("train-runner/src/run.rs", 3, "cartão dos dados e recompensas da pessoa, conferidas, e /proc"),
    ("train-runner/src/sandbox.rs", 5, "a política, /proc e /sys"),
];

#[test]
fn what_a_run_wrote_is_read_only_through_output() {
    let code = code();
    let plain =
        ["fs::read(", "fs::read_to_string", "File::open", "OpenOptions", "fs::copy", "fs::rename", "read_dir(", "sha256_file(", "Mmap"];
    let mut got = uses(&code, &plain);
    let runs = |f: &str| f.starts_with("train-runner/") || f.starts_with("train-export/") || f.ends_with("/cycle.rs");
    got.retain(|f, _| runs(f) && *f != "train-runner/src/output.rs");
    same(got, PLAIN_READS, "leitura direta; o que uma execução escreveu se lê por train_runner::output");
    // and nobody else names the files of a run, but the list of places that INGEST §4c is checked against
    let names = ["treino.log", "metricas.json", "trainer_state.json", "avaliacao.log", "exportar.log", "adapter_config.json"];
    let outside: Vec<&str> = uses(&code, &names).into_keys().filter(|f| !runs(f) && *f != "kalango-train-app/src/places.rs").collect();
    assert!(outside.is_empty(), "{outside:?}");
}

/// The same for writing, moving and deleting. None is in a folder an isolated process can write.
const PLAIN_WRITES: &[(&str, usize, &str)] = &[
    ("kalango-train-app/src/cycle.rs", 1, "a pasta das execuções"),
    ("train-export/src/registry.rs", 15, "a pasta do registro, a trava, o modelo guardado antes de trocar e o atalho do modelo em uso"),
    ("train-runner/src/files.rs", 4, "a cópia privada e a lista de pastas"),
    ("train-runner/src/isolated.rs", 1, "cgroup.kill"),
];

#[test]
fn where_a_run_writes_the_app_writes_only_through_output() {
    let code = code();
    let plain = [
        "fs::write(", "File::create", "File::options", "create_dir", "DirBuilder", "remove_file(", "remove_dir", "fs::rename", "fs::copy",
        "hard_link", "fs::symlink(", "set_permissions", "create_new(", "set_len(", "libc::rename", "libc::unlink", "libc::chmod",
        "libc::mkdir", "create(true)",
    ];
    let mut got = uses(&code, &plain);
    let runs = |f: &str| f.starts_with("train-runner/") || f.starts_with("train-export/") || f.ends_with("/cycle.rs");
    got.retain(|f, _| runs(f) && *f != "train-runner/src/output.rs");
    same(got, PLAIN_WRITES, "escrita direta; onde uma execução escreve se mexe por train_runner::output");
}

/// Merging an adapter and calling a reward are the trainer's, inside the isolation: no Rust of ours does
/// either. `launcher.py`, which merges an adapter outside a training, is only ever run by `isolated::start`.
#[test]
fn no_code_of_ours_merges_an_adapter_or_calls_a_reward() {
    let code = code();
    let what = ["merge_and_", "PeftModel", "merge_adapter", "add_weighted_adapter", "load_adapter", "rewards.funcs", "resolve_reward"];
    let found = uses(&code, &what);
    assert!(found.is_empty(), "{found:?}");
}

/// Every line of the product that deletes or replaces a file, in all crates, and why what goes is ours. A folder is
/// deleted only by `train_runner::own`, from its record; `Output` refuses anywhere else.
const DELETES: &[(&str, usize, &str)] = &[
    ("kalango-train-app/src/actions.rs", 3, "a exportação que falhou, num arquivo que não existia"),
    ("kalango-train-app/src/capture.rs", 1, "só na compilação das capturas de tela: o arquivo que o script pediu"),
    ("kalango-train-app/src/compose.rs", 2, "um arquivo da pasta de dados: o novo, com o número do processo no nome, e o anterior dele"),
    ("kalango-train-app/src/evals.rs", 4, "os registros das avaliações, na pasta delas dentro da de dados: o novo, o anterior e os ilegíveis"),
    ("kalango-train-app/src/export.rs", 3, "a cópia que falhou, num arquivo que não existia, e do adaptador só o que ele mesmo pôs ali"),
    ("kalango-train-app/src/queue.rs", 1, "a fila ilegível ganha outro nome, na pasta de dados; nada é apagado"),
    ("kalango-train-app/src/remote.rs", 1, "a pasta criada na linha de cima, quando o gerador falha"),
    ("train-export/src/gguf.rs", 2, "a oficina da exportação, pelo registro (o GGUF só vai para um nome livre)"),
    ("train-export/src/registry.rs", 7, "o modelo guardado antes de trocar, o modelo adotado e o candidato para nomes livres, o registro lido antes, o atalho só se for do registro"),
    ("train-export/src/serve.rs", 1, "o soquete que o servidor iniciado aqui criou"),
    ("train-ingest/src/alive.rs", 2, "o arquivo novo, e a hora anterior na pasta de dados"),
    ("train-ingest/src/daemon.rs", 1, "o soquete que este serviço criou"),
    ("train-ingest/src/pause.rs", 1, "a marca de pausa, um arquivo vazio na pasta de dados"),
    ("train-ingest/src/server.rs", 1, "um soquete a que ninguém responde, no endereço do serviço, numa pasta 0700"),
    ("train-store/src/config.rs", 2, "o arquivo novo, e a configuração anterior na pasta de dados"),
    ("train-store/src/lib.rs", 1, "a cópia de segurança que falhou, num arquivo que não existia"),
    ("train-runner/src/files.rs", 2, "a lista de pastas, na pasta de dados, com a trava na mão"),
    ("train-runner/src/kept.rs", 1, "as saídas de uma execução com registro, quando nem os nomes se conseguem ler"),
    ("train-runner/src/isolated.rs", 1, "a HOME, os dados e a oficina de uma execução com registro"),
    ("train-runner/src/own.rs", 3, "a prova: o que o registro diz que foi criado, e uma pasta aberta por quem a fez"),
    ("train-runner/src/run.rs", 1, "os pesos fundidos, nas saídas de uma execução com registro"),
    ("train-setup/src/fetch.rs", 2, "o pacote que ele mesmo baixou, com o nome do hash, na pasta de baixados do ambiente"),
    ("train-setup/src/install.rs", 8, "pastas do ambiente, só pela prova (Own::delete)"),
];

#[test]
fn every_delete_is_of_something_this_app_made() {
    let code = code();
    let deletes = ["remove_file(", "remove_dir", "fs::rename", "libc::rename", "libc::unlink", ".remove(Path", ".remove(rel", ".delete(", "dir.clear()", "unmake(", "move_to(&"];
    let mut got = uses(&code, &deletes);
    got.retain(|f, _| *f != "train-runner/src/output.rs" && *f != "train-eval/src/fake.rs");
    same(got, DELETES, "apaga ou troca um arquivo: só o que se prova que o app criou (train_runner::own)");
    // the proof is given in one place
    let proof = uses(&code, &[".made_here()", ".worked_in()", "Stand::Made }", "Stand::WorkedIn }"]);
    assert_eq!(proof.keys().copied().collect::<Vec<_>>(), ["train-runner/src/output.rs", "train-runner/src/own.rs"]);
}

/// Where a folder of the machine this is developed on may be named.
const DEVELOPED: &[(&str, usize, &str)] = &[
    ("kalango-train-app/src/sample.rs", 2, "o nome de um arquivo da pessoa, nos dados de exemplo"),
    ("kalango-train-app/src/export.rs", 1, "o exemplo de um caminho completo, num aviso: não é um caminho de ninguém"),
    ("train-runner/src/env.rs", 1, "só num binário de depuração"),
];

/// What runs on somebody else's computer looks for its tools where the system installs them: no path of the author's.
#[test]
fn no_path_of_the_author_is_in_the_product() {
    let code = code();
    let what = ["Documentos/", "/home/", "SDRustOS", "kalango-targets", ".cache/kalango-train", ".local/bin", "poc/"];
    same(uses(&code, &what), DEVELOPED, "caminho da máquina de desenvolvimento");
    let env = &code["train-runner/src/env.rs"];
    for (n, l) in env.iter().filter(|(_, l)| [".cache/kalango-train", ".local/bin"].iter().any(|w| l.contains(w))) {
        assert!(l.contains("cfg!(debug_assertions)"), "env.rs:{n}: vale também no binário entregue");
    }
}

/// Programs the product starts, and what each is.
const STARTS: &[(&str, usize, &str)] = &[
    ("kalango-train-app/src/daemon.rs", 1, "o próprio serviço do Kalango Train"),
    ("kalango-train-app/src/monitor.rs", 1, "nvidia-smi"),
    ("kalango-train-app/src/ui/settings.rs", 1, "kalangod, de uma pasta do sistema"),
    ("train-core/src/person.rs", 1, "o auxiliar que pergunta à pessoa"),
    ("train-runner/src/env.rs", 1, "systemd-run, só por isolated::start"),
    ("train-runner/src/gpu.rs", 1, "nvidia-smi"),
    ("train-runner/src/isolated.rs", 4, "o guarda do escopo, dentro do auxiliar; o serviço que vigia a execução e o systemctl"),
    ("train-setup/src/install.rs", 1, "o auxiliar que baixa e desempacota, que se isola antes de tudo"),
    ("train-runner/src/sandbox.rs", 2, "o próprio auxiliar, e nele o programa já isolado"),
];

#[test]
fn a_python_is_started_only_isolated() {
    let code = code();
    let python = uses(&code, &[".python()", "bin/python", "\"python3\"", "\"python\"", ".limited("]);
    same(
        python,
        &[
            ("train-export/src/gguf.rs", 1, "argumento do exportador isolado, que o inicia lá dentro"),
            ("train-runner/src/env.rs", 2, "onde ele fica, e se existe"),
            ("train-setup/src/unpack.rs", 2, "o nome da pasta dele dentro do pacote"),
            ("train-runner/src/isolated.rs", 3, "o único lugar, e o escopo em que tudo começa"),
        ],
        "o Python só começa por train_runner::isolated::start",
    );
    let starts = [
        "Command::new(", "Command::from(", "Subprocess", "spawn_async", "spawn_command_line", "posix_spawn", "libc::fork(", "libc::vfork(",
        "libc::exec", "libc::system(", "libc::popen(",
    ];
    same(uses(&code, &starts), STARTS, "programa novo iniciado pelo produto");
    // under no other name: an alias would hide a start from the list above
    assert!(uses(&code, &["Command as "]).is_empty());
    let start = &code["train-runner/src/isolated.rs"];
    assert!(start.iter().any(|(_, l)| l.contains(r#"["-I", "-B", "-u"]"#)));
}
