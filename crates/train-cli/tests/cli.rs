//! Teste de fumaça do binário `kalango-train`, com pastas isoladas (nunca toca a pasta pessoal real).
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_kalango-train")
}

struct Env {
    dir: tempfile::TempDir,
}

impl Env {
    fn new() -> Self {
        Env {
            dir: tempfile::tempdir().unwrap(),
        }
    }
    fn data(&self) -> PathBuf {
        self.dir.path().join("data")
    }
    fn cmd(&self, args: &[&str]) -> Command {
        let mut c = Command::new(bin());
        c.env_clear()
            .env("XDG_DATA_HOME", self.data())
            .env("XDG_RUNTIME_DIR", self.dir.path().join("run"))
            .env("HOME", self.dir.path())
            .args(args);
        c
    }
    fn run(&self, args: &[&str]) -> Output {
        self.cmd(args).output().unwrap()
    }
    fn ok(&self, args: &[&str]) -> String {
        let o = self.run(args);
        assert!(
            o.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8(o.stdout).unwrap()
    }
}

fn otlp_file(dir: &Path) -> PathBuf {
    let p = dir.join("req.json");
    std::fs::write(
        &p,
        serde_json::json!({"resourceSpans":[{"resource":{"attributes":[
          {"key":"kalango.schema_version","value":{"intValue":1}}]},
          "scopeSpans":[{"spans":[
          {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"b7ad6b7169203331","name":"kalango.turn",
           "startTimeUnixNano":"1760000000000000000","endTimeUnixNano":"1760000002000000000",
           "attributes":[{"key":"kalango.session.id","value":{"stringValue":"s-1"}}]},
          {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"00f067aa0ba902b7","parentSpanId":"b7ad6b7169203331",
           "name":"chat lfm3","startTimeUnixNano":"1760000000100000000","endTimeUnixNano":"1760000001000000000",
           "attributes":[{"key":"gen_ai.operation.name","value":{"stringValue":"chat"}},
                         {"key":"gen_ai.request.model","value":{"stringValue":"lfm3-1.7b"}},
                         {"key":"gen_ai.usage.input_tokens","value":{"intValue":"812"}},
                         {"key":"gen_ai.usage.output_tokens","value":{"intValue":"64"}}]}]}]}]})
        .to_string(),
    )
    .unwrap();
    p
}

#[test]
fn full_cli_flow() {
    let e = Env::new();
    let out = e.ok(&["init"]);
    assert!(out.contains("pronto"));
    assert_eq!(
        std::fs::metadata(e.data().join("kalango/train"))
            .unwrap()
            .mode()
            & 0o777,
        0o700
    );
    assert_eq!(
        std::fs::metadata(e.data().join("kalango/train/train.db"))
            .unwrap()
            .mode()
            & 0o777,
        0o600
    );

    let f = otlp_file(e.dir.path());
    let out = e.ok(&["ingest", f.to_str().unwrap()]);
    assert!(out.contains("2 observações"), "{out}");

    let ls = e.ok(&["traces", "ls"]);
    assert!(
        ls.contains("kalango.turn") && ls.contains("lfm3-1.7b") && ls.contains("812/64"),
        "{ls}"
    );
    let json: serde_json::Value =
        serde_json::from_str(&e.ok(&["traces", "ls", "--json", "--model", "lfm3-1.7b"])).unwrap();
    assert_eq!(json["rows"].as_array().unwrap().len(), 1);
    assert_eq!(e.ok(&["traces", "ls", "--tool", "inexistente"]).trim(), "");
    let show = e.ok(&["traces", "show", "0af7651916"]);
    assert!(
        show.contains("[GENERATION] chat lfm3") && show.contains("tokens=812/64"),
        "{show}"
    );
    assert!(!e.run(&["traces", "show", "ffffff"]).status.success());
    assert!(
        !e.run(&["traces", "show", "ab"]).status.success(),
        "prefixo curto demais"
    );

    let stats: serde_json::Value = serde_json::from_str(&e.ok(&["stats", "--json"])).unwrap();
    assert_eq!(stats["totals"]["traces"], 1);
    assert_eq!(stats["paused"], false);

    // pausa: nada novo é gravado
    e.ok(&["pause"]);
    assert!(e.ok(&["ingest", f.to_str().unwrap()]).contains("pausada"));
    assert!(e.ok(&["stats"]).contains("PAUSADA"));
    e.ok(&["resume"]);
    assert!(e.ok(&["stats"]).contains("ativa"));

    // exportação: 0600, sem sobrescrever, sem conteúdo por padrão
    // pasta de saída 0700: o armazém recusa gravar em pastas com escrita de grupo/outros
    let outdir = e.dir.path().join("saidas");
    std::fs::create_dir(&outdir).unwrap();
    std::fs::set_permissions(&outdir, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
    let out_file = outdir.join("saida.jsonl");
    e.ok(&[
        "export",
        "--format",
        "jsonl",
        "--out",
        out_file.to_str().unwrap(),
    ]);
    assert_eq!(std::fs::metadata(&out_file).unwrap().mode() & 0o777, 0o600);
    assert!(!e
        .run(&[
            "export",
            "--format",
            "jsonl",
            "--out",
            out_file.to_str().unwrap()
        ])
        .status
        .success());
    let lf = e.ok(&["export", "--format", "langfuse", "--out", "-"]);
    assert!(lf.contains("langfuse-export") && lf.contains("\"traces\""));

    // importação em outro armazém: tudo entra como externo
    let e2 = Env::new();
    let out = e2.ok(&["import", out_file.to_str().unwrap()]);
    assert!(
        out.contains("1 rastros") && out.contains("external:file"),
        "{out}"
    );
    let ls2 = e2.ok(&["traces", "ls", "--tainted"]);
    assert!(ls2.contains("external:file"), "{ls2}");
    assert_eq!(e2.ok(&["traces", "ls", "--clean"]).trim(), "");

    // backup
    let bk = outdir.join("bk.db");
    e.ok(&["backup", bk.to_str().unwrap()]);
    assert_eq!(std::fs::metadata(&bk).unwrap().mode() & 0o777, 0o600);

    // retenção: o rastro é de 2025, com 1 dia de guarda sai
    let out = e.ok(&["retention", "run", "--days", "1"]);
    assert!(out.contains("1 apagados por idade"), "{out}");
    assert_eq!(e.ok(&["traces", "ls"]).trim(), "");
}

#[test]
fn daemon_starts_receives_and_stops_cleanly_on_sigterm() {
    let e = Env::new();
    let sock = e.dir.path().join("run/kalango/traind.sock");
    let mut child = e
        .cmd(&["daemon", "--no-retention"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let t = Instant::now();
    // (30 s: the debug binary next to five other tests on a loaded machine took more than 10 s to open the socket;
    // this checks that it starts, not how fast)
    while !sock.exists() {
        assert!(
            t.elapsed() < Duration::from_secs(30),
            "o socket não apareceu"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(std::fs::metadata(&sock).unwrap().mode() & 0o777, 0o600);
    let body = std::fs::read(otlp_file(e.dir.path())).unwrap();
    let mut s = UnixStream::connect(&sock).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(
        format!("POST /v1/traces HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len())
            .as_bytes(),
    )
    .unwrap();
    s.write_all(&body).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    // SIGTERM: o daemon grava o que restou e sai com 0
    // SAFETY: kill com o pid de um filho nosso.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let t = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        assert!(
            t.elapsed() < Duration::from_secs(10),
            "o daemon não encerrou"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "{status:?}");
    assert!(!sock.exists());
    let ls = e.ok(&["traces", "ls"]);
    assert!(ls.contains("kalango.turn"), "{ls}");
    let stats = e.ok(&["stats"]);
    assert!(stats.contains("received_requests = 1"), "{stats}");
    // sem XDG_RUNTIME_DIR nem override, o daemon recusa subir (nunca cai para /tmp)
    let o = Command::new(bin())
        .env_clear()
        .env("XDG_DATA_HOME", e.data())
        .args(["daemon"])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("XDG_RUNTIME_DIR"));
}

#[test]
fn a_closed_pipe_ends_quietly_and_times_say_their_zone() {
    use std::os::fd::FromRawFd;
    let e = Env::new();
    e.ok(&["init"]);
    let f = otlp_file(e.dir.path());
    e.ok(&["ingest", f.to_str().unwrap()]);
    // horas com zona explícita (UTC rotulado)
    let ls = e.ok(&["traces", "ls"]);
    assert!(ls.contains("2025-10-09 08:53:20 UTC"), "{ls}");
    assert!(e.ok(&["traces", "show", "0af7651916"]).contains("UTC"));

    // o leitor fecha o cano antes de a saída ser escrita: SIGPIPE/EPIPE nunca vira pânico
    for args in [
        &["stats"][..],
        &["traces", "ls"],
        &["traces", "show", "0af7651916"],
        &["stats", "--json"],
    ] {
        let mut fds = [0i32; 2];
        // SAFETY: `pipe` preenche o vetor com dois descritores novos; o de leitura é fechado e o de escrita vira
        // a saída padrão do filho.
        let out = unsafe {
            assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
            libc::close(fds[0]);
            std::process::Stdio::from(std::fs::File::from_raw_fd(fds[1]))
        };
        let o = e
            .cmd(args)
            .stdout(out)
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(
            !err.contains("panicked") && !err.contains("Broken pipe"),
            "{args:?}: {err}"
        );
        assert_ne!(o.status.code(), Some(101), "{args:?}");
    }
}

#[test]
fn show_links_tool_results_to_their_tool_spans() {
    let e = Env::new();
    let call = "call_0123456789abcdef";
    let doc = serde_json::json!({"resourceSpans":[{"resource":{"attributes":[
      {"key":"kalango.schema_version","value":{"intValue":1}},
      {"key":"kalango.privacy.mode","value":{"stringValue":"metadata"}}]},
      "scopeSpans":[{"spans":[
      {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"b7ad6b7169203331","name":"kalango.turn",
       "startTimeUnixNano":"1760000000000000000","endTimeUnixNano":"1760000002000000000"},
      {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"00f067aa0ba902b7","parentSpanId":"b7ad6b7169203331",
       "name":"execute_tool arquivos.ler","startTimeUnixNano":"1760000000100000000","endTimeUnixNano":"1760000000200000000",
       "attributes":[{"key":"gen_ai.operation.name","value":{"stringValue":"execute_tool"}},
                     {"key":"kalango.tool.name","value":{"stringValue":"arquivos.ler"}},
                     {"key":"kalango.tool.level","value":{"stringValue":"usuario"}},
                     {"key":"kalango.tool.read_only","value":{"boolValue":true}},
                     {"key":"kalango.provenance","value":{"stringValue":"external:file"}},
                     {"key":"gen_ai.tool.call.id","value":{"stringValue": call}}]},
      {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"53995c3f42cd8ad8","parentSpanId":"b7ad6b7169203331",
       "name":"chat lfm3","startTimeUnixNano":"1760000000300000000","endTimeUnixNano":"1760000001000000000",
       "attributes":[{"key":"gen_ai.operation.name","value":{"stringValue":"chat"}},
                     {"key":"gen_ai.request.model","value":{"stringValue":"lfm3-1.7b"}}],
       "events":[{"name":"gen_ai.tool.message","timeUnixNano":"1760000000350000000","attributes":[
                  {"key":"content","value":{"stringValue":"texto do arquivo"}},
                  {"key":"kalango.tool.call.id","value":{"stringValue": call}}]}]}]}]}]});
    let f = e.dir.path().join("r.json");
    std::fs::write(&f, doc.to_string()).unwrap();
    e.ok(&["ingest", f.to_str().unwrap()]);
    let show = e.ok(&["traces", "show", "0af7651916"]);
    assert!(show.contains(&format!("chamada={call}")), "{show}");
    assert!(
        show.contains(&format!(
            "recebeu o resultado de arquivos.ler (00f067) [{call}]"
        )),
        "{show}"
    );
    assert!(show.contains("resultado usado por chat lfm3-1.7b #1"), "{show}");
    // o texto do resultado nunca foi guardado (modo só metadados)
    assert!(!show.contains("texto do arquivo"));
    let json: serde_json::Value =
        serde_json::from_str(&e.ok(&["traces", "show", "0af7651916", "--json"])).unwrap();
    assert_eq!(json["tool_links"].as_array().unwrap().len(), 1);
    assert_eq!(json["tool_links"][0]["call_id"], call);
}

#[test]
fn show_names_each_consuming_model_call_distinctly() {
    let e = Env::new();
    let call = "call_0123456789abcdef";
    let chat = |span: &str, start: u64| {
        serde_json::json!({"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":span,"parentSpanId":"b7ad6b7169203331",
          "name":"chat lfm3","startTimeUnixNano":start.to_string(),"endTimeUnixNano":(start + 1_000_000).to_string(),
          "attributes":[{"key":"gen_ai.operation.name","value":{"stringValue":"chat"}},
                        {"key":"gen_ai.request.model","value":{"stringValue":"lfm3-1.7b"}}],
          "events":[{"name":"gen_ai.tool.message","timeUnixNano":"1","attributes":[
                     {"key":"kalango.tool.call.id","value":{"stringValue": call}}]}]})
    };
    let doc = serde_json::json!({"resourceSpans":[{"resource":{"attributes":[
      {"key":"kalango.schema_version","value":{"intValue":1}},
      {"key":"kalango.privacy.mode","value":{"stringValue":"metadata"}}]},
      "scopeSpans":[{"spans":[
      {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"b7ad6b7169203331","name":"kalango.turn",
       "startTimeUnixNano":"1760000000000000000","endTimeUnixNano":"1760000005000000000"},
      {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"00f067aa0ba902b7","parentSpanId":"b7ad6b7169203331",
       "name":"execute_tool arquivos.listar","startTimeUnixNano":"1760000000100000000","endTimeUnixNano":"1760000000200000000",
       "attributes":[{"key":"gen_ai.operation.name","value":{"stringValue":"execute_tool"}},
                     {"key":"kalango.tool.name","value":{"stringValue":"arquivos.listar"}},
                     {"key":"kalango.provenance","value":{"stringValue":"tool_local"}},
                     {"key":"gen_ai.tool.call.id","value":{"stringValue": call}}]},
      chat("53995c3f42cd8ad8", 1_760_000_001_000_000_000u64),
      chat("a1b2c3d4e5f60718", 1_760_000_003_500_000_000u64)]}]}]});
    let f = e.dir.path().join("dois.json");
    std::fs::write(&f, doc.to_string()).unwrap();
    e.ok(&["ingest", f.to_str().unwrap()]);
    let show = e.ok(&["traces", "show", "0af7651916"]);
    let used: Vec<&str> = show
        .lines()
        .filter(|l| l.contains("resultado usado por"))
        .collect();
    assert_eq!(used.len(), 2, "{show}");
    assert_ne!(
        used[0].trim(),
        used[1].trim(),
        "as duas linhas têm de se distinguir:\n{show}"
    );
    assert!(
        used[0].contains("#1") && used[0].contains("+1.00 s") && used[0].contains("53995c"),
        "{}",
        used[0]
    );
    assert!(
        used[1].contains("#2") && used[1].contains("+3.50 s") && used[1].contains("a1b2c3"),
        "{}",
        used[1]
    );
    // o lado do consumidor também diz de qual ferramenta (com id curto do span)
    assert!(
        show.lines()
            .any(|l| l.contains("recebeu o resultado de arquivos.listar (00f067)")),
        "{show}"
    );
}

#[test]
fn show_says_how_many_pasted_stretches() {
    let e = Env::new();
    let doc = serde_json::json!({"resourceSpans":[{"resource":{"attributes":[
      {"key":"kalango.schema_version","value":{"intValue":1}},
      {"key":"kalango.privacy.mode","value":{"stringValue":"metadata"}}]},
      "scopeSpans":[{"spans":[
      {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"b7ad6b7169203331","name":"kalango.turn",
       "startTimeUnixNano":"1760000000000000000","endTimeUnixNano":"1760000002000000000",
       "attributes":[{"key":"kalango.provenance","value":{"stringValue":"external:paste"}},
                     {"key":"kalango.paste.ranges","value":{"stringValue":"[[0,12],[30,40]]"}}]}]}]}]});
    let f = e.dir.path().join("p.json");
    std::fs::write(&f, doc.to_string()).unwrap();
    e.ok(&["ingest", f.to_str().unwrap()]);
    let show = e.ok(&["traces", "show", "0af7651916"]);
    assert!(show.contains("colado: 2 trechos"), "{show}");
    assert!(show.contains("external:paste"), "{show}");
    // in another language the line follows it
    let o = e.cmd(&["traces", "show", "0af7651916"]).env("LANGUAGE", "en_US").output().unwrap();
    let en = String::from_utf8_lossy(&o.stdout);
    assert!(en.contains("pasted: 2 passages") && !en.contains("colado"), "{en}");
}

/// Approving refuses without a person at a real terminal: piped input, and a terminal faked by `script`. The item
/// is never shown and nothing changes.
#[test]
fn approving_refuses_a_script_and_a_faked_terminal() {
    let e = Env::new();
    let piped = e.cmd(&["curadoria", "aprovar", "qualquer"]).stdin(Stdio::piped()).output().unwrap();
    assert!(!piped.status.success());
    assert!(String::from_utf8_lossy(&piped.stderr).contains("terminal"), "{}", String::from_utf8_lossy(&piped.stderr));
    // util-linux `script` gives the command a real pty; it must still be refused
    let script = Path::new("/usr/bin/script");
    assert!(script.exists(), "util-linux script ausente: o teste do terminal falso não pode rodar");
    let mut c = Command::new(script);
    c.env_clear()
        .env("XDG_DATA_HOME", e.data())
        .env("XDG_RUNTIME_DIR", e.dir.path().join("run"))
        .env("HOME", e.dir.path())
        .env("PATH", "/usr/bin:/bin")
        .args(["-qec", &format!("exec {} curadoria aprovar qualquer < /dev/tty", bin()), "/dev/null"])
        .stdin(Stdio::null());
    let o = c.output().unwrap();
    let all = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(!o.status.success(), "aprovou sob script: {all}");
    assert!(all.contains("terminal que ela abriu") || all.contains("primeiro plano"), "{all}");
    assert!(!all.contains("Digite"), "pediu a confirmação sob script: {all}");
}

/// The cloud judge: a suite outside the pinned list is refused before any model runs, and so is a model of unknown
/// provenance (`--modelo`), whose answers could repeat the person's data.
#[test]
fn the_cloud_judge_refuses_unpinned_suites_and_unknown_models_first() {
    let e = Env::new();
    let f = e.dir.path().join("suite.jsonl");
    std::fs::write(&f, "{\"id\":\"x\",\"category\":\"no_call\",\"synthetic\":true,\"messages\":[],\"tools\":[],\"expect\":{}}\n").unwrap();
    let o = e.run(&["avaliar", "--juiz", "anthropic", "--suite", f.to_str().unwrap(), "--modelo", "http://127.0.0.1:9"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("não está na lista"), "{}", String::from_utf8_lossy(&o.stderr));
    let o = e.run(&["avaliar", "--juiz", "anthropic", "--modelo", "http://127.0.0.1:9"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("não vão para a nuvem"), "{}", String::from_utf8_lossy(&o.stderr));
}

/// Distillation without a key: the command fails and says PULADO; nothing is queued, never an empty success.
#[test]
fn distilling_without_a_key_fails_loudly() {
    let e = Env::new();
    let o = e.run(&["destilar"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "destilar sem chave passou: {err}");
    assert!(err.contains("PULADO (SEM CHAVE)"), "{err}");
    // a prompts file outside the pinned list is refused before anything else
    let f = e.dir.path().join("meus-prompts.jsonl");
    std::fs::write(&f, "{\"id\":\"x\",\"category\":\"no_call\",\"synthetic\":true,\"messages\":[],\"tools\":[],\"expect\":{}}\n").unwrap();
    let o = e.run(&["destilar", "--prompts", f.to_str().unwrap()]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("não está na lista"), "{}", String::from_utf8_lossy(&o.stderr));
}
