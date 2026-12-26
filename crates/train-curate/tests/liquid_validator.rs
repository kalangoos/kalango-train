//! The converters' output through liquid-finetune's own validators (the code the trainer runs) and, for SFT, through
//! the real LFM3-1.7B chat template. Needs the liquid-finetune checkout with its environment and the LFM3 snapshot
//! in the Hugging Face cache, so it is `#[ignore]`:
//! `cargo test -p train-curate --test liquid_validator -- --ignored --nocapture`
//! (`KALANGO_LIQUID_FINETUNE` and `KALANGO_LFM3_SNAPSHOT` point elsewhere). CPU only.

use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use train_core::privacy::*;
use train_core::{Provenance, Taint};
use train_curate::convert::{to_jsonl, Format};
use train_curate::PiiScrubber;

fn approved(id: &str, input: String, expected: Option<String>, metadata: Value) -> Item<Approved> {
    let meta = ItemMeta {
        id: id.into(),
        source_trace: None,
        source_obs: None,
        provenance: Provenance::User,
        taint: Taint::NONE,
        split: Some("train".into()),
    };
    let person = PersonApproval::for_tests("pessoa-teste", 1, ApprovalOrigin::InteractiveCli).unwrap();
    Item::<Candidate>::new(meta, ItemContent { input, expected_output: expected, metadata })
        .scrub(&PiiScrubber::new(), 1)
        .unwrap()
        .approve(person, TaintDecision::Exclude)
        .unwrap()
}

fn tools() -> Value {
    json!([{"type":"function","function":{"name":"fluxos__planejar","description":"Cria um fluxo.","parameters":{"type":"object","properties":{"nome":{"type":"string"},"passos":{"type":"array","items":{"type":"string"}},"vezes":{"type":"integer"},"ligado":{"type":"boolean"}},"required":["nome","passos"]}}}])
}

fn call(n: u32) -> Value {
    let args = json!({"nome": format!("Fluxo {n}"), "passos": ["Abrir a agenda", "Abrir o e-mail"], "vezes": n, "ligado": n.is_multiple_of(2)});
    json!({"role":"assistant","content":"","tool_calls":[{"id": format!("call_{n}"),"type":"function","function":{"name":"fluxos__planejar","arguments": args.to_string()}}]})
}

fn write(dir: &std::path::Path, name: &str, format: Format, items: &[Item<Approved>]) {
    let (text, skipped) = to_jsonl(format, items);
    assert!(skipped.is_empty(), "{name}: {skipped:?}");
    std::fs::write(dir.join(format!("{name}.jsonl")), text).unwrap();
}

#[test]
#[ignore = "needs the liquid-finetune environment and the LFM3 snapshot (see the header)"]
fn every_converter_is_accepted_by_liquid_finetune_and_sft_renders_through_the_lfm3_template() {
    let home = PathBuf::from(std::env::var("HOME").unwrap());
    let lf = std::env::var("KALANGO_LIQUID_FINETUNE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home.join(".cache/kalango-train/liquid-finetune"));
    let python = lf.join(".venv/bin/python");
    assert!(python.is_file(), "liquid-finetune environment missing at {}", lf.display());
    let snapshot = std::env::var("KALANGO_LFM3_SNAPSHOT").map(PathBuf::from).ok().or_else(|| {
        let snaps = home.join(".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots");
        std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).next()
    });

    let d = tempfile::tempdir().unwrap();
    std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let system = json!({"role":"system","content":"Você é o assistente do KalangoOS."});

    // SFT: a plain answer, a tool call answered by the tool, then the final answer
    let mut sft = Vec::new();
    for n in 1..=3u32 {
        let user = json!({"role":"user","content": format!("Crie o fluxo {n} com agenda e e-mail")});
        let tool = json!({"role":"tool","tool_call_id": format!("call_{n}"),"content":"{\"ok\": true}"});
        let input = json!({"messages":[system, user, call(n), tool], "tools": tools()}).to_string();
        let out = json!({"role":"assistant","content": format!("Criei o fluxo {n}.")}).to_string();
        sft.push(approved(&format!("sft-{n}"), input, Some(out), json!({"kind":"sft"})));
    }
    let user = json!({"role":"user","content":"Bom dia!"});
    let input = json!({"messages":[system, user], "tools": tools()}).to_string();
    sft.push(approved("sft-texto", input, Some(json!({"role":"assistant","content":"Bom dia! Como posso ajudar?"}).to_string()), json!({"kind":"sft"})));
    write(d.path(), "sft", Format::Sft, &sft);

    // DPO: the person's edit is chosen, the model's answer is rejected
    let prompt = json!([system, {"role":"user","content":"Crie o fluxo Manhã"}]).to_string();
    let chosen = json!([call(1), {"role":"tool","tool_call_id":"call_1","content":"{\"ok\": true}"}, {"role":"assistant","content":"Criei o fluxo Manhã."}]);
    let dpo = vec![approved(
        "dpo-1",
        prompt.clone(),
        Some(chosen.to_string()),
        json!({"kind":"dpo","rejected": json!({"role":"assistant","content":"Não sei fazer isso."}).to_string()}),
    )];
    write(d.path(), "dpo", Format::Dpo, &dpo);

    // KTO: an approved call and a denied one (more than one row: KTO needs a batch above 1)
    // KTO: text answers the person liked or not (more than one row: KTO needs a batch above 1). A tool call in a KTO
    // completion is refused by liquid-finetune f773cb7 (it reads <tool_call> as Qwen's there): our converter refuses
    // it first, with that reason, instead of writing a file the trainer rejects.
    let kto = vec![
        approved("kto-1", prompt.clone(), Some(json!({"role":"assistant","content":"Criei o fluxo Manhã com dois passos."}).to_string()), json!({"kind":"kto","label": true})),
        approved("kto-2", prompt.clone(), Some(json!({"role":"assistant","content":"Não consigo criar fluxos."}).to_string()), json!({"kind":"kto","label": false})),
    ];
    write(d.path(), "kto", Format::Kto, &kto);
    let with_call = approved("kto-3", prompt.clone(), Some(call(2).to_string()), json!({"kind":"kto","label": true}));
    let (_, refused) = to_jsonl(Format::Kto, &[with_call]);
    assert!(matches!(refused[0].1, train_curate::convert::RowError::KtoToolCall), "{refused:?}");

    let retrieval = vec![approved(
        "ret-1",
        "como criar um fluxo".into(),
        Some("Fluxos são sequências de passos que o sistema executa.".into()),
        json!({"kind":"retrieval","negative":"A calculadora faz contas."}),
    )];
    write(d.path(), "retrieval", Format::Retrieval, &retrieval);

    let grpo = vec![approved(
        "grpo-1",
        prompt,
        Some("Fluxo Manhã".into()),
        json!({"kind":"grpo","reward_columns":{"expected_tool":"fluxos__planejar"}}),
    )];
    write(d.path(), "grpo", Format::Grpo, &grpo);

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testes/liquid/validar.py");
    let mut cmd = Command::new(&python);
    cmd.current_dir(&lf).arg(&script).arg(d.path()).env("CUDA_VISIBLE_DEVICES", "").env("HF_HUB_OFFLINE", "1");
    match &snapshot {
        Some(s) => {
            cmd.arg(s);
        }
        None => eprintln!("PULADO: sem o snapshot do LFM3-1.7B no cache HF; só o validador roda, não o template"),
    }
    let out = cmd.output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    eprintln!("{text}");
    assert!(out.status.success(), "liquid-finetune recusou:\n{text}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(text.trim_end().ends_with("ok"));
}
