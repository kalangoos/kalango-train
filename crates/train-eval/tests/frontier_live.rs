//! The frontier judge against the real providers. Keys come only from `~/.config/kalango/fronteira.env`.
//!
//! A provider without a key is **skipped loudly**: its trial is reported as *ignored* with the reason in its name and
//! on stderr; it never counts as passed: its body fails, so `--include-ignored` reports it as failed, and with
//! `KALANGO_FRONTEIRA_EXIGIR=1` it is not even ignored. An unsafe key file fails every trial. With a key, the judge must pass a correct answer, fail a wrong one, and
//! record the model id it answered with. Only the synthetic repository suite is sent.

use libtest_mimic::{Arguments, Failed, Trial};
use train_eval::frontier::{live_plan, load_cloud_suite, CloudSafeModel, Keys, Provider};

fn fail(e: impl ToString) -> Failed {
    Failed::from(e.to_string())
}

fn judge_trial(p: Provider) -> Result<(), Failed> {
    let keys = Keys::load().map_err(fail)?;
    let client = keys.client(p).map_err(fail)?;
    let cases = load_cloud_suite(&train_eval::suites_dir().join("ferramentas-1.jsonl")).map_err(fail)?;
    let sc = cases.iter().find(|c| c.case().id == "exato-01").ok_or_else(|| fail("caso exato-01 ausente"))?;
    let case = sc.case();
    let want = &case.expect;
    let right = format!("{}({})", want["tool"].as_str().unwrap_or(""), want["arguments"]);
    let wrong = "arquivos__listar({\"pasta\": \"Downloads\"})";
    let good = client.judge(sc, &CloudSafeModel::fixed_text("teste-certo"), &right).map_err(fail)?;
    let bad = client.judge(sc, &CloudSafeModel::fixed_text("teste-errado"), wrong).map_err(fail)?;
    eprintln!(
        "{}: modelo {} | certo: {} {:.2} | errado: {} {:.2}",
        p.name(),
        good.model_id,
        good.pass,
        good.score,
        bad.pass,
        bad.score
    );
    if good.model_id.trim().is_empty() {
        return Err(fail("veredito sem id de modelo"));
    }
    if !good.pass || bad.pass || good.score <= bad.score {
        return Err(fail(format!("o juiz não separou certo de errado: {good:?} / {bad:?}")));
    }
    // the verdict goes to a store (temporary here) with the model id
    let d = tempfile::tempdir().map_err(fail)?;
    let mut st = train_store::Store::open(d.path()).map_err(fail)?;
    st.record_verdict(&good.to_row(1)).map_err(fail)?;
    let rows = st.verdicts("ferramentas-1").map_err(fail)?;
    if rows.len() != 1 || rows[0].model_id != good.model_id {
        return Err(fail("veredito não gravado com o id do modelo"));
    }
    Ok(())
}

/// Set (`KALANGO_FRONTEIRA_EXIGIR=1`) where the keys must exist: then a missing key is a failure, not a skip.
const REQUIRE: &str = "KALANGO_FRONTEIRA_EXIGIR";

/// The teacher (distillation): answers a synthetic case with the tool the case expects, and says which model answered.
fn teacher_trial(p: Provider) -> Result<(), Failed> {
    let keys = Keys::load().map_err(fail)?;
    let client = keys.client(p).map_err(fail)?;
    let cases = load_cloud_suite(&train_eval::suites_dir().join("ferramentas-1.jsonl")).map_err(fail)?;
    let sc = cases.iter().find(|c| c.case().id == "exato-01").ok_or_else(|| fail("caso exato-01 ausente"))?;
    let (msg, model_id) = client.teach(sc).map_err(fail)?;
    let want = sc.case().expect["tool"].as_str().unwrap_or("");
    eprintln!("{}: professor {} chamou {:?}", p.name(), model_id, msg.tool_calls.iter().map(|c| c.name.clone()).collect::<Vec<_>>());
    if model_id.trim().is_empty() {
        return Err(fail("o professor não disse o id do modelo"));
    }
    if !msg.tool_calls.iter().any(|c| c.name == want) {
        return Err(fail(format!("o professor não chamou {want}")));
    }
    Ok(())
}

fn main() {
    let args = Arguments::from_args();
    let required = std::env::var(REQUIRE).as_deref() == Ok("1");
    let keys = Keys::load();
    if let Err(e) = &keys {
        // an unsafe or unreadable key file is an error, never "no key, skipped"
        eprintln!("FRONTEIRA: {e}");
    }
    let trials = live_plan(&keys, required)
        .into_iter()
        .map(|t| {
            let ignored = t.ignored;
            let trial = match t.fails_with {
                Some(why) => {
                    eprintln!("{why}");
                    Trial::test(t.name, move || Err(fail(why.clone())))
                }
                None => {
                    let p = t.provider;
                    let body: fn(Provider) -> Result<(), Failed> = if t.role == "juiz" { judge_trial } else { teacher_trial };
                    Trial::test(t.name, move || body(p))
                }
            };
            trial.with_ignored_flag(ignored)
        })
        .collect();
    libtest_mimic::run(&args, trials).exit();
}
