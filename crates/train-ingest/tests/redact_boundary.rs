//! Um segredo cortado na fronteira do truncamento não pode sobrar pela metade: redige o texto inteiro primeiro.
mod common;
use common::*;
use train_ingest::normalize::{normalize, NormConfig};
use train_ingest::otlp::*;

const TOKEN: &str = "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789";

fn norm_with_body(body: &str, cfg: &NormConfig) -> train_ingest::Normalized {
    let mut t = tool_span(1, 3, 1, 700, "ler");
    t.events = vec![event("kalango.tool.result", vec![kv_str("body", body)])];
    normalize(&request(res("content"), vec![root_span(1, 50), t]), cfg)
}

#[test]
fn token_straddling_the_string_cap_is_fully_redacted() {
    let cfg = NormConfig::default();
    // varre posições em que o corte cairia antes, dentro e logo depois do prefixo e do corpo do token
    for cut_offset in 0..=(TOKEN.len() + 2) {
        let pad = cfg.max_str - cut_offset.min(cfg.max_str);
        let body = format!("{}{TOKEN} cauda", "x".repeat(pad));
        let n = norm_with_body(&body, &cfg);
        let out = n.items[1].obs.output.as_deref().unwrap();
        assert!(
            !out.contains("ghp_"),
            "offset {cut_offset}: prefixo do token sobrou"
        );
        assert!(
            !out.contains("AbCdEf"),
            "offset {cut_offset}: pedaço do token sobrou"
        );
        assert!(n.stats.secrets_redacted >= 1, "offset {cut_offset}");
        assert!(out.len() <= cfg.max_str + 32);
    }
}

#[test]
fn token_straddling_a_small_cap_and_the_content_budget() {
    let cfg = NormConfig {
        max_str: 64,
        ..Default::default()
    };
    for pad in 40..70 {
        let body = format!("{}{TOKEN}", "y".repeat(pad));
        let n = norm_with_body(&body, &cfg);
        let out = n.items[1].obs.output.as_deref().unwrap();
        assert!(
            !out.contains("ghp_") && !out.contains("AbCd"),
            "pad {pad}: {out}"
        );
    }
    // vários eventos grandes até estourar o orçamento por span: o corte do orçamento também vê texto já redigido
    let mut t = tool_span(1, 3, 1, 700, "ler");
    let mut big = "z".repeat(60_000);
    big.push_str(TOKEN);
    t.events = (0..6)
        .map(|_| event("kalango.tool.result", vec![kv_str("body", &big)]))
        .collect();
    let n = normalize(
        &request(res("content"), vec![root_span(1, 50), t]),
        &NormConfig::default(),
    );
    let all = format!("{:?}", n.items);
    assert!(!all.contains("ghp_AbCd"));
}
