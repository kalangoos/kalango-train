//! Esquema OTLP (traces) escrito à mão com `prost` (sem `protoc`), e o leitor da forma JSON do OTLP/HTTP.
//!
//! Só os campos de que precisamos; o resto é ignorado pelo decodificador (campos desconhecidos são pulados).

use prost::Message;
use serde_json::Value;

#[derive(Clone, PartialEq, Message)]
pub struct ExportTraceServiceRequest {
    #[prost(message, repeated, tag = "1")]
    pub resource_spans: Vec<ResourceSpans>,
}

#[derive(Clone, PartialEq, Message)]
pub struct ExportTraceServiceResponse {
    #[prost(message, optional, tag = "1")]
    pub partial_success: Option<ExportTracePartialSuccess>,
}

#[derive(Clone, PartialEq, Message)]
pub struct ExportTracePartialSuccess {
    #[prost(int64, tag = "1")]
    pub rejected_spans: i64,
    #[prost(string, tag = "2")]
    pub error_message: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct ResourceSpans {
    #[prost(message, optional, tag = "1")]
    pub resource: Option<Resource>,
    #[prost(message, repeated, tag = "2")]
    pub scope_spans: Vec<ScopeSpans>,
}

#[derive(Clone, PartialEq, Message)]
pub struct Resource {
    #[prost(message, repeated, tag = "1")]
    pub attributes: Vec<KeyValue>,
}

#[derive(Clone, PartialEq, Message)]
pub struct ScopeSpans {
    #[prost(message, repeated, tag = "2")]
    pub spans: Vec<Span>,
}

#[derive(Clone, PartialEq, Message)]
pub struct Span {
    #[prost(bytes = "vec", tag = "1")]
    pub trace_id: Vec<u8>,
    #[prost(bytes = "vec", tag = "2")]
    pub span_id: Vec<u8>,
    #[prost(bytes = "vec", tag = "4")]
    pub parent_span_id: Vec<u8>,
    #[prost(string, tag = "5")]
    pub name: String,
    #[prost(int32, tag = "6")]
    pub kind: i32,
    #[prost(fixed64, tag = "7")]
    pub start_time_unix_nano: u64,
    #[prost(fixed64, tag = "8")]
    pub end_time_unix_nano: u64,
    #[prost(message, repeated, tag = "9")]
    pub attributes: Vec<KeyValue>,
    #[prost(message, repeated, tag = "11")]
    pub events: Vec<SpanEvent>,
    #[prost(message, optional, tag = "15")]
    pub status: Option<Status>,
}

#[derive(Clone, PartialEq, Message)]
pub struct SpanEvent {
    #[prost(fixed64, tag = "1")]
    pub time_unix_nano: u64,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(message, repeated, tag = "3")]
    pub attributes: Vec<KeyValue>,
}

#[derive(Clone, PartialEq, Message)]
pub struct Status {
    #[prost(string, tag = "2")]
    pub message: String,
    /// 0 unset, 1 ok, 2 error
    #[prost(int32, tag = "3")]
    pub code: i32,
}

#[derive(Clone, PartialEq, Message)]
pub struct KeyValue {
    #[prost(string, tag = "1")]
    pub key: String,
    #[prost(message, optional, tag = "2")]
    pub value: Option<AnyValue>,
}

#[derive(Clone, PartialEq, Message)]
pub struct AnyValue {
    #[prost(oneof = "any_value::Value", tags = "1, 2, 3, 4, 5, 6, 7")]
    pub value: Option<any_value::Value>,
}

pub mod any_value {
    use super::{ArrayValue, KeyValueList};
    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum Value {
        #[prost(string, tag = "1")]
        StringValue(String),
        #[prost(bool, tag = "2")]
        BoolValue(bool),
        #[prost(int64, tag = "3")]
        IntValue(i64),
        #[prost(double, tag = "4")]
        DoubleValue(f64),
        #[prost(message, tag = "5")]
        ArrayValue(ArrayValue),
        #[prost(message, tag = "6")]
        KvlistValue(KeyValueList),
        #[prost(bytes, tag = "7")]
        BytesValue(Vec<u8>),
    }
}

#[derive(Clone, PartialEq, Message)]
pub struct ArrayValue {
    #[prost(message, repeated, tag = "1")]
    pub values: Vec<AnyValue>,
}

#[derive(Clone, PartialEq, Message)]
pub struct KeyValueList {
    #[prost(message, repeated, tag = "1")]
    pub values: Vec<KeyValue>,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    #[error("protobuf inválido: {0}")]
    Proto(String),
    #[error("JSON inválido: {0}")]
    Json(String),
}

pub fn decode_protobuf(body: &[u8]) -> Result<ExportTraceServiceRequest, DecodeError> {
    ExportTraceServiceRequest::decode(body).map_err(|e| DecodeError::Proto(e.to_string()))
}

pub fn decode_json(body: &[u8]) -> Result<ExportTraceServiceRequest, DecodeError> {
    let v: Value = serde_json::from_slice(body).map_err(|e| DecodeError::Json(e.to_string()))?;
    request_from_json(&v)
}

// ------------------------------------------------------------------ JSON do OTLP (tolerante)

fn key<'a>(v: &'a Value, camel: &str, snake: &str) -> Option<&'a Value> {
    v.get(camel).or_else(|| v.get(snake))
}

fn arr<'a>(v: &'a Value, camel: &str, snake: &str) -> impl Iterator<Item = &'a Value> {
    key(v, camel, snake)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    if !b.len().is_multiple_of(2) || b.len() > 64 {
        return Vec::new();
    }
    let nib = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let mut out = Vec::with_capacity(b.len() / 2);
    for p in b.chunks(2) {
        match (nib(p[0]), nib(p[1])) {
            (Some(h), Some(l)) => out.push(h << 4 | l),
            _ => return Vec::new(),
        }
    }
    out
}

fn num_u64(v: Option<&Value>) -> u64 {
    match v {
        Some(Value::String(s)) => s.parse().unwrap_or(0),
        Some(Value::Number(n)) => n
            .as_u64()
            .or_else(|| n.as_f64().map(|f| if f > 0.0 { f as u64 } else { 0 }))
            .unwrap_or(0),
        _ => 0,
    }
}

fn num_i64(v: &Value) -> Option<i64> {
    match v {
        Value::String(s) => s.parse().ok(),
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        _ => None,
    }
}

fn any_from_json(v: &Value, depth: usize) -> AnyValue {
    use any_value::Value as V;
    if depth > 8 {
        return AnyValue {
            value: Some(V::StringValue("[too deep]".into())),
        };
    }
    let value = (|| {
        if let Some(s) = key(v, "stringValue", "string_value").and_then(Value::as_str) {
            return Some(V::StringValue(s.to_owned()));
        }
        if let Some(b) = key(v, "boolValue", "bool_value").and_then(Value::as_bool) {
            return Some(V::BoolValue(b));
        }
        if let Some(i) = key(v, "intValue", "int_value").and_then(num_i64) {
            return Some(V::IntValue(i));
        }
        if let Some(d) = key(v, "doubleValue", "double_value").and_then(Value::as_f64) {
            return Some(V::DoubleValue(d));
        }
        if let Some(a) = key(v, "arrayValue", "array_value") {
            return Some(V::ArrayValue(ArrayValue {
                values: arr(a, "values", "values")
                    .map(|x| any_from_json(x, depth + 1))
                    .collect(),
            }));
        }
        if let Some(a) = key(v, "kvlistValue", "kvlist_value") {
            return Some(V::KvlistValue(KeyValueList {
                values: kvs(a, "values", "values", depth + 1),
            }));
        }
        if let Some(s) = key(v, "bytesValue", "bytes_value").and_then(Value::as_str) {
            return Some(V::BytesValue(s.as_bytes().to_vec()));
        }
        None
    })();
    AnyValue { value }
}

fn kvs(v: &Value, camel: &str, snake: &str, depth: usize) -> Vec<KeyValue> {
    arr(v, camel, snake)
        .filter_map(|kv| {
            Some(KeyValue {
                key: kv.get("key")?.as_str()?.to_owned(),
                value: kv.get("value").map(|x| any_from_json(x, depth)),
            })
        })
        .collect()
}

fn status_code(v: Option<&Value>) -> i32 {
    match v {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) as i32,
        Some(Value::String(s)) => match s.as_str() {
            "STATUS_CODE_OK" => 1,
            "STATUS_CODE_ERROR" => 2,
            other => other.parse().unwrap_or(0),
        },
        _ => 0,
    }
}

fn span_kind(v: Option<&Value>) -> i32 {
    match v {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) as i32,
        Some(Value::String(s)) => match s.as_str() {
            "SPAN_KIND_INTERNAL" => 1,
            "SPAN_KIND_SERVER" => 2,
            "SPAN_KIND_CLIENT" => 3,
            "SPAN_KIND_PRODUCER" => 4,
            "SPAN_KIND_CONSUMER" => 5,
            other => other.parse().unwrap_or(0),
        },
        _ => 0,
    }
}

pub fn request_from_json(v: &Value) -> Result<ExportTraceServiceRequest, DecodeError> {
    if !v.is_object() {
        return Err(DecodeError::Json("a raiz precisa ser um objeto".into()));
    }
    let mut req = ExportTraceServiceRequest::default();
    for rs in arr(v, "resourceSpans", "resource_spans") {
        let resource = rs.get("resource").map(|r| Resource {
            attributes: kvs(r, "attributes", "attributes", 0),
        });
        let mut scope_spans = Vec::new();
        for ss in arr(rs, "scopeSpans", "scope_spans").chain(arr(
            rs,
            "instrumentationLibrarySpans",
            "instrumentation_library_spans",
        )) {
            let mut spans = Vec::new();
            for s in arr(ss, "spans", "spans") {
                spans.push(Span {
                    trace_id: hex_bytes(
                        key(s, "traceId", "trace_id")
                            .and_then(Value::as_str)
                            .unwrap_or(""),
                    ),
                    span_id: hex_bytes(
                        key(s, "spanId", "span_id")
                            .and_then(Value::as_str)
                            .unwrap_or(""),
                    ),
                    parent_span_id: hex_bytes(
                        key(s, "parentSpanId", "parent_span_id")
                            .and_then(Value::as_str)
                            .unwrap_or(""),
                    ),
                    name: s
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    kind: span_kind(s.get("kind")),
                    start_time_unix_nano: num_u64(key(
                        s,
                        "startTimeUnixNano",
                        "start_time_unix_nano",
                    )),
                    end_time_unix_nano: num_u64(key(s, "endTimeUnixNano", "end_time_unix_nano")),
                    attributes: kvs(s, "attributes", "attributes", 0),
                    events: arr(s, "events", "events")
                        .map(|e| SpanEvent {
                            time_unix_nano: num_u64(key(e, "timeUnixNano", "time_unix_nano")),
                            name: e
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned(),
                            attributes: kvs(e, "attributes", "attributes", 0),
                        })
                        .collect(),
                    status: s.get("status").map(|st| Status {
                        message: st
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        code: status_code(st.get("code")),
                    }),
                });
            }
            scope_spans.push(ScopeSpans { spans });
        }
        req.resource_spans.push(ResourceSpans {
            resource,
            scope_spans,
        });
    }
    Ok(req)
}

// ------------------------------------------------------------------ construtores usados em testes e no `ingest`

pub fn kv_str(k: &str, v: &str) -> KeyValue {
    KeyValue {
        key: k.into(),
        value: Some(AnyValue {
            value: Some(any_value::Value::StringValue(v.into())),
        }),
    }
}
pub fn kv_int(k: &str, v: i64) -> KeyValue {
    KeyValue {
        key: k.into(),
        value: Some(AnyValue {
            value: Some(any_value::Value::IntValue(v)),
        }),
    }
}
pub fn kv_bool(k: &str, v: bool) -> KeyValue {
    KeyValue {
        key: k.into(),
        value: Some(AnyValue {
            value: Some(any_value::Value::BoolValue(v)),
        }),
    }
}
pub fn kv_strs(k: &str, vs: &[&str]) -> KeyValue {
    KeyValue {
        key: k.into(),
        value: Some(AnyValue {
            value: Some(any_value::Value::ArrayValue(ArrayValue {
                values: vs
                    .iter()
                    .map(|s| AnyValue {
                        value: Some(any_value::Value::StringValue((*s).into())),
                    })
                    .collect(),
            })),
        }),
    }
}
