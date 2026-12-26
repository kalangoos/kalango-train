//! Whether a file of weights is whole, from its own list of tensors: asked of a GGUF before what it came from is deleted.
//! The files come out of the isolation, so nothing in them is trusted: every size is bounded before it is used.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde_json::Value;
use train_runner::output::{Kind, Output};

/// No model this app handles has more of any of these.
const MAX_TENSORS: u64 = 1 << 16;
const MAX_KEYS: u64 = 1 << 16;
const MAX_TEXT: u64 = 64 << 20;
const MAX_HEADER: u64 = 64 << 20;

/// What a file of weights holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tensors {
    pub count: u64,
    pub elements: u64,
}

struct Reader {
    f: BufReader<File>,
    len: u64,
}

impl Reader {
    fn u32(&mut self) -> Result<u32, String> {
        let mut b = [0; 4];
        self.f.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let mut b = [0; 8];
        self.f.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(u64::from_le_bytes(b))
    }

    /// Goes over `n` bytes that must be there.
    fn skip(&mut self, n: u64) -> Result<(), String> {
        let at = self.f.stream_position().map_err(|e| e.to_string())?;
        if at.checked_add(n).is_none_or(|end| end > self.len) {
            return Err("o arquivo acaba antes do que diz ter".into());
        }
        self.f.seek_relative(n as i64).map_err(|e| e.to_string())
    }

    fn text(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u64()?;
        if n > MAX_TEXT {
            return Err("um texto do arquivo é grande demais".into());
        }
        let mut v = Vec::new();
        (&mut self.f).take(n).read_to_end(&mut v).map_err(|e| e.to_string())?;
        if v.len() as u64 == n { Ok(v) } else { Err("o arquivo acaba antes do que diz ter".into()) }
    }

    /// Goes over a value of type `kind`.
    fn value(&mut self, kind: u32) -> Result<(), String> {
        match kind {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4..=6 => self.skip(4),
            10..=12 => self.skip(8),
            8 => {
                let n = self.u64()?;
                self.skip(n)
            }
            9 => {
                let (inner, n) = (self.u32()?, self.u64()?);
                // a list of lists is in no model, and would let a small file ask for endless work
                if inner == 9 || n > self.len {
                    return Err("uma lista do arquivo não é aceita".into());
                }
                (0..n).try_for_each(|_| self.value(inner))
            }
            _ => Err(format!("tipo de valor desconhecido: {kind}")),
        }
    }
}

/// Bytes of `elements` of a tensor type, for the types this app writes.
fn bytes_of(kind: u32, elements: u64) -> Option<u64> {
    let (block, size) = match kind {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        6 => (32, 22),
        8 => (32, 34),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        _ => return None,
    };
    elements.is_multiple_of(block).then_some(())?;
    (elements / block).checked_mul(size)
}

/// The tensors of a GGUF, every one of them inside the file.
pub fn gguf(mut file: File) -> Result<Tensors, String> {
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut r = Reader { f: BufReader::new(file), len };
    if r.u32()?.to_le_bytes() != *b"GGUF" {
        return Err("não é um GGUF".into());
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("versão de GGUF desconhecida: {version}"));
    }
    let (tensors, keys) = (r.u64()?, r.u64()?);
    if tensors == 0 || tensors > MAX_TENSORS || keys > MAX_KEYS {
        return Err("a lista de tensores não é aceita".into());
    }
    let mut align = 32u64;
    for _ in 0..keys {
        let key = r.text()?;
        let kind = r.u32()?;
        if key == b"general.alignment" && kind == 4 {
            align = u64::from(r.u32()?);
        } else {
            r.value(kind)?;
        }
    }
    if !align.is_power_of_two() || align > 1 << 20 {
        return Err("o alinhamento do arquivo não é aceito".into());
    }
    let mut names = BTreeSet::new();
    let mut all = Tensors { count: tensors, elements: 0 };
    let mut end = 0u64;
    let too_big = || "um tensor do arquivo não é aceito".to_owned();
    for _ in 0..tensors {
        if !names.insert(r.text()?) {
            return Err("o arquivo repete um tensor".into());
        }
        let dims = r.u32()?;
        if dims == 0 || dims > 4 {
            return Err(too_big());
        }
        let mut n = 1u64;
        for _ in 0..dims {
            n = n.checked_mul(r.u64()?).filter(|n| *n > 0).ok_or_else(too_big)?;
        }
        let (kind, offset) = (r.u32()?, r.u64()?);
        let size = bytes_of(kind, n).ok_or_else(too_big)?;
        end = end.max(offset.checked_add(size).ok_or_else(too_big)?);
        all.elements = all.elements.checked_add(n).ok_or_else(too_big)?;
    }
    let start = r.f.stream_position().map_err(|e| e.to_string())?.next_multiple_of(align);
    if start.checked_add(end).is_none_or(|e| e > len) {
        return Err("o arquivo acaba antes do último tensor".into());
    }
    Ok(all)
}

/// The tensors of a model's folder and the one type they are all stored in ("BF16"), when it is only one.
pub fn safetensors(model: &Path) -> Result<(Tensors, Option<String>), String> {
    let here = Output::open(model).map_err(|e| e.to_string())?;
    let (mut all, mut kinds) = (Tensors::default(), BTreeSet::new());
    for e in here.list(1).map_err(|e| e.to_string())? {
        if e.kind != Kind::File || e.rel.extension().is_none_or(|x| x != "safetensors") {
            continue;
        }
        let mut f = here.file(&e.rel, u64::MAX).map_err(|e| e.to_string())?;
        let mut n = [0; 8];
        f.read_exact(&mut n).map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(n);
        if n > MAX_HEADER {
            return Err("o cabeçalho dos pesos é grande demais".into());
        }
        let mut text = Vec::new();
        f.take(n).read_to_end(&mut text).map_err(|e| e.to_string())?;
        let head: serde_json::Map<String, Value> = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
        for (_, t) in head.iter().filter(|(k, _)| *k != "__metadata__") {
            let shape = t["shape"].as_array().ok_or("um tensor sem forma")?;
            let n = shape.iter().try_fold(1u64, |a, d| a.checked_mul(d.as_u64()?)).ok_or("um tensor grande demais")?;
            all.count += 1;
            all.elements = all.elements.checked_add(n).ok_or("pesos grandes demais")?;
            kinds.insert(t["dtype"].as_str().unwrap_or("?").to_owned());
        }
    }
    let one = (kinds.len() == 1).then(|| kinds.pop_first()).flatten();
    Ok((all, one))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A GGUF with one tensor of `elements` in the type `kind`, and all of its bytes.
    pub(crate) fn one_tensor(kind: u32, elements: u64) -> Vec<u8> {
        let text = |t: &str| [&(t.len() as u64).to_le_bytes()[..], t.as_bytes()].concat();
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend([text("general.architecture"), 8u32.to_le_bytes().to_vec(), text("lfm3")].concat());
        b.extend([text("tokenizer.ggml.tokens"), 9u32.to_le_bytes().to_vec(), 8u32.to_le_bytes().to_vec(), 2u64.to_le_bytes().to_vec(), text("a"), text("b")].concat());
        b.extend([text("token_embd.weight"), 1u32.to_le_bytes().to_vec(), elements.to_le_bytes().to_vec(), kind.to_le_bytes().to_vec(), 0u64.to_le_bytes().to_vec()].concat());
        b.resize(b.len().next_multiple_of(32) + bytes_of(kind, elements).unwrap() as usize, 7);
        b
    }

    fn read(bytes: &[u8]) -> Result<Tensors, String> {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("m.gguf");
        std::fs::write(&p, bytes).unwrap();
        gguf(File::open(p).unwrap())
    }

    #[test]
    fn a_gguf_that_was_cut_is_not_whole() {
        for kind in [0, 1, 30, 8, 12] {
            let b = one_tensor(kind, 512);
            assert_eq!(read(&b), Ok(Tensors { count: 1, elements: 512 }), "{kind}");
            for n in [0, 4, 20, 60, b.len() / 2, b.len() - 1] {
                assert!(read(&b[..n]).is_err(), "{kind}: {n} bytes of {}", b.len());
            }
        }
        let mut huge = b"GGUF".to_vec();
        huge.extend(3u32.to_le_bytes());
        huge.extend([0xff; 64]);
        assert!(read(&huge).is_err() && read(b"GGUF novo").is_err());
    }

    #[test]
    fn the_weights_say_their_type() {
        let d = tempfile::tempdir().unwrap();
        let put = |name: &str, head: &str| std::fs::write(d.path().join(name), [&(head.len() as u64).to_le_bytes()[..], head.as_bytes()].concat()).unwrap();
        put("a.safetensors", r#"{"__metadata__": {"format": "pt"}, "x": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]}}"#);
        put("b.safetensors", r#"{"y": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]}}"#);
        assert_eq!(safetensors(d.path()), Ok((Tensors { count: 2, elements: 40 }, Some("BF16".into()))));
        put("b.safetensors", r#"{"y": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]}}"#);
        assert_eq!(safetensors(d.path()).unwrap().1, None);
        std::fs::write(d.path().join("b.safetensors"), "pesos").unwrap();
        assert!(safetensors(d.path()).is_err());
    }
}
