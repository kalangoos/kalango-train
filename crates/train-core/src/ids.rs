//! Identificadores: `TraceId` (16 bytes) e `SpanId` (8 bytes), como no OTel. Nunca todos zero.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

fn to_hex(bytes: &[u8]) -> String {
    use fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn from_hex<const N: usize>(s: &str) -> Option<[u8; N]> {
    let b = s.as_bytes();
    if b.len() != N * 2 {
        return None;
    }
    let nib = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = nib(b[2 * i])? << 4 | nib(b[2 * i + 1])?;
    }
    Some(out)
}

macro_rules! id_type {
    ($name:ident, $n:expr) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name([u8; $n]);

        impl $name {
            pub const LEN: usize = $n;
            /// `None` se o tamanho estiver errado ou todos os bytes forem zero.
            pub fn from_slice(b: &[u8]) -> Option<Self> {
                let a: [u8; $n] = b.try_into().ok()?;
                if a.iter().all(|x| *x == 0) {
                    None
                } else {
                    Some(Self(a))
                }
            }
            pub fn as_bytes(&self) -> &[u8; $n] {
                &self.0
            }
            pub fn to_hex(&self) -> String {
                to_hex(&self.0)
            }
            pub fn from_hex(s: &str) -> Option<Self> {
                let a = from_hex::<$n>(s)?;
                Self::from_slice(&a)
            }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&to_hex(&self.0))
            }
        }
        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), to_hex(&self.0))
            }
        }
        impl FromStr for $name {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, String> {
                Self::from_hex(s).ok_or_else(|| format!("id inválido: {s:?}"))
            }
        }
        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(&self.to_hex())
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = String::deserialize(d)?;
                Self::from_hex(&s).ok_or_else(|| serde::de::Error::custom("id inválido"))
            }
        }
    };
}

id_type!(TraceId, 16);
id_type!(SpanId, 8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_rejects() {
        let t = TraceId::from_hex("0af7651916cd43dd8448eb211c80319c").unwrap();
        assert_eq!(t.to_string(), "0af7651916cd43dd8448eb211c80319c");
        assert_eq!(TraceId::from_hex(&t.to_hex()), Some(t));
        assert!(TraceId::from_hex("00000000000000000000000000000000").is_none());
        assert!(TraceId::from_hex("zz").is_none());
        assert!(SpanId::from_slice(&[0; 8]).is_none());
        assert!(SpanId::from_slice(&[1; 7]).is_none());
        let j = serde_json::to_string(&t).unwrap();
        assert_eq!(serde_json::from_str::<TraceId>(&j).unwrap(), t);
        // hex com caractere multibyte não pode dar pânico
        assert!(SpanId::from_hex("ééééééééé").is_none());
    }
}
