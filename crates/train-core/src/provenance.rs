//! Procedência e taint (seção 4.1 do plano).
//!
//! A etiqueta de uma mensagem/ferramenta é uma [`Provenance`]; o conjunto de tipos externos que entraram
//! num contexto é um [`Taint`] (máscara de 4 bits). A propagação é função pura.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum ExternalKind {
    Mail,
    Web,
    File,
    Tool,
    /// Procedência externa sem tipo declarado (o emissor disse só `external`). Continua excluída da curadoria.
    Unknown,
    /// A pessoa colou no pedido um texto de outro lugar (página, e-mail, documento): não foi ela quem escreveu.
    Paste,
}

impl ExternalKind {
    pub const ALL: [ExternalKind; 6] = [
        Self::Mail,
        Self::Web,
        Self::File,
        Self::Tool,
        Self::Unknown,
        Self::Paste,
    ];
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mail => "mail",
            Self::Web => "web",
            Self::File => "file",
            Self::Tool => "tool",
            Self::Unknown => "unknown",
            Self::Paste => "paste",
        }
    }
    fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Provenance {
    User,
    Agent,
    ToolLocal,
    External(ExternalKind),
    Unknown,
}

impl Provenance {
    /// `own` = tudo o que a própria pessoa/sistema produziu; o contrário de `external:*`.
    pub fn is_own(self) -> bool {
        matches!(self, Self::User | Self::Agent | Self::ToolLocal)
    }
    pub fn is_external(self) -> bool {
        matches!(self, Self::External(_))
    }
    /// Etiqueta de alto nível: `own`, `external:<tipo>` ou `unknown`.
    pub fn tag(self) -> String {
        match self {
            Self::External(k) => format!("external:{}", k.as_str()),
            Self::Unknown => "unknown".into(),
            _ => "own".into(),
        }
    }
    /// Quanto pior, maior. `external` > `unknown` > `tool_local` > `agent` > `user`.
    pub fn rank(self) -> u8 {
        match self {
            Self::User => 0,
            Self::Agent => 1,
            Self::ToolLocal => 2,
            Self::Unknown => 3,
            Self::External(_) => 4,
        }
    }
    /// A procedência única de um conjunto (a do rastro, INGEST §3.4c): a pior pelo [`rank`](Self::rank) e, entre
    /// tipos externos, a mais distante do controle da pessoa: `unknown` > `web` > `mail` > `tool` > `file` > `paste`
    /// (o colado a pessoa viu e escolheu). É uma ordem total: o resultado não depende da ordem de chegada. O taint
    /// guarda todos os tipos; a procedência é só o rótulo.
    pub fn worst(a: Self, b: Self) -> Self {
        if b.severity() > a.severity() {
            b
        } else {
            a
        }
    }
    fn severity(self) -> (u8, u8) {
        let kind = match self {
            Self::External(k) => match k {
                ExternalKind::Paste => 0,
                ExternalKind::File => 1,
                ExternalKind::Tool => 2,
                ExternalKind::Mail => 3,
                ExternalKind::Web => 4,
                ExternalKind::Unknown => 5,
            },
            _ => 0,
        };
        (self.rank(), kind)
    }
    /// Taint que esta procedência introduz num contexto.
    pub fn taint(self) -> Taint {
        match self {
            Self::External(k) => Taint::of(k),
            _ => Taint::NONE,
        }
    }
}

impl fmt::Display for Provenance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::User => f.write_str("user"),
            Self::Agent => f.write_str("agent"),
            Self::ToolLocal => f.write_str("tool_local"),
            Self::Unknown => f.write_str("unknown"),
            Self::External(k) => write!(f, "external:{}", k.as_str()),
        }
    }
}

impl FromStr for Provenance {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        Ok(match s {
            "user" => Self::User,
            "agent" => Self::Agent,
            "tool_local" | "own" => Self::ToolLocal,
            "unknown" => Self::Unknown,
            "external:mail" => Self::External(ExternalKind::Mail),
            "external:web" => Self::External(ExternalKind::Web),
            "external:file" => Self::External(ExternalKind::File),
            "external:tool" => Self::External(ExternalKind::Tool),
            // `external` sem tipo NÃO vira `external:tool`: fica `external:unknown`
            "external:unknown" | "external" => Self::External(ExternalKind::Unknown),
            "external:paste" => Self::External(ExternalKind::Paste),
            // um tipo que esta versão não conhece continua sendo de fora: nunca vira conteúdo próprio
            s if s.starts_with("external:") => Self::External(ExternalKind::Unknown),
            _ => return Err(()),
        })
    }
}

impl Serialize for Provenance {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}
impl<'de> Deserialize<'de> for Provenance {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        s.parse()
            .map_err(|()| serde::de::Error::custom("procedência desconhecida"))
    }
}

/// Conjunto de tipos externos presentes no contexto.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct Taint(u8);

impl Taint {
    pub const NONE: Taint = Taint(0);
    pub fn of(k: ExternalKind) -> Self {
        Taint(k.bit())
    }
    pub fn from_bits(b: u8) -> Self {
        Taint(b & 0x3f)
    }
    pub fn bits(self) -> u8 {
        self.0
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub fn union(self, o: Self) -> Self {
        Taint(self.0 | o.0)
    }
    pub fn contains(self, k: ExternalKind) -> bool {
        self.0 & k.bit() != 0
    }
    pub fn kinds(self) -> Vec<ExternalKind> {
        ExternalKind::ALL
            .into_iter()
            .filter(|k| self.contains(*k))
            .collect()
    }
    pub fn tags(self) -> Vec<String> {
        self.kinds()
            .into_iter()
            .map(|k| format!("external:{}", k.as_str()))
            .collect()
    }
    /// Aceita `external:mail` ou só `mail`; ignora valores desconhecidos (o contrato permite crescer),
    /// menos os que dizem `external:`: um tipo novo de fora conta como `external:unknown`.
    pub fn from_tags<'a>(it: impl IntoIterator<Item = &'a str>) -> Self {
        let mut t = Taint::NONE;
        for s in it {
            let kind = s.strip_prefix("external:").unwrap_or(s);
            match ExternalKind::ALL.into_iter().find(|k| k.as_str() == kind) {
                Some(k) => t = t.union(Taint::of(k)),
                None if kind != s => t = t.union(Taint::of(ExternalKind::Unknown)),
                None => {}
            }
        }
        t
    }
}

impl Serialize for Taint {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.tags().serialize(s)
    }
}
impl<'de> Deserialize<'de> for Taint {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = Vec::<String>::deserialize(d)?;
        Ok(Taint::from_tags(v.iter().map(String::as_str)))
    }
}

/// Propagação pura: o taint de um nó é a união do próprio com o dos filhos.
pub fn propagate_up(own: Taint, children: impl IntoIterator<Item = Taint>) -> Taint {
    children.into_iter().fold(own, Taint::union)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_roundtrip() {
        for p in [
            Provenance::User,
            Provenance::Agent,
            Provenance::ToolLocal,
            Provenance::Unknown,
            Provenance::External(ExternalKind::Mail),
            Provenance::External(ExternalKind::Web),
            Provenance::External(ExternalKind::File),
            Provenance::External(ExternalKind::Tool),
            Provenance::External(ExternalKind::Unknown),
            Provenance::External(ExternalKind::Paste),
        ] {
            assert_eq!(p.to_string().parse::<Provenance>(), Ok(p));
        }
        // um tipo de fora que esta versão não conhece continua de fora
        assert_eq!("external:email".parse::<Provenance>(), Ok(Provenance::External(ExternalKind::Unknown)));
        assert_eq!(Taint::from_tags(["external:email"]), Taint::of(ExternalKind::Unknown));
        // `external` sem tipo não pode virar `external:tool`
        assert_eq!(
            "external".parse::<Provenance>(),
            Ok(Provenance::External(ExternalKind::Unknown))
        );
        assert_eq!(
            Provenance::External(ExternalKind::Unknown).to_string(),
            "external:unknown"
        );
        assert!(Provenance::External(ExternalKind::Unknown).is_external());
        assert_eq!(
            Provenance::External(ExternalKind::Unknown).taint().bits(),
            0b10000
        );
        assert_eq!(
            Provenance::External(ExternalKind::Paste).to_string(),
            "external:paste"
        );
        assert_eq!(
            Provenance::External(ExternalKind::Paste).taint().bits(),
            0b100000
        );
        assert!(Provenance::External(ExternalKind::Paste).is_external());
        assert!(!Provenance::External(ExternalKind::Paste).is_own());
        assert_eq!(Provenance::User.tag(), "own");
        assert_eq!(
            Provenance::External(ExternalKind::Web).tag(),
            "external:web"
        );
    }

    #[test]
    fn taint_sets() {
        let t = Taint::from_tags(["external:mail", "web", "lixo"]);
        assert_eq!(t.kinds(), vec![ExternalKind::Mail, ExternalKind::Web]);
        assert_eq!(t.union(Taint::of(ExternalKind::File)).kinds().len(), 3);
        assert!(Taint::NONE.is_empty());
        assert_eq!(propagate_up(Taint::NONE, [t, Taint::NONE]), t);
        let j = serde_json::to_string(&t).unwrap();
        assert_eq!(j, r#"["external:mail","external:web"]"#);
        assert_eq!(serde_json::from_str::<Taint>(&j).unwrap(), t);
    }

    #[test]
    fn worst_is_commutative_and_external_dominates() {
        let all = [
            Provenance::User,
            Provenance::Agent,
            Provenance::ToolLocal,
            Provenance::Unknown,
            Provenance::External(ExternalKind::Web),
        ];
        for a in all {
            for b in all {
                assert_eq!(
                    Provenance::worst(a, b).rank(),
                    Provenance::worst(b, a).rank()
                );
            }
            assert!(Provenance::worst(a, Provenance::External(ExternalKind::Mail)).is_external());
        }
    }

    /// The trace's provenance does not depend on the order the observations arrive: `worst` is a total order, even
    /// between external kinds (a pasted request and a file read: `external:file`, whichever came first).
    #[test]
    fn worst_is_a_total_order_between_external_kinds_too() {
        let mut all = vec![
            Provenance::User,
            Provenance::Agent,
            Provenance::ToolLocal,
            Provenance::Unknown,
        ];
        all.extend(ExternalKind::ALL.map(Provenance::External));
        for a in &all {
            for b in &all {
                assert_eq!(Provenance::worst(*a, *b), Provenance::worst(*b, *a), "{a} × {b}");
                for c in &all {
                    let l = Provenance::worst(Provenance::worst(*a, *b), *c);
                    let r = Provenance::worst(*a, Provenance::worst(*b, *c));
                    assert_eq!(l, r, "{a} × {b} × {c}");
                }
            }
        }
        let file = Provenance::External(ExternalKind::File);
        let paste = Provenance::External(ExternalKind::Paste);
        assert_eq!(Provenance::worst(paste, file), file);
        assert_eq!(Provenance::worst(file, paste), file);
        let order = ["external:paste", "external:file", "external:tool", "external:mail", "external:web", "external:unknown"];
        for w in order.windows(2) {
            let (lo, hi): (Provenance, Provenance) = (w[0].parse().unwrap(), w[1].parse().unwrap());
            assert_eq!(Provenance::worst(lo, hi), hi);
        }
    }
}
