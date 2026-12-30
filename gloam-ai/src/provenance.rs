//! Provenance of AI-produced (or learned) assets.
//!
//! Every skill records where it came from: which model, which prompt version, when it
//! was generated, and a fingerprint of its source so drift can be detected later.

use crate::json::Json;
use std::time::{SystemTime, UNIX_EPOCH};

/// Who (or what) produced this asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// Written by an AI model (`gloam do`, `ai.*`).
    Ai,
    /// Written by a person.
    Human,
    /// Distilled from repeated AI calls into deterministic code (L2).
    Learned,
}

impl Origin {
    pub fn as_str(self) -> &'static str {
        match self {
            Origin::Ai => "ai",
            Origin::Human => "human",
            Origin::Learned => "learned",
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "ai" => Ok(Origin::Ai),
            "human" => Ok(Origin::Human),
            "learned" => Ok(Origin::Learned),
            other => Err(format!("unknown origin '{other}' (expected ai, human or learned)")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    pub model: String,
    pub prompt_version: String,
    /// Unix seconds.
    pub generated_at: u64,
    /// [`source_hash`] of the skill source at the time it was saved.
    pub source_hash: String,
    pub origin: Origin,
}

impl Provenance {
    pub fn new(
        model: impl Into<String>,
        prompt_version: impl Into<String>,
        origin: Origin,
        source: &str,
    ) -> Self {
        Self {
            model: model.into(),
            prompt_version: prompt_version.into(),
            generated_at: now_unix(),
            source_hash: source_hash(source),
            origin,
        }
    }

    pub fn to_json(&self) -> Json {
        Json::object(vec![
            ("model", Json::str(&self.model)),
            ("prompt_version", Json::str(&self.prompt_version)),
            ("generated_at", Json::Int(self.generated_at.min(i64::MAX as u64) as i64)),
            ("source_hash", Json::str(&self.source_hash)),
            ("origin", Json::str(self.origin.as_str())),
        ])
    }

    pub fn from_json(value: &Json) -> Result<Self, String> {
        let field = |name: &str| -> Result<&Json, String> {
            value.get(name).ok_or_else(|| format!("missing field '{name}'"))
        };
        Ok(Self {
            model: field("model")?.as_str().ok_or("'model' must be a string")?.to_owned(),
            prompt_version: field("prompt_version")?
                .as_str()
                .ok_or("'prompt_version' must be a string")?
                .to_owned(),
            generated_at: field("generated_at")?
                .as_u64()
                .ok_or("'generated_at' must be a non-negative integer")?,
            source_hash: field("source_hash")?
                .as_str()
                .ok_or("'source_hash' must be a string")?
                .to_owned(),
            origin: Origin::parse(field("origin")?.as_str().ok_or("'origin' must be a string")?)?,
        })
    }
}

/// Fast 64-bit FNV-1a fingerprint of `source`. Not cryptographic; used to detect
/// accidental drift between a saved skill's metadata and its `.glm` file.
pub fn source_hash(source: &str) -> String {
    format!("{:016x}", fnv1a64(source.as_bytes()))
}

pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_is_stable_and_sensitive() {
        assert_eq!(source_hash("fn a() => 1;"), source_hash("fn a() => 1;"));
        assert_ne!(source_hash("fn a() => 1;"), source_hash("fn a() => 2;"));
        assert_eq!(source_hash("").len(), 16);
    }

    #[test]
    fn provenance_round_trips_through_json() {
        let p = Provenance::new("vesper", "v1", Origin::Ai, "fn a() => 1;");
        assert_eq!(Provenance::from_json(&p.to_json()).unwrap(), p);
    }
}
