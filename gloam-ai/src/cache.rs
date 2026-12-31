//! Record / replay cache for AI calls.
//!
//! AI output is non-deterministic, but scripts and tests need to be reproducible.
//! The cache key covers the model, prompt version, prompt and input, so the same call
//! replays the recorded response instead of hitting the model again (`--offline` only
//! reads from here).

use crate::json::Json;
use crate::provenance::fnv1a64;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub struct AiCache {
    dir: PathBuf,
}

impl AiCache {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// `<project>/.gloam/ai-cache`
    pub fn in_project(root: &Path) -> Self {
        Self::new(root.join(".gloam").join("ai-cache"))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Stable key for one AI call. Fields are length-prefixed so that different
    /// splits of the same concatenated text never collide.
    pub fn key(model: &str, prompt_version: &str, prompt: &str, input: &str) -> String {
        Self::key_for(model, prompt_version, None, prompt, input, None, None)
    }

    /// Like [`key`](Self::key), also covering the system prompt and sampling options
    /// so that changing any of them does not silently replay an older response.
    pub fn key_for(
        model: &str,
        prompt_version: &str,
        system: Option<&str>,
        prompt: &str,
        input: &str,
        temperature: Option<f64>,
        max_tokens: Option<u32>,
    ) -> String {
        let mut buffer = Vec::new();
        let temp = temperature.map(|t| format!("{t:?}")).unwrap_or_default();
        let tokens = max_tokens.map(|n| n.to_string()).unwrap_or_default();
        for part in [model, prompt_version, system.unwrap_or(""), prompt, input, &temp, &tokens] {
            buffer.extend_from_slice(&(part.len() as u64).to_le_bytes());
            buffer.extend_from_slice(part.as_bytes());
        }
        format!("{:016x}", fnv1a64(&buffer))
    }

    pub fn get(&self, key: &str) -> Option<String> {
        if !is_valid_key(key) {
            return None;
        }
        let text = fs::read_to_string(self.dir.join(format!("{key}.json"))).ok()?;
        let value = Json::parse(&text).ok()?;
        value.get("response")?.as_str().map(str::to_owned)
    }

    pub fn put(&self, key: &str, model: &str, prompt_version: &str, response: &str) -> io::Result<()> {
        if !is_valid_key(key) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid cache key"));
        }
        fs::create_dir_all(&self.dir)?;
        let body = Json::object(vec![
            ("key", Json::str(key)),
            ("model", Json::str(model)),
            ("prompt_version", Json::str(prompt_version)),
            ("response", Json::str(response)),
        ]);
        fs::write(self.dir.join(format!("{key}.json")), body.compact())
    }

    pub fn len(&self) -> usize {
        fs::read_dir(&self.dir)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .filter(|entry| is_valid_key(entry.file_name().to_string_lossy().trim_end_matches(".json")))
                    .count()
            })
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Keys are 16 hex characters; anything else is rejected so a key can never escape
/// the cache directory.
fn is_valid_key(key: &str) -> bool {
    key.len() == 16 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gloam-ai-cache-{name}-{}-{}",
            std::process::id(),
            crate::provenance::now_unix()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn put_then_get_replays_the_response() {
        let dir = temp_dir("roundtrip");
        let cache = AiCache::new(&dir);
        let key = AiCache::key("vesper", "v1", "summarize", "log line");
        assert!(cache.get(&key).is_none());
        cache.put(&key, "vesper", "v1", "模型回复").unwrap();
        assert_eq!(cache.get(&key).as_deref(), Some("模型回复"));
        assert_eq!(cache.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn different_fields_never_collide() {
        let a = AiCache::key("m", "v", "ab", "c");
        let b = AiCache::key("m", "v", "a", "bc");
        assert_ne!(a, b);
        assert_ne!(AiCache::key("m1", "v", "p", "i"), AiCache::key("m2", "v", "p", "i"));
    }

    #[test]
    fn rejects_keys_that_could_escape_the_directory() {
        let cache = AiCache::new(temp_dir("escape"));
        assert!(cache.get("../../etc/passwd").is_none());
        assert!(cache.put("../x", "m", "v", "r").is_err());
    }
}
