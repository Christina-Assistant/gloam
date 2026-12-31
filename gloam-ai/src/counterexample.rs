//! Failure counterexamples: when `ai.judge` rejects a reply, the smallest useful
//! record of it is frozen under `<project>/.gloam/counterexamples/` so it can be
//! turned into a deterministic regression case instead of being lost.

use crate::json::Json;
use crate::provenance::{fnv1a64, now_unix};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counterexample {
    pub criteria: String,
    pub reply: String,
    pub recorded_at: u64,
}

#[derive(Debug, Clone)]
pub struct CounterexampleStore {
    dir: PathBuf,
}

impl CounterexampleStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// `<project>/.gloam/counterexamples`
    pub fn in_project(root: &Path) -> Self {
        Self::new(root.join(".gloam").join("counterexamples"))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Freeze a failed judgement. The reply is minimised first (lines are trimmed,
    /// blank and duplicate lines dropped) so the stored case stays small.
    pub fn record(&self, criteria: &str, reply: &str) -> Result<PathBuf, String> {
        fs::create_dir_all(&self.dir).map_err(|e| format!("cannot create {}: {e}", self.dir.display()))?;
        let reply = minimize(reply);
        let mut key = Vec::new();
        key.extend_from_slice(criteria.as_bytes());
        key.push(0);
        key.extend_from_slice(reply.as_bytes());
        let path = self.dir.join(format!("{:016x}.json", fnv1a64(&key)));
        let body = Json::object(vec![
            ("criteria", Json::str(criteria)),
            ("reply", Json::str(&reply)),
            ("recorded_at", Json::Int(now_unix().min(i64::MAX as u64) as i64)),
        ]);
        fs::write(&path, body.compact()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        Ok(path)
    }

    pub fn list(&self) -> Result<Vec<(PathBuf, Counterexample)>, String> {
        let entries = match fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("cannot read {}: {e}", self.dir.display())),
        };
        let mut out = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let text = fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let value = Json::parse(&text).map_err(|e| format!("invalid counterexample {}: {e}", path.display()))?;
            let criteria = value
                .get("criteria")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("{}: missing 'criteria'", path.display()))?
                .to_owned();
            let reply = value
                .get("reply")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("{}: missing 'reply'", path.display()))?
                .to_owned();
            let recorded_at = value.get("recorded_at").and_then(Json::as_u64).unwrap_or(0);
            out.push((
                path,
                Counterexample {
                    criteria,
                    reply,
                    recorded_at,
                },
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    pub fn clear(&self) -> Result<usize, String> {
        let items = self.list()?;
        let count = items.len();
        for (path, _) in items {
            fs::remove_file(&path).map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
        }
        Ok(count)
    }
}

/// Line-level minimisation that needs no model call: trim each line, drop blank and
/// repeated lines, keep the first occurrence order.
pub fn minimize(text: &str) -> String {
    let mut seen = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || seen.iter().any(|existing| *existing == line) {
            continue;
        }
        seen.push(line);
    }
    seen.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimize_drops_blank_and_duplicate_lines() {
        assert_eq!(minimize("  a  \n\nb\na\n c "), "a\nb\nc");
    }

    #[test]
    fn record_list_clear_round_trip() {
        let dir = std::env::temp_dir().join(format!(
            "gloam-ai-counterexamples-{}-{}",
            std::process::id(),
            now_unix()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = CounterexampleStore::new(&dir);
        assert!(store.list().unwrap().is_empty());
        store.record("must mention the service", "  bad line \nbad line\nother ").unwrap();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].1.reply, "bad line\nother");
        assert_eq!(store.clear().unwrap(), 1);
        assert!(store.list().unwrap().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
