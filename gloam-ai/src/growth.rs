//! Growth metrics: make "the language grows" measurable instead of aspirational.
//!
//! Stored as `<project>/.gloam/growth.json`. All fields are raw counters; ratios are
//! derived so they stay meaningful as data accumulates.

use crate::json::Json;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GrowthMetrics {
    /// Tasks requested (e.g. `gloam do` invocations).
    pub tasks_total: u64,
    /// Tasks answered from the skill library without calling a model.
    pub skill_hits: u64,
    /// Model calls made for script generation / repair.
    pub ai_calls: u64,
    /// AI calls answered from the record/replay cache.
    pub ai_cache_hits: u64,
    /// Generated scripts that passed `check` + spec without a repair round.
    pub first_try_passes: u64,
    /// Previously passed cases that failed after a skill was promoted or edited.
    pub regressions: u64,
    /// Human edit distance accepted after `gloam do --edit` (accumulated).
    pub human_edits: u64,
}

impl GrowthMetrics {
    /// Share of tasks solved directly from the skill library.
    pub fn coverage(&self) -> f64 {
        ratio(self.skill_hits, self.tasks_total)
    }

    /// Model calls per task (should trend down as the library grows).
    pub fn ai_call_ratio(&self) -> f64 {
        ratio(self.ai_calls, self.tasks_total)
    }

    pub fn first_try_pass_rate(&self) -> f64 {
        ratio(self.first_try_passes, self.tasks_total)
    }

    pub fn cache_hit_rate(&self) -> f64 {
        ratio(self.ai_cache_hits, self.ai_calls + self.ai_cache_hits)
    }

    pub fn to_json(&self) -> Json {
        Json::object(vec![
            ("tasks_total", Json::Int(self.tasks_total.min(i64::MAX as u64) as i64)),
            ("skill_hits", Json::Int(self.skill_hits.min(i64::MAX as u64) as i64)),
            ("ai_calls", Json::Int(self.ai_calls.min(i64::MAX as u64) as i64)),
            ("ai_cache_hits", Json::Int(self.ai_cache_hits.min(i64::MAX as u64) as i64)),
            ("first_try_passes", Json::Int(self.first_try_passes.min(i64::MAX as u64) as i64)),
            ("regressions", Json::Int(self.regressions.min(i64::MAX as u64) as i64)),
            ("human_edits", Json::Int(self.human_edits.min(i64::MAX as u64) as i64)),
        ])
    }

    pub fn from_json(value: &Json) -> Result<Self, String> {
        let count = |name: &str| -> Result<u64, String> {
            value
                .get(name)
                .and_then(Json::as_u64)
                .ok_or_else(|| format!("missing or invalid counter '{name}'"))
        };
        Ok(Self {
            tasks_total: count("tasks_total")?,
            skill_hits: count("skill_hits")?,
            ai_calls: count("ai_calls")?,
            ai_cache_hits: count("ai_cache_hits")?,
            first_try_passes: count("first_try_passes")?,
            regressions: count("regressions")?,
            human_edits: count("human_edits")?,
        })
    }

    /// Load from `path`; a missing file is an empty metric set.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        };
        let value = Json::parse(&text).map_err(|e| format!("invalid metrics in {}: {e}", path.display()))?;
        Self::from_json(&value)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        fs::write(path, self.to_json().compact()).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratios_handle_zero_and_values() {
        let empty = GrowthMetrics::default();
        assert_eq!(empty.coverage(), 0.0);
        assert_eq!(empty.cache_hit_rate(), 0.0);

        let m = GrowthMetrics {
            tasks_total: 10,
            skill_hits: 4,
            ai_calls: 6,
            ai_cache_hits: 2,
            first_try_passes: 8,
            ..Default::default()
        };
        assert!((m.coverage() - 0.4).abs() < 1e-9);
        assert!((m.ai_call_ratio() - 0.6).abs() < 1e-9);
        assert!((m.first_try_pass_rate() - 0.8).abs() < 1e-9);
        assert!((m.cache_hit_rate() - 0.25).abs() < 1e-9);
    }

    #[test]
    fn round_trips_and_missing_file_is_default() {
        let dir = std::env::temp_dir().join(format!(
            "gloam-ai-growth-{}-{}",
            std::process::id(),
            crate::provenance::now_unix()
        ));
        let path = dir.join("growth.json");
        assert_eq!(GrowthMetrics::load(&path).unwrap(), GrowthMetrics::default());

        let m = GrowthMetrics {
            tasks_total: 3,
            ai_calls: 2,
            human_edits: 7,
            ..Default::default()
        };
        m.save(&path).unwrap();
        assert_eq!(GrowthMetrics::load(&path).unwrap(), m);
        let _ = fs::remove_dir_all(&dir);
    }
}
