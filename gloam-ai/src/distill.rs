//! L2 growth: distilling repeated AI calls into deterministic code.
//!
//! The rule is conservative on purpose: a specialization is only promoted when it has
//! been checked on a held-out set of sufficient size and reaches the pass threshold.
//! Until then the AI call remains the fallback. The store only models the decision; the
//! actual induction (rules / small local model) and verification run belong to the
//! runtime and `gloam do`.

pub const DEFAULT_THRESHOLD: f64 = 0.95;
/// A held-out set smaller than this never promotes, regardless of pass rate.
pub const MIN_HELD_OUT: usize = 20;

#[derive(Debug, Clone, PartialEq)]
pub struct Specialization {
    pub skill: String,
    /// Recorded `(input, output)` pairs available for induction.
    pub examples: usize,
    /// Pairs never shown to the inducer, used only for scoring.
    pub held_out: usize,
    pub passed: usize,
    pub threshold: f64,
}

impl Specialization {
    pub fn new(skill: impl Into<String>, examples: usize, held_out: usize, passed: usize) -> Self {
        Self {
            skill: skill.into(),
            examples,
            held_out,
            passed: passed.min(held_out),
            threshold: DEFAULT_THRESHOLD,
        }
    }

    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold.clamp(0.0, 1.0);
        self
    }

    pub fn pass_rate(&self) -> f64 {
        if self.held_out == 0 {
            0.0
        } else {
            self.passed as f64 / self.held_out as f64
        }
    }

    /// Promote to a deterministic implementation only when the held-out set is large
    /// enough and the pass rate meets the threshold.
    pub fn should_promote(&self) -> bool {
        self.held_out >= MIN_HELD_OUT
            && self.examples >= self.held_out
            && self.pass_rate() >= self.threshold
    }
}

use crate::json::Json;
use crate::skill::is_valid_name;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// One recorded `(input, answer)` pair from an `ai.classify` / `ai.extract` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trace {
    pub input: String,
    pub output: String,
}

/// `(input, output)` pairs kept under `<project>/.gloam/ai-traces/<task>.jsonl`.
/// Only successful, well-formed AI answers are recorded, so they can later be
/// replayed as held-out evidence for distillation.
#[derive(Debug, Clone)]
pub struct TraceStore {
    dir: PathBuf,
}

impl TraceStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn in_project(root: &Path) -> Self {
        Self::new(root.join(".gloam").join("ai-traces"))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, task: &str) -> Result<PathBuf, String> {
        if !is_valid_name(task) {
            return Err(format!("invalid trace name '{task}': use lowercase letters, digits and '_'"));
        }
        Ok(self.dir.join(format!("{task}.jsonl")))
    }

    pub fn record(&self, task: &str, input: &str, output: &str) -> Result<(), String> {
        let path = self.path(task)?;
        fs::create_dir_all(&self.dir).map_err(|e| format!("cannot create {}: {e}", self.dir.display()))?;
        let line = Json::object(vec![("input", Json::str(input)), ("output", Json::str(output))]).compact();
        let mut existing = fs::read_to_string(&path).unwrap_or_default();
        existing.push_str(&line);
        existing.push('\n');
        fs::write(&path, existing).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }

    pub fn load(&self, task: &str) -> Result<Vec<Trace>, String> {
        let path = self.path(task)?;
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        };
        let mut traces = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let value = Json::parse(line).map_err(|e| format!("{}:{}: {e}", path.display(), index + 1))?;
            let input = value
                .get("input")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("{}:{}: missing 'input'", path.display(), index + 1))?;
            let output = value
                .get("output")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("{}:{}: missing 'output'", path.display(), index + 1))?;
            traces.push(Trace {
                input: input.to_owned(),
                output: output.to_owned(),
            });
        }
        Ok(traces)
    }
}

/// A deterministic classifier induced from examples: exact matches plus a keyword
/// score per label (lowercased alphanumeric tokens of at least 3 characters).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifierModel {
    exact: BTreeMap<String, String>,
    keywords: Vec<(String, Vec<String>)>,
    default: String,
}

impl ClassifierModel {
    pub fn train(examples: &[Trace]) -> Self {
        let mut exact = BTreeMap::new();
        let mut counts: BTreeMap<String, (usize, BTreeMap<String, usize>)> = BTreeMap::new();
        for trace in examples {
            exact.insert(trace.input.clone(), trace.output.clone());
            let entry = counts.entry(trace.output.clone()).or_default();
            entry.0 += 1;
            for token in tokens_of(&trace.input) {
                *entry.1.entry(token).or_default() += 1;
            }
        }
        let default = counts
            .iter()
            .max_by(|a, b| a.1 .0.cmp(&b.1 .0).then_with(|| b.0.cmp(a.0)))
            .map(|(label, _)| label.clone())
            .unwrap_or_default();
        let keywords = counts
            .into_iter()
            .map(|(label, (_, words))| (label, words.into_keys().collect()))
            .collect();
        Self {
            exact,
            keywords,
            default,
        }
    }

    pub fn predict(&self, input: &str) -> String {
        if let Some(label) = self.exact.get(input) {
            return label.clone();
        }
        let tokens = tokens_of(input);
        let mut best: Option<(usize, String)> = None;
        for (label, words) in &self.keywords {
            let score = tokens.iter().filter(|token| words.contains(token)).count();
            if score > 0 && best.as_ref().map_or(true, |(top, _)| score > *top) {
                best = Some((score, label.clone()));
            }
        }
        best.map(|(_, label)| label).unwrap_or_else(|| self.default.clone())
    }

    /// The induced model as a self-contained Gloam function `fn <name>(text: str) -> str`.
    pub fn render(&self, name: &str) -> String {
        let mut out = String::new();
        out.push_str(&format!("// learned skill: {name} (classify, induced from recorded traces)\n"));
        out.push_str(&format!("private fn {name}__score(text: str, words: [str]) -> int {{\n"));
        out.push_str("    let n = 0;\n    for w in words { if contains(text, w) { n += 1; } }\n    return n;\n}\n\n");
        out.push_str(&format!("fn {name}(text: str) -> str {{\n"));
        if !self.exact.is_empty() {
            let entries: Vec<String> = self
                .exact
                .iter()
                .map(|(input, output)| format!("{}: {}", Json::str(input).compact(), Json::str(output).compact()))
                .collect();
            out.push_str(&format!("    let exact = {{{}}};\n", entries.join(", ")));
            out.push_str("    if exact.contains(text) { return exact[text]; }\n");
        }
        out.push_str("    let t = lower(text);\n");
        out.push_str("    let best = ");
        out.push_str(&Json::str(&self.default).compact());
        out.push_str(";\n    let best_score = 0;\n");
        for (label, words) in &self.keywords {
            if words.is_empty() {
                continue;
            }
            let list: Vec<String> = words.iter().map(|w| Json::str(w).compact()).collect();
            out.push_str(&format!(
                "    let s_{} = {name}__score(t, [{}]);\n",
                sanitize_label(label),
                list.join(", ")
            ));
            out.push_str(&format!(
                "    if s_{} > best_score {{ best = {}; best_score = s_{}; }}\n",
                sanitize_label(label),
                Json::str(label).compact(),
                sanitize_label(label)
            ));
        }
        out.push_str("    return best;\n}\n");
        out
    }
}

/// Exact-match table induced from extraction traces, as a Gloam function returning
/// parsed JSON. Returns `nil` when the input was never seen, leaving callers free to
/// fall back to `ai.extract`.
pub fn render_extract(name: &str, examples: &[Trace]) -> String {
    let mut out = String::new();
    out.push_str(&format!("// learned skill: {name} (extract, induced from recorded traces)\n"));
    out.push_str(&format!("fn {name}(text: str) -> any {{\n"));
    let entries: Vec<String> = examples
        .iter()
        .map(|trace| format!("{}: {}", Json::str(&trace.input).compact(), Json::str(&trace.output).compact()))
        .collect();
    out.push_str(&format!("    let exact = {{{}}};\n", entries.join(", ")));
    out.push_str("    if exact.contains(text) { return from_json(exact[text]); }\n");
    out.push_str("    return nil;\n}\n");
    out
}

fn tokens_of(input: &str) -> Vec<String> {
    input
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| token.chars().count() >= 3)
        .map(str::to_owned)
        .collect()
}

fn sanitize_label(label: &str) -> String {
    let cleaned: String = label
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if cleaned.is_empty() {
        "label".to_owned()
    } else {
        cleaned
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DistillReport {
    /// Name of the learned skill to save.
    pub skill: String,
    pub examples: usize,
    pub held_out: usize,
    pub passed: usize,
    pub promoted: bool,
    /// Source of the deterministic skill when promoted; `None` otherwise.
    pub source: Option<String>,
}

impl DistillReport {
    pub fn pass_rate(&self) -> f64 {
        if self.held_out == 0 {
            0.0
        } else {
            self.passed as f64 / self.held_out as f64
        }
    }
}

/// Distill recorded traces of `kind` (`classify` or `extract`) into a learned skill.
/// The last `max(MIN_HELD_OUT, 20%)` traces are held out and never shown to the
/// inducer; promotion follows [`Specialization::should_promote`].
pub fn distill(name: &str, kind: &str, traces: &[Trace]) -> Result<DistillReport, String> {
    if !is_valid_name(name) {
        return Err(format!("invalid skill name '{name}'"));
    }
    if kind != "classify" && kind != "extract" {
        return Err(format!("unknown distill kind '{kind}' (expected classify or extract)"));
    }
    let held_out = MIN_HELD_OUT.max(traces.len() / 5).min(traces.len());
    let split = traces.len() - held_out;
    let (train, held) = traces.split_at(split);
    let passed = match kind {
        "classify" => {
            let model = ClassifierModel::train(train);
            held.iter().filter(|trace| model.predict(&trace.input) == trace.output).count()
        }
        _ => {
            let table: BTreeMap<&str, &str> =
                train.iter().map(|trace| (trace.input.as_str(), trace.output.as_str())).collect();
            held.iter()
                .filter(|trace| table.get(trace.input.as_str()) == Some(&trace.output.as_str()))
                .count()
        }
    };
    let spec = Specialization::new(name, train.len(), held.len(), passed);
    let promoted = spec.should_promote();
    // The generated function must carry the same name the skill is saved under.
    let skill = if name.contains('_') { name.to_owned() } else { format!("learned_{name}") };
    let source = if promoted {
        Some(match kind {
            "classify" => ClassifierModel::train(train).render(&skill),
            _ => render_extract(&skill, train),
        })
    } else {
        None
    };
    Ok(DistillReport {
        skill,
        examples: train.len(),
        held_out: held.len(),
        passed,
        promoted,
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotes_only_with_enough_held_out_and_pass_rate() {
        assert!(Specialization::new("extract", 100, 20, 20).should_promote());
        // 19/20 = 0.95 meets the threshold.
        assert!(Specialization::new("extract", 100, 20, 19).should_promote());
        // 18/20 = 0.90 is below it.
        assert!(!Specialization::new("extract", 100, 20, 18).should_promote());
        // Too few held-out examples, even with 100%.
        assert!(!Specialization::new("extract", 5, 5, 5).should_promote());
        assert!(!Specialization::new("extract", 10, 0, 0).should_promote());
        // Held-out cannot exceed all recorded examples.
        assert!(!Specialization::new("extract", 10, 20, 20).should_promote());
    }

    #[test]
    fn custom_threshold_is_clamped() {
        let strict = Specialization::new("x", 100, 20, 19).with_threshold(0.99);
        assert!(!strict.should_promote());
        let loose = Specialization::new("x", 100, 20, 16).with_threshold(2.0);
        assert_eq!(loose.threshold, 1.0);
        assert!(!loose.should_promote());
    }
}
