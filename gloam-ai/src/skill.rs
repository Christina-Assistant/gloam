//! Verified skill library (L1 growth): AI-written functions saved as typed modules
//! with metadata, provenance and tests.
//!
//! Layout under `<project>/.gloam/skills/`:
//!
//! ```text
//! parse_startup_log.glm    the Gloam source (importable module)
//! parse_startup_log.json   metadata: signature, capabilities, status, provenance
//! ```
//!
//! Nothing should be promoted to `Verified`/`Reviewed` without passing `gloam check`
//! and its spec; the store only tracks state and detects source drift.

use crate::json::Json;
use crate::provenance::{source_hash, Origin, Provenance};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillStatus {
    /// Just generated, not yet verified.
    Draft,
    /// Passed `gloam check` and its spec (deterministic assertions).
    Verified,
    /// Verified and reviewed by a person; allowed into CI gates.
    Reviewed,
}

impl SkillStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            SkillStatus::Draft => "draft",
            SkillStatus::Verified => "verified",
            SkillStatus::Reviewed => "reviewed",
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "draft" => Ok(SkillStatus::Draft),
            "verified" => Ok(SkillStatus::Verified),
            "reviewed" => Ok(SkillStatus::Reviewed),
            other => Err(format!(
                "unknown skill status '{other}' (expected draft, verified or reviewed)"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    /// Also the module name: lowercase ASCII letters, digits and `_`.
    pub name: String,
    pub description: String,
    /// Display signature, e.g. `fn parse(line: str) -> Event`.
    pub signature: String,
    /// Effects the skill needs: `pure`, `fs.read`, `net`, `ai`, ...
    pub capabilities: Vec<String>,
    pub status: SkillStatus,
    pub provenance: Provenance,
}

impl Skill {
    /// Create a draft skill with AI provenance for `source`.
    pub fn draft(
        name: impl Into<String>,
        description: impl Into<String>,
        signature: impl Into<String>,
        capabilities: Vec<String>,
        model: impl Into<String>,
        prompt_version: impl Into<String>,
        source: &str,
    ) -> Self {
        Self::new(
            name,
            description,
            signature,
            capabilities,
            model,
            prompt_version,
            Origin::Ai,
            source,
        )
    }

    /// Create a draft skill with explicit provenance. The caller sets `status`
    /// (e.g. `Verified` only after `gloam check` passed).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        signature: impl Into<String>,
        capabilities: Vec<String>,
        model: impl Into<String>,
        prompt_version: impl Into<String>,
        origin: Origin,
        source: &str,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            signature: signature.into(),
            capabilities,
            status: SkillStatus::Draft,
            provenance: Provenance::new(model, prompt_version, origin, source),
        }
    }

    pub fn to_json(&self) -> Json {
        Json::object(vec![
            ("name", Json::str(&self.name)),
            ("description", Json::str(&self.description)),
            ("signature", Json::str(&self.signature)),
            (
                "capabilities",
                Json::Array(self.capabilities.iter().map(Json::str).collect()),
            ),
            ("status", Json::str(self.status.as_str())),
            ("provenance", self.provenance.to_json()),
        ])
    }

    pub fn from_json(value: &Json) -> Result<Self, String> {
        let field = |name: &str| -> Result<&Json, String> {
            value.get(name).ok_or_else(|| format!("missing field '{name}'"))
        };
        let string = |name: &str| -> Result<String, String> {
            field(name)?
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("'{name}' must be a string"))
        };
        let capabilities = field("capabilities")?
            .as_array()
            .ok_or("'capabilities' must be an array")?
            .iter()
            .map(|item| item.as_str().map(str::to_owned).ok_or("capabilities must be strings"))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            name: string("name")?,
            description: string("description")?,
            signature: string("signature")?,
            capabilities,
            status: SkillStatus::parse(&string("status")?)?,
            provenance: Provenance::from_json(field("provenance")?)?,
        })
    }
}

/// Directory-backed skill store. Root defaults to `<project>/.gloam/skills`.
#[derive(Debug, Clone)]
pub struct SkillStore {
    root: PathBuf,
}

impl SkillStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// `<project>/.gloam/skills`
    pub fn in_project(project: &Path) -> Self {
        Self::new(project.join(".gloam").join("skills"))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn source_path(&self, name: &str) -> PathBuf {
        self.root.join(format!("{name}.glm"))
    }

    fn meta_path(&self, name: &str) -> PathBuf {
        self.root.join(format!("{name}.json"))
    }

    /// Save `source` as `<name>.glm` plus `<name>.json` metadata. The provenance hash
    /// is recomputed from `source`; the returned skill reflects what was written.
    pub fn save(&self, mut skill: Skill, source: &str) -> Result<Skill, String> {
        check_name(&skill.name)?;
        fs::create_dir_all(&self.root)
            .map_err(|e| format!("cannot create {}: {e}", self.root.display()))?;
        skill.provenance.source_hash = source_hash(source);
        fs::write(self.source_path(&skill.name), source)
            .map_err(|e| format!("cannot write {}: {e}", self.source_path(&skill.name).display()))?;
        fs::write(self.meta_path(&skill.name), skill.to_json().compact())
            .map_err(|e| format!("cannot write {}: {e}", self.meta_path(&skill.name).display()))?;
        Ok(skill)
    }

    pub fn load(&self, name: &str) -> Result<Skill, String> {
        check_name(name)?;
        let path = self.meta_path(name);
        let text = fs::read_to_string(&path).map_err(|e| format!("skill '{name}' not found ({e})"))?;
        let value = Json::parse(&text).map_err(|e| format!("invalid metadata in {}: {e}", path.display()))?;
        Skill::from_json(&value)
    }

    pub fn source(&self, name: &str) -> Result<String, String> {
        check_name(name)?;
        let path = self.source_path(name);
        fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))
    }

    pub fn exists(&self, name: &str) -> bool {
        is_valid_name(name) && self.meta_path(name).is_file() && self.source_path(name).is_file()
    }

    /// All skills, sorted by name. An absent directory is an empty library.
    pub fn list(&self) -> Result<Vec<Skill>, String> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("cannot read {}: {e}", self.root.display())),
        };
        let mut skills = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let text = fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let value = Json::parse(&text).map_err(|e| format!("invalid metadata in {}: {e}", path.display()))?;
            let skill = Skill::from_json(&value).map_err(|e| format!("invalid metadata in {}: {e}", path.display()))?;
            skills.push(skill);
        }
        skills.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(skills)
    }

    /// Does the current `.glm` source still match the hash stored in its metadata?
    pub fn verify(&self, name: &str) -> Result<bool, String> {
        let skill = self.load(name)?;
        let source = self.source(name)?;
        Ok(skill.provenance.source_hash == source_hash(&source))
    }

    pub fn promote(&self, name: &str, status: SkillStatus) -> Result<Skill, String> {
        let mut skill = self.load(name)?;
        skill.status = status;
        fs::write(self.meta_path(name), skill.to_json().compact())
            .map_err(|e| format!("cannot write {}: {e}", self.meta_path(name).display()))?;
        Ok(skill)
    }

    pub fn remove(&self, name: &str) -> Result<(), String> {
        check_name(name)?;
        if !self.exists(name) {
            return Err(format!("skill '{name}' not found"));
        }
        for path in [self.source_path(name), self.meta_path(name)] {
            fs::remove_file(&path).map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
        }
        Ok(())
    }

    /// Simple substring search over name, description and signature. A vector
    /// (embedding) index can replace this later without changing the API.
    pub fn search(&self, query: &str) -> Result<Vec<Skill>, String> {
        let needle = query.to_lowercase();
        Ok(self
            .list()?
            .into_iter()
            .filter(|skill| {
                skill.name.to_lowercase().contains(&needle)
                    || skill.description.to_lowercase().contains(&needle)
                    || skill.signature.to_lowercase().contains(&needle)
            })
            .collect())
    }
}

/// Skill names double as file names and future module names.
pub fn is_valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn check_name(name: &str) -> Result<(), String> {
    if is_valid_name(name) {
        Ok(())
    } else {
        Err(format!(
            "invalid skill name '{name}': use lowercase letters, digits and '_' (must not start with a digit)"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(name: &str) -> (SkillStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "gloam-ai-skills-{name}-{}-{}",
            std::process::id(),
            crate::provenance::now_unix()
        ));
        let _ = fs::remove_dir_all(&dir);
        (SkillStore::new(&dir), dir)
    }

    fn sample(name: &str, source: &str) -> Skill {
        Skill::draft(
            name,
            "extract startup events",
            "fn parse(line: str) -> Event",
            vec!["pure".to_owned()],
            "vesper",
            "v1",
            source,
        )
    }

    #[test]
    fn save_load_list_verify_remove() {
        let (store, dir) = store("basic");
        let source = "fn parse(line: str) -> str => line;\n";
        let saved = store.save(sample("parse_line", source), source).unwrap();
        assert_eq!(saved.provenance.source_hash, source_hash(source));
        assert_eq!(saved.status, SkillStatus::Draft);

        assert!(store.exists("parse_line"));
        assert_eq!(store.source("parse_line").unwrap(), source);
        assert!(store.verify("parse_line").unwrap());

        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "parse_line");

        let promoted = store.promote("parse_line", SkillStatus::Verified).unwrap();
        assert_eq!(promoted.status, SkillStatus::Verified);
        assert_eq!(store.load("parse_line").unwrap().status, SkillStatus::Verified);

        // Editing the source without going through the store is detected.
        fs::write(dir.join("parse_line.glm"), "fn parse(line: str) -> str => \"x\";\n").unwrap();
        assert!(!store.verify("parse_line").unwrap());

        store.remove("parse_line").unwrap();
        assert!(!store.exists("parse_line"));
        assert!(store.load("parse_line").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_unsafe_names() {
        let (store, _dir) = store("names");
        for bad in ["", "Parse", "1abc", "../x", "a-b", "a/b"] {
            assert!(!is_valid_name(bad), "{bad:?}");
            assert!(store.save(sample(bad, "fn a() => 1;"), "fn a() => 1;").is_err());
            assert!(store.load(bad).is_err());
        }
        assert!(is_valid_name("parse_startup_log2"));
        assert!(is_valid_name("_helper"));
    }

    #[test]
    fn missing_dir_lists_empty_and_search_matches_fields() {
        let (store, dir) = store("search");
        assert!(store.list().unwrap().is_empty());
        let a_src = "fn parse_startup_log(path: str) -> [str] => read_lines(path);";
        let b_src = "fn count_errors(lines: [str]) -> int => lines.len();";
        store.save(sample("parse_startup_log", a_src), a_src).unwrap();
        store.save(sample("count_errors", b_src), b_src).unwrap();
        assert_eq!(store.search("parse_startup").unwrap().len(), 1);
        assert_eq!(store.search("ERRORS").unwrap()[0].name, "count_errors");
        assert!(store.search("nothing").unwrap().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
