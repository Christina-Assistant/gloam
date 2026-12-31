//! `gloam.toml`: the one place where a project names the code it depends on.
//!
//! ```text
//! [dependencies]
//! logs = "libs/log_utils"                                   # a directory
//! kpi = "../shared/kpi.glm"                                 # a file
//! boot = { git = "https://example.com/boot.git", rev = "v1.0" }   # a package
//! ```
//!
//! `[ai]` configures the optional AI bridge (`gloam do`, `std/ai`):
//!
//! ```text
//! [ai]
//! base_url = "http://127.0.0.1:8000/v1"
//! model = "vesper"
//! api_key_env = "VESPER_API_KEY"
//! temperature = 0.0
//! max_tokens = 512
//! timeout_secs = 120
//! retries = 2
//! ```
//!
//! Only this small subset of TOML is read. Paths are taken literally (backslashes
//! and network shares work) and are relative to the file that declares them.
//!
//! Packages are downloaded only by [`Manifest::fetch`] (`gloam fetch`), with the
//! system `git`, into `.gloam/packages/`. Running a script never uses the network.
//! `gloam.lock` records the commit each package resolved to, so that a moved tag
//! cannot change what runs.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const FILE_NAME: &str = "gloam.toml";
pub const LOCK_NAME: &str = "gloam.lock";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dependency {
    Path(PathBuf),
    Git { url: String, rev: String },
}

/// The declared dependencies and AI settings; empty when the project has no manifest.
#[derive(Debug, Clone, Default)]
pub struct Manifest {
    root: PathBuf,
    dependencies: HashMap<String, Dependency>,
    ai: BTreeMap<String, String>,
}

impl Manifest {
    /// Read the nearest `gloam.toml` in `start` or one of its parents.
    pub fn find(start: &Path) -> Result<Self, String> {
        let base = if start.is_absolute() {
            start.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|e| format!("cannot find the current directory: {e}"))?
                .join(start)
        };
        let Some(root) = base.ancestors().find(|dir| dir.join(FILE_NAME).is_file()) else {
            return Ok(Self::default());
        };
        let file = root.join(FILE_NAME);
        let text = std::fs::read_to_string(&file).map_err(|e| format!("cannot read {}: {e}", file.display()))?;
        let parsed = parse(&text).map_err(|msg| format!("{}: {msg}", file.display()))?;
        let dependencies = parsed
            .dependencies
            .into_iter()
            .map(|(name, dependency)| match dependency {
                Dependency::Path(path) => (name, Dependency::Path(root.join(path))),
                git => (name, git),
            })
            .collect();
        Ok(Self {
            root: root.to_path_buf(),
            dependencies,
            ai: parsed.ai,
        })
    }

    /// The directory containing `gloam.toml`.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Raw `[ai]` entries, in order.
    pub fn ai(&self) -> &BTreeMap<String, String> {
        &self.ai
    }

    fn package_dir(&self, name: &str) -> PathBuf {
        self.root.join(".gloam").join("packages").join(name)
    }

    /// The file an import refers to, if its first segment is a declared name.
    pub fn resolve(&self, import: &str) -> Result<Option<PathBuf>, String> {
        let (name, rest) = match import.split_once('/') {
            Some((name, rest)) => (name, Some(rest)),
            None => (import, None),
        };
        let Some(dependency) = self.dependencies.get(name) else { return Ok(None) };
        let target = match dependency {
            Dependency::Path(path) => path.clone(),
            Dependency::Git { .. } => {
                let dir = self.package_dir(name);
                if !dir.is_dir() {
                    return Err(format!("package '{name}' is not downloaded; run `gloam fetch`"));
                }
                dir
            }
        };
        Ok(Some(match rest {
            Some(rest) => target.join(rest),
            None if target.extension().is_some_and(|e| e == "glm") => target,
            None => target.join("lib.glm"),
        }))
    }

    /// Download every git dependency and check out the locked commit, or the `rev`
    /// for a new entry. Returns one line per package.
    pub fn fetch(&self) -> Result<Vec<String>, String> {
        let lock_file = self.root.join(LOCK_NAME);
        let locked = read_lock(&std::fs::read_to_string(&lock_file).unwrap_or_default());
        let mut next = BTreeMap::new();
        let mut report = Vec::new();
        // Sorted, so that the output and the lock file do not change between runs.
        let ordered: BTreeMap<_, _> = self.dependencies.iter().collect();
        for (name, dependency) in ordered {
            let Dependency::Git { url, rev } = dependency else { continue };
            let dir = self.package_dir(name);
            let packages = self.root.join(".gloam").join("packages");
            std::fs::create_dir_all(&packages).map_err(|e| format!("cannot create {}: {e}", packages.display()))?;
            if dir.join(".git").is_dir() {
                git(&dir, &["remote", "set-url", "origin", url])?;
                git(&dir, &["fetch", "--quiet", "--tags", "origin"])?;
            } else {
                git(&packages, &["clone", "--quiet", "--no-checkout", "--", url, name])?;
            }
            // A lock entry holds only while the manifest asks for the same thing.
            let pinned = locked
                .get(name.as_str())
                .filter(|entry| entry.rev == *rev && entry.url == *url);
            let wanted = pinned.map_or(rev.as_str(), |entry| entry.commit.as_str());
            git(&dir, &["checkout", "--quiet", "--detach", wanted])?;
            let commit = git(&dir, &["rev-parse", "HEAD"])?;
            report.push(format!("{name} {rev} -> {commit}"));
            next.insert(
                name.clone(),
                Locked {
                    commit,
                    rev: rev.clone(),
                    url: url.clone(),
                },
            );
        }
        if !next.is_empty() {
            let mut text = String::from("# Written by `gloam fetch`. Commit this file.\n");
            for (name, entry) in &next {
                text.push_str(&format!("{name}\t{}\t{}\t{}\n", entry.commit, entry.rev, entry.url));
            }
            std::fs::write(&lock_file, text).map_err(|e| format!("cannot write {}: {e}", lock_file.display()))?;
        }
        Ok(report)
    }
}

struct Locked {
    commit: String,
    rev: String,
    url: String,
}

fn read_lock(text: &str) -> HashMap<String, Locked> {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let mut fields = line.split('\t');
            let (name, commit, rev, url) = (fields.next()?, fields.next()?, fields.next()?, fields.next()?);
            // The commit goes on a git command line, so only a hash is accepted.
            if commit.is_empty() || !commit.chars().all(|c| c.is_ascii_hexdigit()) {
                return None;
            }
            let entry = Locked {
                commit: commit.to_string(),
                rev: rev.to_string(),
                url: url.to_string(),
            };
            Some((name.to_string(), entry))
        })
        .collect()
}

fn git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .map_err(|e| format!("cannot run git: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("git {} failed: {}", args.join(" "), stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// A quoted string at the start of `text`, and what follows it.
fn quoted(text: &str) -> Option<(&str, &str)> {
    text.trim().strip_prefix('"')?.split_once('"')
}

fn is_comment_or_empty(text: &str) -> bool {
    let text = text.trim();
    text.is_empty() || text.starts_with('#')
}

/// `{ git = "url", rev = "tag or commit" }` without the opening brace.
fn parse_git(body: &str) -> Result<Dependency, &'static str> {
    const EXPECTED: &str = "expected { git = \"url\", rev = \"tag or commit\" }";
    let (body, tail) = body.split_once('}').ok_or(EXPECTED)?;
    if !is_comment_or_empty(tail) {
        return Err(EXPECTED);
    }
    let (mut url, mut rev) = (None, None);
    for field in body.split(',') {
        let (key, value) = field.split_once('=').ok_or(EXPECTED)?;
        let (value, rest) = quoted(value).ok_or(EXPECTED)?;
        if !rest.trim().is_empty() {
            return Err(EXPECTED);
        }
        match key.trim() {
            "git" => url = Some(value.to_string()),
            "rev" => rev = Some(value.to_string()),
            _ => return Err(EXPECTED),
        }
    }
    let (Some(url), Some(rev)) = (url, rev) else { return Err(EXPECTED) };
    // Other transports (`ext::`, say) can run commands.
    if !["https://", "ssh://", "git@", "file://"].iter().any(|p| url.starts_with(p)) {
        return Err("a git url must start with https://, ssh://, git@ or file://");
    }
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/');
    if rev.is_empty() || rev.starts_with('-') || !rev.chars().all(plain) {
        return Err("rev must be a tag or a commit");
    }
    Ok(Dependency::Git { url, rev })
}

#[derive(Debug, Default)]
struct Parsed {
    dependencies: Vec<(String, Dependency)>,
    ai: BTreeMap<String, String>,
}

fn parse(text: &str) -> Result<Parsed, String> {
    #[derive(PartialEq)]
    enum Section {
        None,
        Dependencies,
        Ai,
    }
    let mut section = Section::None;
    let mut out = Parsed::default();
    for (index, line) in text.lines().enumerate() {
        // Editors on Windows may start the file with a byte order mark.
        let line = line.trim_start_matches('\u{feff}').trim();
        if is_comment_or_empty(line) {
            continue;
        }
        let bad = |why: &str| format!("line {}: {why}", index + 1);
        if line.starts_with('[') {
            section = match line {
                "[dependencies]" => Section::Dependencies,
                "[ai]" => Section::Ai,
                _ => return Err(bad("only the [dependencies] and [ai] sections are known")),
            };
            continue;
        }
        let (name, value) = line.split_once('=').ok_or_else(|| bad("expected name = value"))?;
        let name = name.trim();
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') {
            return Err(bad("a name may only contain letters, digits, '_' and '-'"));
        }
        let value = value.trim();
        match section {
            Section::None => return Err(bad("entries belong under [dependencies] or [ai]")),
            Section::Ai => {
                const KNOWN: &[&str] = &[
                    "base_url",
                    "model",
                    "api_key_env",
                    "provider",
                    "temperature",
                    "max_tokens",
                    "timeout_secs",
                    "retries",
                    "prompt_version",
                ];
                if !KNOWN.contains(&name) {
                    return Err(bad("unknown [ai] setting (known: base_url, model, api_key_env, provider, temperature, max_tokens, timeout_secs, retries, prompt_version)"));
                }
                let raw = match quoted(value) {
                    Some((text, tail)) if is_comment_or_empty(tail) => text.to_string(),
                    None if !value.is_empty() && !value.contains(char::is_whitespace) => {
                        value.split('#').next().unwrap_or_default().trim().to_string()
                    }
                    _ => return Err(bad("expected a quoted string or a number")),
                };
                if raw.is_empty() {
                    return Err(bad("a setting cannot be empty"));
                }
                if out.ai.contains_key(name) {
                    return Err(bad("this setting is declared twice"));
                }
                out.ai.insert(name.to_string(), raw);
            }
            Section::Dependencies => {
                let expected = "expected name = \"path\" or name = { git = .., rev = .. }";
                let dependency = if let Some(body) = value.strip_prefix('{') {
                    parse_git(body).map_err(bad)?
                } else {
                    let (path, tail) = quoted(value).ok_or_else(|| bad(expected))?;
                    if path.is_empty() || !is_comment_or_empty(tail) {
                        return Err(bad(expected));
                    }
                    Dependency::Path(PathBuf::from(path))
                };
                if out.dependencies.iter().any(|(existing, _)| existing == name) {
                    return Err(bad("this name is declared twice"));
                }
                out.dependencies.push((name.to_string(), dependency));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{parse, Dependency};
    use std::path::PathBuf;

    #[test]
    fn reads_paths_and_packages() {
        let text = "# shared\n[dependencies]\nlogs = \"libs/logs\"  # dir\nkpi = { git = \"https://h/kpi.git\", rev = \"v1.0\" }\n";
        let entries = parse(text).unwrap().dependencies;
        assert_eq!(entries[0], ("logs".to_string(), Dependency::Path(PathBuf::from("libs/logs"))));
        let package = Dependency::Git {
            url: "https://h/kpi.git".to_string(),
            rev: "v1.0".to_string(),
        };
        assert_eq!(entries[1], ("kpi".to_string(), package));
    }

    #[test]
    fn reads_ai_settings() {
        let text = "[ai]\nbase_url = \"http://127.0.0.1:8000/v1\"\nmodel = \"vesper\"\ntemperature = 0.2\nretries = 3\n";
        let parsed = parse(text).unwrap();
        assert_eq!(parsed.ai["base_url"], "http://127.0.0.1:8000/v1");
        assert_eq!(parsed.ai["temperature"], "0.2");
        assert_eq!(parsed.ai["retries"], "3");
        assert!(parse("[ai]\nunknown = \"x\"\n").unwrap_err().contains("unknown [ai] setting"));
    }

    #[test]
    fn rejects_mistakes_with_the_line() {
        for (text, needle) in [
            ("[package]\n", "line 1: only the [dependencies] and [ai]"),
            ("a = \"x\"\n", "belong under"),
            ("[dependencies]\na = x\n", "line 2: expected"),
            ("[dependencies]\n./a = \"x\"\n", "may only contain"),
            ("[dependencies]\na = \"x\"\na = \"y\"\n", "declared twice"),
            ("[dependencies]\na = { git = \"https://h/a\" }\n", "expected {"),
            ("[dependencies]\na = { git = \"ext::sh -c x\", rev = \"v1\" }\n", "must start with"),
            ("[dependencies]\na = { git = \"https://h/a\", rev = \"--force\" }\n", "rev must be"),
        ] {
            let message = parse(text).unwrap_err();
            assert!(message.contains(needle), "{text:?}: {message}");
        }
    }
}
