//! Executable repository hygiene and structural contract checks.
//!
//! Encodes the mechanically verifiable rules that used to live only as prose in
//! `AGENTS.md`: public-repo secret/path hygiene, pinned FluidAudio fork
//! integrity (ADR-0038), single-user serde simplicity (no legacy aliases),
//! PEP 723 inline metadata on executable Python scripts, and unbroken internal
//! markdown links.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn tracked_files(root: &Path) -> Vec<String> {
    let output = Command::new("git")
        .args(["ls-files"])
        .current_dir(root)
        .output()
        .expect("git ls-files must run inside the repository");
    assert!(output.status.success(), "git ls-files failed");
    String::from_utf8(output.stdout)
        .expect("git ls-files output must be UTF-8")
        .lines()
        .map(str::to_string)
        .collect()
}

fn check_public_hygiene_text(path: &str, text: &str) -> Vec<String> {
    let home_mac = concat!("/", "Users", "/");
    let home_linux = concat!("/", "home", "/");
    let apple_dev = concat!("Apple", " Development");

    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        if line.contains(home_mac) && path != "scripts/verify-qwen3-asr-evidence.py" {
            violations.push(format!(
                "{path}:{line_no}: contains macOS home path ({home_mac}); use relative paths or $HOME"
            ));
        }
        if line.contains(home_linux) {
            violations.push(format!(
                "{path}:{line_no}: contains Linux home path ({home_linux}); use relative paths or $HOME"
            ));
        }
        if line.contains(apple_dev)
            && !matches!(
                path,
                "docs/notarized-distribution.md" | "tests/repo_hygiene.rs"
            )
        {
            violations.push(format!(
                "{path}:{line_no}: references '{apple_dev}' signing identity; use 'Parakeet Local Dev' or Developer ID"
            ));
        }
        if !matches!(
            path,
            "LICENSE-APACHE" | "LICENSE-MIT" | "THIRD_PARTY_NOTICES.md" | "tests/repo_hygiene.rs"
        ) {
            for token in line.split(|c: char| {
                c.is_whitespace() || matches!(c, '<' | '>' | '"' | '\'' | '(' | ')' | ',' | ';')
            }) {
                if let Some((local, domain)) = token.split_once('@') {
                    if !local.is_empty()
                        && !local.contains("://")
                        && !local.contains('/')
                        && domain.contains('.')
                        && !domain.starts_with('.')
                        && !domain.ends_with('.')
                        && !domain.eq_ignore_ascii_case("example.com")
                        && !domain.eq_ignore_ascii_case("users.noreply.github.com")
                        && domain
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
                        && local
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '+' | '-'))
                        && !local.starts_with("LEI16")
                        && !domain.ends_with(".mlmodelc")
                        && !domain.ends_with(".swift")
                        && !domain.ends_with(".rs")
                        && !domain.ends_with(".py")
                    {
                        violations.push(format!(
                            "{path}:{line_no}: possible email address {token:?} in public repo; remove or use example.com"
                        ));
                    }
                }
            }
        }
    }
    violations
}

fn check_fluidaudio_pin_text(package_swift: &str) -> Result<(), String> {
    let expected_url = "https://github.com/moorbrook/FluidAudio.git";
    if !package_swift.contains(expected_url) {
        return Err(format!(
            "Package.swift must depend on the moorbrook FluidAudio fork ({expected_url}); see ADR-0038"
        ));
    }
    let Some(pos) = package_swift.find(expected_url) else {
        unreachable!();
    };
    let tail = &package_swift[pos..];
    let end = tail.find(')').unwrap_or(tail.len());
    let decl = &tail[..end];
    if !decl.contains("revision:") || decl.contains("branch:") || decl.contains("from:") {
        return Err(
            "Package.swift must pin FluidAudio by exact `revision:` (never `branch:` or `from:`); see ADR-0038"
                .to_string(),
        );
    }
    let rev_start = decl
        .find("revision:")
        .and_then(|i| decl[i..].find('"').map(|q| i + q + 1))
        .ok_or_else(|| "Package.swift FluidAudio revision string missing".to_string())?;
    let rev_end = decl[rev_start..]
        .find('"')
        .map(|q| rev_start + q)
        .ok_or_else(|| "Package.swift FluidAudio revision string unterminated".to_string())?;
    let rev = &decl[rev_start..rev_end];
    if rev.len() != 40 || !rev.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!(
            "Package.swift FluidAudio revision must be a 40-char git SHA, got {rev:?}"
        ));
    }
    Ok(())
}

fn check_pep723_script(path: &str, text: &str) -> Result<(), String> {
    let is_executable =
        text.contains("if __name__ == \"__main__\":") || text.contains("if __name__ == '__main__':");
    if is_executable && !text.contains("# /// script") {
        return Err(format!(
            "{path}: executable Python script is missing PEP 723 `# /// script` inline metadata for `uv run`"
        ));
    }
    Ok(())
}

fn check_no_serde_aliases(path: &str, text: &str) -> Vec<String> {
    let mut violations = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        if trimmed.contains("#[serde(") && trimmed.contains("alias") {
            violations.push(format!(
                "{path}:{}: single-user app forbids serde compatibility aliases; rename the field directly",
                idx + 1
            ));
        }
    }
    violations
}

fn check_markdown_links(root: &Path, doc_rel: &str, text: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let doc_dir = root.join(doc_rel).parent().unwrap_or(root).to_path_buf();
    let mut in_fence = false;
    for (idx, line) in text.lines().enumerate() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let bytes = line.as_bytes();
        let mut cursor = 0;
        while let Some(open) = line[cursor..].find("](") {
            let start = cursor + open + 2;
            let Some(close_rel) = line[start..].find(')') else {
                break;
            };
            let target = line[start..start + close_rel].trim();
            cursor = start + close_rel + 1;
            if target.is_empty()
                || target.starts_with('#')
                || target.starts_with("http://")
                || target.starts_with("https://")
                || target.starts_with("mailto:")
                || target.contains('{')
                || (start >= 3 && bytes[start - 3] == b'`')
            {
                continue;
            }
            let path_part = target.split('#').next().unwrap_or("");
            if path_part.is_empty() {
                continue;
            }
            let resolved = doc_dir.join(path_part);
            if !resolved.exists() {
                violations.push(format!(
                    "{doc_rel}:{}: broken internal link target {target:?}",
                    idx + 1
                ));
            }
        }
    }
    violations
}

#[test]
fn tracked_files_preserve_public_repository_hygiene() {
    let root = repo_root();
    let mut violations = Vec::new();
    for rel in tracked_files(&root) {
        let full = root.join(&rel);
        if matches!(
            full.extension().and_then(|e| e.to_str()),
            Some("wav" | "png" | "icns" | "bin" | "lock" | "pdf")
        ) {
            continue;
        }
        if let Ok(text) = fs::read_to_string(&full) {
            violations.extend(check_public_hygiene_text(&rel, &text));
        }
    }
    assert!(
        violations.is_empty(),
        "public repo hygiene violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn fluidaudio_is_pinned_by_revision_and_not_vendored() {
    let root = repo_root();
    let pkg = fs::read_to_string(root.join("native/ParakeetCoreMLWorker/Package.swift"))
        .expect("Package.swift must exist");
    if let Err(err) = check_fluidaudio_pin_text(&pkg) {
        panic!("{err}");
    }
    let vendored = root.join("native/ParakeetCoreMLWorker/Sources/FluidAudio");
    assert!(
        !vendored.exists(),
        "FluidAudio must not be vendored at {} (ADR-0038)",
        vendored.display()
    );
}

#[test]
fn executable_python_scripts_carry_pep723_metadata() {
    let root = repo_root();
    let mut violations = Vec::new();
    for rel in tracked_files(&root) {
        if rel.starts_with("scripts/") && rel.ends_with(".py") {
            let text = fs::read_to_string(root.join(&rel)).expect("readable script");
            if let Err(err) = check_pep723_script(&rel, &text) {
                violations.push(err);
            }
        }
    }
    assert!(
        violations.is_empty(),
        "Python PEP 723 violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn rust_sources_contain_no_serde_backwards_compat_aliases() {
    let root = repo_root();
    let mut violations = Vec::new();
    for rel in tracked_files(&root) {
        if rel.starts_with("src/") && rel.ends_with(".rs") {
            let text = fs::read_to_string(root.join(&rel)).expect("readable source");
            violations.extend(check_no_serde_aliases(&rel, &text));
        }
    }
    assert!(
        violations.is_empty(),
        "serde alias violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn internal_markdown_links_resolve_to_existing_files() {
    let root = repo_root();
    let mut violations = Vec::new();
    for rel in tracked_files(&root) {
        if rel.ends_with(".md") {
            let text = fs::read_to_string(root.join(&rel)).expect("readable markdown");
            violations.extend(check_markdown_links(&root, &rel, &text));
        }
    }
    assert!(
        violations.is_empty(),
        "broken markdown links:\n{}",
        violations.join("\n")
    );
}

#[test]
fn hygiene_checks_catch_planted_violations() {
    let bad_home = format!("let p = \"{}alice/repo\";", concat!("/", "Users", "/"));
    assert!(!check_public_hygiene_text("src/example.rs", &bad_home).is_empty());
    let bad_cert = format!("SIGN_ID=\"{}: Me\"", concat!("Apple", " Development"));
    assert!(!check_public_hygiene_text("scripts/build.sh", &bad_cert).is_empty());
    assert!(
        !check_public_hygiene_text("src/example.rs", "contact = \"alice@company.org\"").is_empty()
    );
    assert!(
        check_public_hygiene_text("src/example.rs", "contact = \"you@example.com\"").is_empty()
    );
    assert!(check_fluidaudio_pin_text(
        ".package(url: \"https://github.com/moorbrook/FluidAudio.git\", branch: \"main\")"
    )
    .is_err());
    assert!(check_pep723_script("scripts/foo.py", "if __name__ == \"__main__\":\n    pass\n")
        .is_err());
    assert!(!check_no_serde_aliases("src/settings.rs", "#[serde(alias = \"old_name\")]").is_empty());
    assert!(!check_markdown_links(&repo_root(), "README.md", "See [x](docs/nope.md).").is_empty());
}
