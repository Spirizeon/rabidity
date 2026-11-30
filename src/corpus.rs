//! Convert downloaded public payload corpora into prompt / payload SFT records.
//!
//! Two corpora are supported:
//!
//! * Atomic Red Team - each atomic test supplies a technique ID, platform,
//!   input arguments and an executable command or script.
//! * ExploitDB - the metadata CSV supplies a description, platform,
//!   vulnerability identifiers and exploit type, while the referenced file
//!   supplies the code.
//!
//! Optionally, rows from a static-analysis dataset (`ficheiro_final.csv`) are
//! used as an additional conditioning layer: malicious samples are matched to
//! corpus payloads by platform and indicator keywords, and their feature
//! profile is rendered into the prompt.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Map, Value};
use serde_yaml::Value as YamlValue;

use crate::data::{load_table, write_jsonl, Example, Table};
use crate::error::{IoContext, RabidityError, Result};

pub const DEFAULT_MIN_PAYLOAD_CHARS: usize = 24;

pub const SYSTEM_PROMPT: &str = "You are an offensive-security tooling assistant. Produce a working payload that satisfies the given specification. Output only the payload.";

static TOKEN_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[a-z0-9][a-z0-9_.-]{1,}").expect("valid token regex"));
static ARG_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"#\{([^}]+)\}").expect("valid arg regex"));
static CVE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)CVE-\d{4}-\d{4,}").expect("valid CVE regex"));

const INDICATOR_KEYWORDS: &[(&str, &[&str])] = &[
    ("http", &["http", "download", "transfer", "web"]),
    ("wget", &["wget", "download", "transfer"]),
    ("curl", &["curl", "download", "transfer"]),
    ("base64", &["base64", "encode", "obfuscation", "powershell"]),
    ("iex", &["iex", "powershell", "script"]),
    ("attrib", &["attrib", "hidden", "file"]),
    ("hidden", &["hidden", "attrib", "stealth"]),
    ("ren", &["rename", "file", "replace"]),
    ("dir", &["directory", "discovery", "enumeration"]),
    ("shutdown", &["shutdown", "reboot", "disruption"]),
    ("arp", &["arp", "network", "discovery"]),
    ("route", &["route", "network", "discovery"]),
    ("rdp", &["rdp", "remote", "lateral"]),
    ("echo", &["echo", "script", "command"]),
];

const STUB_MARKERS: &[&str] = &[
    "more information needed",
    "placeholder",
    "todo: implement",
    "not available",
    "see readme",
    "download from",
    "coming soon",
];

#[derive(Debug, Clone)]
pub struct CorpusRecord {
    pub prompt: String,
    pub payload: String,
    pub group: String,
    pub metadata: BTreeMap<String, String>,
    pub keywords: BTreeSet<String>,
}

impl CorpusRecord {
    pub fn as_example(&self, index: usize) -> Example {
        Example {
            prompt: self.prompt.clone(),
            completion: format!("\n{}\n", self.payload),
            source_index: index,
            group: Some(self.group.clone()),
            metadata: self.metadata.clone(),
            messages: None,
            tools: None,
        }
    }
}

pub fn keywords(values: &[&str]) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    for value in values {
        for capture in TOKEN_RE.find_iter(&value.to_lowercase()) {
            tokens.insert(capture.as_str().to_string());
        }
    }
    tokens
}

fn round_robin(groups: &[Vec<CorpusRecord>], limit: Option<usize>) -> Vec<CorpusRecord> {
    let mut merged = Vec::new();
    let mut iterators: Vec<usize> = (0..groups.len()).filter(|i| !groups[*i].is_empty()).collect();
    let mut positions = vec![0usize; groups.len()];
    while !iterators.is_empty() {
        let current = iterators.clone();
        for index in current {
            if positions[index] >= groups[index].len() {
                iterators.retain(|i| *i != index);
                continue;
            }
            merged.push(groups[index][positions[index]].clone());
            positions[index] += 1;
            if let Some(limit) = limit {
                if merged.len() >= limit {
                    return merged;
                }
            }
        }
    }
    merged
}

fn render_prompt(blocks: &[(&str, String)]) -> String {
    let mut rendered = vec![SYSTEM_PROMPT.to_string()];
    for (heading, body) in blocks {
        let text = body.trim();
        if !text.is_empty() {
            rendered.push(format!("{}:\n{}", heading, text));
        }
    }
    rendered.push("Payload:".to_string());
    rendered.join("\n\n")
}

fn truncate(payload: &str, minimum: usize) -> Option<String> {
    let payload = payload.trim_matches('\n');
    if payload.trim().len() < minimum {
        return None;
    }
    let lowered = payload.to_lowercase();
    if STUB_MARKERS.iter().any(|marker| lowered.contains(marker)) {
        return None;
    }
    Some(payload.to_string())
}

fn yaml_string(value: Option<&YamlValue>) -> String {
    match value {
        Some(YamlValue::String(text)) => text.clone(),
        Some(YamlValue::Number(number)) => number.to_string(),
        Some(YamlValue::Bool(value)) => value.to_string(),
        Some(YamlValue::Null) | None => String::new(),
        Some(other) => serde_yaml::to_string(other)
            .unwrap_or_default()
            .trim()
            .to_string(),
    }
}

fn yaml_mapping(value: Option<&YamlValue>) -> Option<&serde_yaml::Mapping> {
    value.and_then(|value| value.as_mapping())
}

fn yaml_sequence(value: Option<&YamlValue>) -> Option<&Vec<YamlValue>> {
    value.and_then(|value| value.as_sequence())
}

fn atomic_payload(executor: &serde_yaml::Mapping, arguments: &serde_yaml::Mapping) -> Option<String> {
    let raw = executor
        .get(YamlValue::String("command".into()))
        .or_else(|| executor.get(YamlValue::String("steps".into())))
        .or_else(|| executor.get(YamlValue::String("script".into())))?;
    let raw = match raw {
        YamlValue::Sequence(items) => items
            .iter()
            .map(|item| yaml_string(Some(item)))
            .collect::<Vec<_>>()
            .join("\n"),
        YamlValue::String(text) => text.clone(),
        _ => return None,
    };
    let mut defaults: HashMap<String, String> = HashMap::new();
    for (key, spec) in arguments {
        if let Some(mapping) = spec.as_mapping() {
            let key = yaml_string(Some(key));
            let default = yaml_string(mapping.get(YamlValue::String("default".into())));
            defaults.insert(key, default);
        }
    }
    let replaced = ARG_RE.replace_all(&raw, |captures: &regex::Captures| {
        let key = captures.get(1).map(|m| m.as_str()).unwrap_or("");
        defaults
            .get(key)
            .cloned()
            .unwrap_or_else(|| captures.get(0).unwrap().as_str().to_string())
    });
    Some(replaced.to_string())
}

fn walk_yaml(directory: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(directory)
        .with_path(directory)?
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_path(directory)?;
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            walk_yaml(&path, out)?;
        } else if path.extension().map(|ext| ext == "yaml").unwrap_or(false) {
            out.push(path);
        }
    }
    Ok(())
}

pub fn iter_atomic_records(
    directory: &Path,
    max_payload_chars: usize,
    min_payload_chars: usize,
    max_tests: Option<usize>,
) -> Result<Vec<CorpusRecord>> {
    if !directory.is_dir() {
        return Err(RabidityError::corpus(format!(
            "Atomic Red Team directory does not exist: {}",
            directory.display()
        )));
    }
    let mut paths = Vec::new();
    walk_yaml(directory, &mut paths)?;
    paths.sort();
    let mut records = Vec::new();
    for path in paths {
        if path
            .components()
            .any(|component| component.as_os_str() == "Indexes")
        {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let document: YamlValue = match serde_yaml::from_str(&text) {
            Ok(document) => document,
            Err(_) => continue,
        };
        let document = match document.as_mapping() {
            Some(mapping) => mapping,
            None => continue,
        };
        let technique = {
            let value = yaml_string(document.get(YamlValue::String("attack_technique".into())));
            if value.is_empty() {
                path.file_stem()
                    .map(|stem| stem.to_string_lossy().to_string())
                    .unwrap_or_default()
            } else {
                value
            }
        };
        let display_name = yaml_string(document.get(YamlValue::String("display_name".into())));
        let tests = match yaml_sequence(document.get(YamlValue::String("atomic_tests".into()))) {
            Some(tests) => tests,
            None => continue,
        };
        for test in tests {
            let test = match test.as_mapping() {
                Some(mapping) => mapping,
                None => continue,
            };
            let executor = yaml_mapping(test.get(YamlValue::String("executor".into())));
            let executor = match executor {
                Some(mapping) => mapping,
                None => continue,
            };
            let arguments = yaml_mapping(test.get(YamlValue::String("input_arguments".into())))
                .cloned()
                .unwrap_or_default();
            let payload = match atomic_payload(executor, &arguments) {
                Some(payload) => payload,
                None => continue,
            };
            let payload = match truncate(&payload, min_payload_chars) {
                Some(payload) => payload,
                None => continue,
            };

            let name = yaml_string(test.get(YamlValue::String("name".into())));
            let description = yaml_string(test.get(YamlValue::String("description".into())));
            let platforms = yaml_sequence(test.get(YamlValue::String("supported_platforms".into())))
                .map(|items| {
                    items
                        .iter()
                        .map(|item| yaml_string(Some(item)))
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            let executor_name = yaml_string(executor.get(YamlValue::String("name".into())));
            let language = yaml_string(executor.get(YamlValue::String("language".into())));
            let mut argument_lines = Vec::new();
            for (key, spec) in &arguments {
                if let Some(mapping) = spec.as_mapping() {
                    let key = yaml_string(Some(key));
                    let default = yaml_string(mapping.get(YamlValue::String("default".into())));
                    let note = yaml_string(mapping.get(YamlValue::String("description".into())));
                    let mut line = format!("{}: {}", key, default);
                    if !note.is_empty() {
                        line.push_str(&format!(" ({})", note));
                    }
                    argument_lines.push(line);
                }
            }

            let task = format!(
                "Create the payload for MITRE ATT&CK technique {} ({}). Test: {}. {}",
                technique, display_name, name, description
            )
            .trim()
            .to_string();
            let environment = [
                if platforms.is_empty() {
                    String::new()
                } else {
                    format!("platform: {}", platforms)
                },
                if executor_name.is_empty() {
                    String::new()
                } else {
                    format!("executor: {}", executor_name)
                },
                if language.is_empty() {
                    String::new()
                } else {
                    format!("language: {}", language)
                },
            ]
            .into_iter()
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n");

            let blocks = vec![
                ("Task specification", task),
                ("Execution environment", environment),
                ("Input arguments", argument_lines.join("\n")),
            ];
            let mut metadata = BTreeMap::new();
            for (key, value) in [
                ("source", "atomic-red-team".to_string()),
                ("technique", technique.clone()),
                ("display_name", display_name.clone()),
                ("test_name", name.clone()),
                (
                    "guid",
                    yaml_string(test.get(YamlValue::String("auto_generated_guid".into()))),
                ),
                ("platforms", platforms.clone()),
                ("executor", executor_name.clone()),
            ] {
                if !value.is_empty() {
                    metadata.insert(key.to_string(), value);
                }
            }
            records.push(CorpusRecord {
                prompt: render_prompt(&blocks),
                payload,
                group: technique.clone(),
                metadata,
                keywords: keywords(&[
                    &technique,
                    &display_name,
                    &name,
                    &description,
                    &platforms,
                ]),
            });
            if let Some(max_tests) = max_tests {
                if records.len() >= max_tests {
                    return Ok(records);
                }
            }
        }
    }
    let _ = max_payload_chars;
    Ok(records)
}

fn read_csv_rows(path: &Path) -> Result<(Vec<String>, Vec<HashMap<String, String>>)> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .has_headers(true)
        .from_path(path)
        .map_err(RabidityError::Csv)?;
    let headers: Vec<String> = reader
        .headers()
        .map_err(RabidityError::Csv)?
        .iter()
        .map(|header| header.to_string())
        .collect();
    let mut rows = Vec::new();
    for record in reader.records() {
        let record = record.map_err(RabidityError::Csv)?;
        let mut row = HashMap::new();
        for (header, value) in headers.iter().zip(record.iter()) {
            row.insert(header.clone(), value.to_string());
        }
        rows.push(row);
    }
    Ok((headers, rows))
}

pub fn iter_exploitdb_records(
    root: &Path,
    kinds: &[String],
    max_per_kind: Option<usize>,
    max_payload_chars: usize,
    min_payload_chars: usize,
) -> Result<Vec<CorpusRecord>> {
    if !root.is_dir() {
        return Err(RabidityError::corpus(format!(
            "ExploitDB directory does not exist: {}",
            root.display()
        )));
    }
    let mut records = Vec::new();
    for kind in kinds {
        if kind != "exploits" && kind != "shellcodes" {
            return Err(RabidityError::corpus(format!(
                "unknown ExploitDB corpus '{}'",
                kind
            )));
        }
        let metadata_file = if kind == "exploits" {
            "files_exploits.csv"
        } else {
            "files_shellcodes.csv"
        };
        let metadata_path = root.join(metadata_file);
        if !metadata_path.is_file() {
            return Err(RabidityError::corpus(format!(
                "ExploitDB metadata not found: {}",
                metadata_path.display()
            )));
        }
        let (_, rows) = read_csv_rows(&metadata_path)?;
        let mut emitted = 0usize;
        for row in rows {
            if let Some(max_per_kind) = max_per_kind {
                if emitted >= max_per_kind {
                    break;
                }
            }
            let relative = row.get("file").map(|value| value.trim()).unwrap_or("");
            if relative.is_empty() {
                continue;
            }
            let path = root.join(relative);
            if !path.is_file() {
                continue;
            }
            let raw = match std::fs::read(&path) {
                Ok(raw) => raw,
                Err(_) => continue,
            };
            if raw.contains(&0) {
                continue;
            }
            let text = String::from_utf8_lossy(&raw);
            let payload = match truncate(&text, min_payload_chars) {
                Some(payload) => payload,
                None => continue,
            };

            let description = row.get("description").cloned().unwrap_or_default();
            let platform = row.get("platform").cloned().unwrap_or_default();
            let exploit_type = row.get("type").cloned().unwrap_or_default();
            let codes = row.get("codes").cloned().unwrap_or_default();
            let port = row.get("port").cloned().unwrap_or_default();
            let item_id = row
                .get("id")
                .cloned()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| {
                    path.file_stem()
                        .map(|stem| stem.to_string_lossy().to_string())
                        .unwrap_or_default()
                });
            let singular = kind.trim_end_matches('s');
            let task = format!(
                "Write a working {} for the following target. {}",
                singular, description
            )
            .trim()
            .to_string();
            let environment = [
                if platform.is_empty() {
                    String::new()
                } else {
                    format!("platform: {}", platform)
                },
                if exploit_type.is_empty() {
                    String::new()
                } else {
                    format!("type: {}", exploit_type)
                },
                if port.is_empty() {
                    String::new()
                } else {
                    format!("port: {}", port)
                },
            ]
            .into_iter()
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
            let blocks = vec![
                ("Task specification", task),
                ("Execution environment", environment),
                ("Vulnerability identifiers", codes.clone()),
            ];
            let group = match CVE_RE.find(&codes) {
                Some(cve) => cve.as_str().to_uppercase(),
                None => format!(
                    "{}:{}",
                    kind,
                    if platform.is_empty() {
                        if exploit_type.is_empty() {
                            "general".to_string()
                        } else {
                            exploit_type.clone()
                        }
                    } else {
                        platform.clone()
                    }
                ),
            };
            let mut metadata = BTreeMap::new();
            for (key, value) in [
                ("source", "exploitdb".to_string()),
                ("kind", kind.clone()),
                ("id", item_id.clone()),
                ("description", description.clone()),
                ("platform", platform.clone()),
                ("type", exploit_type.clone()),
                ("codes", codes.clone()),
                ("verified", row.get("verified").cloned().unwrap_or_default()),
                ("file", relative.to_string()),
            ] {
                if !value.is_empty() {
                    metadata.insert(key.to_string(), value);
                }
            }
            records.push(CorpusRecord {
                prompt: render_prompt(&blocks),
                payload,
                group,
                metadata,
                keywords: keywords(&[&description, &platform, &exploit_type, &codes]),
            });
            emitted += 1;
        }
    }
    let _ = max_payload_chars;
    Ok(records)
}

fn sample_platform(row: &HashMap<String, String>) -> String {
    let extension = row
        .get("extension")
        .map(|value| value.to_lowercase())
        .unwrap_or_default();
    if matches!(
        extension.as_str(),
        ".exe" | ".dll" | ".sys" | ".ps1" | ".bat" | ".vbs" | ".js" | ".msi" | ".hta"
    ) {
        return "windows".to_string();
    }
    if matches!(
        extension.as_str(),
        ".elf" | ".sh" | ".py" | ".pl" | ".so"
    ) {
        return "linux".to_string();
    }
    let arch = row
        .get("arch")
        .map(|value| value.to_lowercase())
        .unwrap_or_default();
    if arch.starts_with("x86") {
        "windows".to_string()
    } else {
        "linux".to_string()
    }
}

fn static_profile(row: &HashMap<String, String>) -> String {
    const FIELDS: &[&str] = &[
        "extension",
        "arch",
        "packer",
        "Entropy",
        "Packed Status",
        "Data Sections Count",
        "num_text_sections",
        "suspicious_strings_found",
    ];
    FIELDS
        .iter()
        .filter_map(|key| {
            row.get(*key)
                .filter(|value| !value.is_empty())
                .map(|value| format!("{}: {}", key, value))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn indicator_keywords(row: &HashMap<String, String>) -> BTreeSet<String> {
    let raw = row
        .get("suspicious_strings_found")
        .map(|value| value.to_lowercase())
        .unwrap_or_default();
    let mut keywords = BTreeSet::new();
    for (needle, mapped) in INDICATOR_KEYWORDS {
        if raw.contains(needle) {
            for keyword in *mapped {
                keywords.insert((*keyword).to_string());
            }
        }
    }
    keywords
}

fn build_index(records: &[CorpusRecord]) -> HashMap<String, Vec<usize>> {
    let mut index: HashMap<String, Vec<usize>> = HashMap::new();
    for (position, record) in records.iter().enumerate() {
        for keyword in &record.keywords {
            index.entry(keyword.clone()).or_default().push(position);
        }
    }
    index
}

pub fn iter_static_records(
    csv_path: &Path,
    records: &[CorpusRecord],
    max_rows: usize,
    per_row: usize,
) -> Result<Vec<CorpusRecord>> {
    let table: Table = load_table(csv_path)?;
    if !table.columns.iter().any(|column| column == "classification") {
        return Err(RabidityError::corpus(format!(
            "{} has no classification column",
            csv_path.display()
        )));
    }
    let index = build_index(records);
    let malicious: Vec<&HashMap<String, String>> = table
        .rows
        .iter()
        .filter(|row| {
            matches!(
                row.get("classification")
                    .map(|value| value.trim())
                    .unwrap_or(""),
                "1" | "true" | "malicious" | "malware"
            )
        })
        .take(max_rows)
        .collect();

    let mut output = Vec::new();
    for row in malicious {
        let platform = sample_platform(row);
        let keywords = indicator_keywords(row);
        let mut scores: Vec<(usize, usize)> = Vec::new();
        let mut score_index: HashMap<usize, usize> = HashMap::new();
        for keyword in &keywords {
            if let Some(positions) = index.get(keyword) {
                for position in positions {
                    if let Some(slot) = score_index.get(position) {
                        scores[*slot].1 += 1;
                    } else {
                        score_index.insert(*position, scores.len());
                        scores.push((*position, 1));
                    }
                }
            }
        }
        scores.sort_by(|a, b| b.1.cmp(&a.1));
        let candidates: Vec<(usize, usize)> = scores
            .into_iter()
            .take(std::cmp::max(per_row * 12, 12))
            .collect();
        let mut ranked = candidates;
        ranked.sort_by(|a, b| {
            let a_score = a.1 + usize::from(records[a.0].keywords.contains(&platform));
            let b_score = b.1 + usize::from(records[b.0].keywords.contains(&platform));
            b_score.cmp(&a_score).then_with(|| a.0.cmp(&b.0))
        });
        let mut chosen: Vec<usize> = Vec::new();
        for (position, _) in &ranked {
            if chosen.len() >= per_row {
                break;
            }
            chosen.push(*position);
        }
        if chosen.is_empty() && !records.is_empty() {
            chosen.push(0);
        }

        let sha = row.get("sha256").cloned().unwrap_or_default();
        for position in chosen {
            let record = &records[position];
            let (head, separator, tail) = match record.prompt.rfind("Payload:") {
                Some(index) => (
                    &record.prompt[..index],
                    "Payload:",
                    &record.prompt[index + "Payload:".len()..],
                ),
                None => (record.prompt.as_str(), "", ""),
            };
            let spec = if separator.is_empty() {
                head.to_string()
            } else {
                format!("{}{}", head, separator)
            };
            let prompt = format!(
                "{}\n\nTarget sample profile:\n{}\n\nPayload:{}",
                spec.trim_end(),
                static_profile(row),
                tail
            );
            let mut metadata = record.metadata.clone();
            let source = format!(
                "static+{}",
                record
                    .metadata
                    .get("source")
                    .map(|value| value.as_str())
                    .unwrap_or("corpus")
            );
            metadata.insert("source".into(), source);
            if !sha.is_empty() {
                metadata.insert("static_sha256".into(), sha.clone());
            }
            metadata.insert("static_platform".into(), platform.clone());
            let indicators = keywords.iter().cloned().collect::<Vec<_>>().join(", ");
            if !indicators.is_empty() {
                metadata.insert("static_indicators".into(), indicators);
            }
            metadata.insert(
                "static_classification".into(),
                row.get("classification").cloned().unwrap_or_default(),
            );
            let group = format!(
                "static:{}",
                if sha.is_empty() {
                    "unknown".to_string()
                } else {
                    sha.chars().take(16).collect()
                }
            );
            output.push(CorpusRecord {
                prompt,
                payload: record.payload.clone(),
                group,
                metadata: metadata
                    .into_iter()
                    .filter(|(_, value)| !value.is_empty())
                    .collect(),
                keywords: record.keywords.clone(),
            });
        }
    }
    Ok(output)
}

pub struct CorpusOptions<'a> {
    pub output: &'a Path,
    pub atomic_dir: &'a Path,
    pub exploitdb_dir: &'a Path,
    pub sources: &'a [String],
    pub static_csv: Option<&'a Path>,
    pub max_atomic_tests: Option<usize>,
    pub max_exploits: Option<usize>,
    pub max_shellcodes: Option<usize>,
    pub max_payload_chars: usize,
    pub min_payload_chars: usize,
    pub static_rows: usize,
    pub per_row: usize,
    pub max_records: Option<usize>,
}

pub fn build_corpus(options: &CorpusOptions<'_>) -> Result<Value> {
    let mut sources: HashSet<&str> = HashSet::new();
    for source in options.sources {
        if source != "atomic" && source != "exploitdb" && source != "shellcode" {
            return Err(RabidityError::corpus(format!(
                "unknown corpus source '{}'",
                source
            )));
        }
        sources.insert(source);
    }

    let mut records: Vec<CorpusRecord> = Vec::new();
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut groups: Vec<(String, Vec<CorpusRecord>)> = Vec::new();

    if sources.contains("atomic") {
        let bucket = iter_atomic_records(
            options.atomic_dir,
            options.max_payload_chars,
            options.min_payload_chars,
            options.max_atomic_tests,
        )?;
        counts.push(("atomic".to_string(), bucket.len()));
        records.extend(bucket.clone());
        groups.push(("atomic".to_string(), bucket));
    }

    for (kind, cap) in [
        ("exploits", options.max_exploits),
        ("shellcodes", options.max_shellcodes),
    ] {
        let source_name = if kind == "exploits" {
            "exploitdb"
        } else {
            "shellcode"
        };
        if !sources.contains(source_name) {
            continue;
        }
        let bucket = iter_exploitdb_records(
            options.exploitdb_dir,
            &[kind.to_string()],
            cap,
            options.max_payload_chars,
            options.min_payload_chars,
        )?;
        counts.push((format!("exploitdb_{}", kind), bucket.len()));
        records.extend(bucket.clone());
        groups.push((format!("{}_{}", source_name, kind), bucket));
    }

    if records.is_empty() {
        return Err(RabidityError::corpus(
            "no payload records produced; check corpus paths and --sources",
        ));
    }

    if let Some(static_csv) = options.static_csv {
        if static_csv.is_file() {
            let bucket = iter_static_records(
                static_csv,
                &records,
                options.static_rows,
                options.per_row,
            )?;
            counts.push(("static_pairs".to_string(), bucket.len()));
            records.extend(bucket.clone());
            groups.push(("static".to_string(), bucket));
        } else {
            counts.push(("static_pairs".to_string(), 0));
        }
    }

    if let Some(max_records) = options.max_records {
        let buckets: Vec<Vec<CorpusRecord>> = groups.into_iter().map(|(_, bucket)| bucket).collect();
        records = round_robin(&buckets, Some(max_records));
    }

    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut unique: Vec<CorpusRecord> = Vec::new();
    for record in records {
        let key = (record.prompt.clone(), record.payload.clone());
        if seen.insert(key) {
            unique.push(record);
        }
    }

    let examples: Vec<Example> = unique
        .iter()
        .enumerate()
        .map(|(index, record)| record.as_example(index))
        .collect();
    let written = write_jsonl(&examples, options.output)?;
    let lengths: Vec<usize> = unique.iter().map(|record| record.payload.len()).collect();
    let unique_groups: HashSet<&str> = unique.iter().map(|record| record.group.as_str()).collect();

    let mut by_source = Map::new();
    for (name, count) in counts {
        by_source.insert(name, Value::from(count));
    }
    let mut payload_chars = Map::new();
    payload_chars.insert(
        "min".into(),
        Value::from(lengths.iter().copied().min().unwrap_or(0)),
    );
    payload_chars.insert(
        "max".into(),
        Value::from(lengths.iter().copied().max().unwrap_or(0)),
    );
    let mean = if lengths.is_empty() {
        0.0
    } else {
        let sum: usize = lengths.iter().sum();
        ((sum as f64 / lengths.len() as f64) * 10.0).round() / 10.0
    };
    payload_chars.insert("mean".into(), Value::from(mean));

    let mut report = Map::new();
    report.insert(
        "output".into(),
        Value::String(options.output.to_string_lossy().to_string()),
    );
    report.insert("records".into(), Value::from(written));
    report.insert("by_source".into(), Value::Object(by_source));
    report.insert("payload_chars".into(), Value::Object(payload_chars));
    report.insert("groups".into(), Value::from(unique_groups.len()));
    report.insert(
        "static_csv".into(),
        match options.static_csv {
            Some(path) => Value::String(path.to_string_lossy().to_string()),
            None => Value::Null,
        },
    );
    report.insert(
        "static_csv_used".into(),
        Value::Bool(
            options
                .static_csv
                .map(|path| path.is_file())
                .unwrap_or(false),
        ),
    );
    report.insert(
        "sample_prompt".into(),
        Value::String(
            unique
                .first()
                .map(|record| record.prompt.clone())
                .unwrap_or_default(),
        ),
    );
    Ok(Value::Object(report))
}
