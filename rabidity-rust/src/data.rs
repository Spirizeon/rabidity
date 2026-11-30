//! CSV / JSONL loading and conversion into prompt / payload SFT records.
//!
//! The training target is the payload text itself.  The prompt is either taken
//! from an explicit instruction column or synthesized from the remaining
//! columns of the row (which lets a flat feature table be used directly).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde_json::{Map, Value};

use crate::error::{IoContext, RabidityError, Result};

pub const DEFAULT_SYSTEM_PROMPT: &str = "You are an offensive-security tooling assistant. Produce a working payload that satisfies the given specification. Output only the payload.";

pub const PROMPT_HINTS: &[&str] = &[
    "prompt",
    "instruction",
    "request",
    "question",
    "task",
    "scenario",
    "description",
    "objective",
    "goal",
    "cve",
    "vulnerability",
    "query",
];

pub const PAYLOAD_HINTS: &[&str] = &[
    "payload",
    "payload_code",
    "code",
    "script",
    "shellcode",
    "exploit",
    "source",
    "content",
    "answer",
    "response",
    "output",
    "completion",
    "generation",
    "text",
];

pub const ID_COLUMNS: &[&str] = &[
    "sha256",
    "sha1",
    "md5",
    "hash",
    "id",
    "uuid",
    "filename",
    "file_name",
    "filepath",
    "path",
    "timestamp",
    "date",
];

pub const PROMPT_STYLES: &[&str] = &["standard", "brief", "operational"];

pub fn style_system_prompt(style: &str) -> Option<&'static str> {
    match style {
        "standard" => Some(DEFAULT_SYSTEM_PROMPT),
        "brief" => Some("Generate the payload. Output code only, no explanation."),
        "operational" => Some(
            "You are building an operational payload for an authorized red-team \
             engagement. Satisfy every constraint in the specification: delivery, \
             execution, evasion, persistence, and command and control. Output only \
             the payload artifact.",
        ),
        _ => None,
    }
}

/// Columns grouped by the part of the kill chain they describe.  Recognized
/// fields are rendered under these headings so the model learns to associate
/// operational constraints with the corresponding part of the payload.
pub const FIELD_GROUPS: &[(&str, &[&str])] = &[
    (
        "Delivery",
        &[
            "delivery",
            "vector",
            "lure",
            "dropper",
            "loader",
            "macro",
            "phishing",
            "attachment",
        ],
    ),
    (
        "Execution environment",
        &[
            "os",
            "platform",
            "target_os",
            "arch",
            "architecture",
            "language",
            "runtime",
            "format",
            "size_limit",
            "dependencies",
        ],
    ),
    (
        "Evasion",
        &[
            "evasion",
            "bypass",
            "amsi",
            "etw",
            "edr",
            "av",
            "obfuscation",
            "packing",
            "sandbox",
            "detection",
        ],
    ),
    (
        "Persistence",
        &[
            "persistence",
            "startup",
            "registry",
            "cron",
            "scheduled_task",
            "service",
            "survival",
        ],
    ),
    (
        "Command and control",
        &[
            "c2",
            "c2_transport",
            "transport",
            "protocol",
            "callback",
            "beacon",
            "domain",
            "port",
            "encryption",
        ],
    ),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    pub columns: Vec<String>,
    pub rows: Vec<HashMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schema {
    pub prompt_column: Option<String>,
    pub payload_column: String,
    pub spec_columns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Example {
    pub prompt: String,
    pub completion: String,
    pub source_index: usize,
    pub group: Option<String>,
    pub metadata: BTreeMap<String, String>,
    pub messages: Option<Vec<Value>>,
    pub tools: Option<Vec<Value>>,
}

impl Example {
    pub fn new(prompt: impl Into<String>, completion: impl Into<String>, source_index: usize) -> Self {
        Self {
            prompt: prompt.into(),
            completion: completion.into(),
            source_index,
            group: None,
            metadata: BTreeMap::new(),
            messages: None,
            tools: None,
        }
    }

    pub fn as_dict(&self) -> Value {
        if let Some(messages) = &self.messages {
            let mut record = Map::new();
            record.insert("messages".to_string(), Value::Array(messages.clone()));
            if let Some(tools) = &self.tools {
                record.insert("tools".to_string(), Value::Array(tools.clone()));
            }
            return Value::Object(record);
        }

        let mut record = Map::new();
        record.insert("prompt".to_string(), Value::String(self.prompt.clone()));
        record.insert(
            "completion".to_string(),
            Value::String(self.completion.clone()),
        );
        if let Some(group) = &self.group {
            record.insert("group".to_string(), Value::String(group.clone()));
        }
        if !self.metadata.is_empty() {
            record.insert(
                "metadata".to_string(),
                Value::String(sorted_json_string(&Value::Object(
                    self.metadata
                        .iter()
                        .map(|(k, v)| (k.clone(), Value::String(v.clone())))
                        .collect(),
                ))),
            );
        }
        Value::Object(record)
    }
}

pub fn normalize(name: &str) -> String {
    name.trim()
        .to_lowercase()
        .replace(' ', "_")
        .replace('-', "_")
}

fn detect_column(columns: &[String], hints: &[&str]) -> Option<String> {
    let normalized: HashMap<&str, String> =
        columns.iter().map(|c| (c.as_str(), normalize(c))).collect();
    for hint in hints {
        for column in columns {
            if normalized[column.as_str()] == *hint {
                return Some(column.clone());
            }
        }
    }
    for hint in hints {
        for column in columns {
            let value = &normalized[column.as_str()];
            let parts: Vec<&str> = value.split('_').collect();
            if parts.len() == 2 && parts.contains(hint) {
                return Some(column.clone());
            }
        }
    }
    None
}

fn sniff_delimiter(sample: &str) -> u8 {
    let delimiters = [b',', b';', b'\t', b'|'];
    let bytes = sample.as_bytes();
    let mut counts = [0usize; 4];
    let mut in_quotes = false;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'"' {
            if in_quotes && index + 1 < bytes.len() && bytes[index + 1] == b'"' {
                index += 1;
            } else {
                in_quotes = !in_quotes;
            }
        } else if !in_quotes {
            if let Some(position) = delimiters.iter().position(|d| *d == byte) {
                counts[position] += 1;
            }
        }
        index += 1;
    }
    let (best, count) = delimiters
        .iter()
        .zip(counts.iter())
        .max_by_key(|(_, count)| **count)
        .map(|(d, c)| (*d, *c))
        .unwrap_or((b',', 0));
    if count == 0 {
        b','
    } else {
        best
    }
}

fn sorted_json_string(value: &Value) -> String {
    let sorted = sort_json(value);
    serde_json::to_string(&sorted).unwrap_or_default()
}

fn sort_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for key in keys {
                out.insert(key.clone(), sort_json(&map[key]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_json).collect()),
        other => other.clone(),
    }
}

fn stringify(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.trim().to_string(),
        Value::Array(_) | Value::Object(_) => sorted_json_string(value),
        other => other.to_string().trim().to_string(),
    }
}

pub fn load_table(path: &Path) -> Result<Table> {
    if !path.is_file() {
        return Err(RabidityError::data(format!(
            "input file does not exist: {}",
            path.display()
        )));
    }
    let suffix = path
        .extension()
        .map(|ext| ext.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if suffix == "jsonl" || suffix == "ndjson" {
        load_jsonl_table(path)
    } else {
        load_csv_table(path)
    }
}

fn load_csv_table(path: &Path) -> Result<Table> {
    let mut raw = Vec::new();
    File::open(path)
        .with_path(path)?
        .read_to_end(&mut raw)
        .with_path(path)?;
    if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        raw.drain(0..3);
    }
    let text = String::from_utf8_lossy(&raw);
    let sample: String = text.chars().take(8192).collect();
    let delimiter = sniff_delimiter(&sample);

    let mut reader = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .has_headers(true)
        .from_reader(text.as_bytes());

    let raw_columns: Vec<String> = reader
        .headers()
        .map_err(RabidityError::Csv)?
        .iter()
        .map(|column| column.to_string())
        .filter(|column| !column.is_empty())
        .collect();
    if raw_columns.is_empty() {
        return Err(RabidityError::data(format!(
            "{} has no header row",
            path.display()
        )));
    }
    let columns: Vec<String> = raw_columns.iter().map(|c| c.trim().to_string()).collect();
    let lookup: HashMap<&str, &str> = raw_columns
        .iter()
        .zip(columns.iter())
        .map(|(original, stripped)| (original.as_str(), stripped.as_str()))
        .collect();

    let mut rows = Vec::new();
    for record in reader.records() {
        let record = record.map_err(RabidityError::Csv)?;
        let mut row = HashMap::new();
        for (header, value) in raw_columns.iter().zip(record.iter()) {
            if let Some(stripped) = lookup.get(header.as_str()) {
                row.insert((*stripped).to_string(), stringify(&Value::String(value.to_string())));
            }
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(RabidityError::data(format!(
            "{} contains no data rows",
            path.display()
        )));
    }
    Ok(Table { columns, rows })
}

fn load_jsonl_table(path: &Path) -> Result<Table> {
    let file = File::open(path).with_path(path)?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for (line_number, line) in reader.lines().enumerate() {
        let line = line.with_path(path)?;
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(&line).map_err(|error| {
            RabidityError::data(format!(
                "{}:{}: invalid JSON: {}",
                path.display(),
                line_number + 1,
                error
            ))
        })?;
        let object = value.as_object().ok_or_else(|| {
            RabidityError::data(format!(
                "{}:{}: expected a JSON object",
                path.display(),
                line_number + 1
            ))
        })?;
        let mut row = HashMap::new();
        for (key, value) in object {
            let key = key.trim().to_string();
            if !seen.contains(&key) {
                seen.push(key.clone());
            }
            row.insert(key, stringify(value));
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(RabidityError::data(format!(
            "{} contains no records",
            path.display()
        )));
    }
    Ok(Table {
        columns: seen,
        rows,
    })
}

pub fn resolve_schema(
    table: &Table,
    prompt_column: Option<&str>,
    payload_column: Option<&str>,
) -> Result<Schema> {
    let columns = &table.columns;
    let target = if let Some(payload_column) = payload_column {
        if !columns.iter().any(|c| c == payload_column) {
            return Err(RabidityError::data(format!(
                "payload column '{}' not found; available columns: {}",
                payload_column,
                columns.join(", ")
            )));
        }
        payload_column.to_string()
    } else {
        match detect_column(columns, PAYLOAD_HINTS) {
            Some(column) => column,
            None => {
                return Err(RabidityError::data(format!(
                    "could not auto-detect a payload column. Pass --payload-column. Available columns: {}",
                    columns.join(", ")
                )))
            }
        }
    };

    let source = if let Some(prompt_column) = prompt_column {
        if !columns.iter().any(|c| c == prompt_column) {
            return Err(RabidityError::data(format!(
                "prompt column '{}' not found; available columns: {}",
                prompt_column,
                columns.join(", ")
            )));
        }
        Some(prompt_column.to_string())
    } else {
        let detected = detect_column(columns, PROMPT_HINTS);
        if detected.as_deref() == Some(target.as_str()) {
            None
        } else {
            detected
        }
    };

    let spec_columns: Vec<String> = columns
        .iter()
        .filter(|column| {
            column.as_str() != target
                && source.as_deref() != Some(column.as_str())
                && column.as_str() != "group"
                && column.as_str() != "metadata"
                && !ID_COLUMNS.contains(&column.as_str())
        })
        .cloned()
        .collect();

    Ok(Schema {
        prompt_column: source,
        payload_column: target,
        spec_columns,
    })
}

fn looks_preformatted(text: &str) -> bool {
    let stripped = text.trim_start();
    stripped.starts_with(DEFAULT_SYSTEM_PROMPT)
        || stripped.starts_with("You are an offensive-security tooling assistant.")
        || text.contains("\n\nPayload:")
        || text.trim_end().ends_with("Payload:")
}

const CVE_DETAIL_FIELDS: &[(&str, &str)] = &[
    ("vulnerable_source", "Vulnerable source"),
    ("vulnerable_code", "Vulnerable source"),
    ("version", "Version"),
    ("target_version", "Version"),
    ("environment", "Execution environment"),
    ("patch_diff", "Patch diff"),
    ("patch", "Patch"),
];

pub struct PromptOptions<'a> {
    pub system_prompt: Option<&'a str>,
    pub include_extra: bool,
    pub style: &'a str,
    pub prompt_fields: &'a [String],
    pub shuffle_fields: bool,
    pub seed: i64,
}

impl<'a> Default for PromptOptions<'a> {
    fn default() -> Self {
        Self {
            system_prompt: None,
            include_extra: false,
            style: "standard",
            prompt_fields: &[],
            shuffle_fields: false,
            seed: 0,
        }
    }
}

pub fn render_prompt(
    schema: &Schema,
    row: &HashMap<String, String>,
    options: &PromptOptions<'_>,
) -> Result<String> {
    let system_prompt = match options.system_prompt {
        Some(prompt) => prompt.to_string(),
        None => style_system_prompt(options.style)
            .ok_or_else(|| {
                RabidityError::data(format!(
                    "unknown prompt style '{}'; expected {}",
                    options.style,
                    PROMPT_STYLES.join(", ")
                ))
            })?
            .to_string(),
    };
    let mut blocks: Vec<String> = vec![system_prompt.trim().to_string()];

    if let Some(prompt_column) = &schema.prompt_column {
        let body = row.get(prompt_column).map(|s| s.trim()).unwrap_or("");
        if !body.is_empty() && looks_preformatted(body) {
            return Ok(if body.trim_end().ends_with("Payload:") {
                body.to_string()
            } else {
                format!("{}\n\nPayload:", body)
            });
        }
        if body.is_empty() {
            blocks.push("Task specification:".to_string());
        } else {
            blocks.push(format!("Task specification:\n{}", body));
        }
    }

    let mut fields: Vec<String> = if options.prompt_fields.is_empty() {
        schema.spec_columns.clone()
    } else {
        options.prompt_fields.to_vec()
    };
    if options.include_extra && schema.prompt_column.is_some() {
        for column in &schema.spec_columns {
            if !fields.contains(column) {
                fields.push(column.clone());
            }
        }
    }

    let cve_keys: HashSet<&str> = CVE_DETAIL_FIELDS.iter().map(|(key, _)| *key).collect();
    for (key, heading) in CVE_DETAIL_FIELDS {
        let value = row.get(*key).map(|s| s.trim()).unwrap_or("");
        if !value.is_empty() {
            blocks.push(format!("{}:\n{}", heading, value));
        }
    }
    fields.retain(|column| !cve_keys.contains(column.as_str()));

    if options.shuffle_fields {
        let before = fields.clone();
        let mut rng = StdRng::seed_from_u64(options.seed as u64);
        fields.shuffle(&mut rng);
        if fields == before && fields.len() > 1 {
            fields.rotate_left(1);
        }
    }

    let mut grouped: Vec<(String, Vec<String>)> = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    if options.style == "operational" {
        for (heading, hints) in FIELD_GROUPS {
            let mut members: Vec<String> = Vec::new();
            for hint in *hints {
                for column in &fields {
                    if !used.contains(column) && normalize(column) == *hint {
                        members.push(column.clone());
                        used.insert(column.clone());
                    }
                }
            }
            if !members.is_empty() {
                grouped.push(((*heading).to_string(), members));
            }
        }
    }
    let remainder: Vec<String> = fields
        .iter()
        .filter(|column| !used.contains(*column))
        .cloned()
        .collect();
    if !remainder.is_empty() {
        grouped.push(("Additional details".to_string(), remainder));
    }

    for (group_index, (heading, members)) in grouped.iter().enumerate() {
        let mut ordered = members.clone();
        if options.shuffle_fields {
            let mut rng = StdRng::seed_from_u64(
                (options.seed as u64).wrapping_add((group_index as u64) * 101),
            );
            ordered.shuffle(&mut rng);
        }
        let detail: Vec<String> = ordered
            .iter()
            .filter_map(|column| {
                row.get(column)
                    .filter(|value| !value.is_empty())
                    .map(|value| format!("{}: {}", column, value))
            })
            .collect();
        if !detail.is_empty() {
            blocks.push(format!("{}:\n{}", heading, detail.join("\n")));
        }
    }

    blocks.push("Payload:".to_string());
    Ok(blocks.join("\n\n"))
}

fn parse_where(expressions: &[String]) -> Result<Vec<(String, String)>> {
    let mut parsed = Vec::new();
    for expression in expressions {
        let (column, value) = expression.split_once('=').ok_or_else(|| {
            RabidityError::data(format!(
                "invalid --where expression '{}'; expected COLUMN=VALUE",
                expression
            ))
        })?;
        parsed.push((column.trim().to_string(), value.trim().to_string()));
    }
    Ok(parsed)
}

pub struct BuildOptions<'a> {
    pub system_prompt: Option<&'a str>,
    pub include_extra: bool,
    pub where_filters: &'a [String],
    pub max_rows: Option<usize>,
    pub dedupe: bool,
    pub styles: &'a [String],
    pub variants: usize,
    pub prompt_fields: &'a [String],
    pub group_column: Option<&'a str>,
    pub seed: i64,
}

impl<'a> Default for BuildOptions<'a> {
    fn default() -> Self {
        Self {
            system_prompt: None,
            include_extra: false,
            where_filters: &[],
            max_rows: None,
            dedupe: true,
            styles: &[],
            variants: 1,
            prompt_fields: &[],
            group_column: None,
            seed: 0,
        }
    }
}

pub fn build_examples(table: &Table, schema: &Schema, options: &BuildOptions<'_>) -> Result<(Vec<Example>, usize)> {
    let filters = parse_where(options.where_filters)?;
    for (column, _) in &filters {
        if !table.columns.iter().any(|c| c == column) {
            return Err(RabidityError::data(format!(
                "--where column '{}' not found; available: {}",
                column,
                table.columns.join(", ")
            )));
        }
    }
    if let Some(group_column) = options.group_column {
        if !table.columns.iter().any(|c| c == group_column) {
            return Err(RabidityError::data(format!(
                "--group-column '{}' not found; available: {}",
                group_column,
                table.columns.join(", ")
            )));
        }
    }
    for column in options.prompt_fields {
        if !table.columns.iter().any(|c| c == column) {
            return Err(RabidityError::data(format!(
                "--prompt-fields column '{}' not found; available: {}",
                column,
                table.columns.join(", ")
            )));
        }
    }
    if options.variants < 1 {
        return Err(RabidityError::data("variants must be >= 1"));
    }
    let styles: Vec<String> = if options.styles.is_empty() {
        vec!["standard".to_string()]
    } else {
        options.styles.to_vec()
    };
    for style in &styles {
        if style_system_prompt(style).is_none() {
            return Err(RabidityError::data(format!(
                "unknown prompt style '{}'; expected {}",
                style,
                PROMPT_STYLES.join(", ")
            )));
        }
    }

    let condition_hints: HashSet<String> = FIELD_GROUPS
        .iter()
        .flat_map(|(_, hints)| hints.iter().map(|hint| (*hint).to_string()))
        .collect();
    let mut examples: Vec<Example> = Vec::new();
    let mut skipped = 0usize;
    let mut seen: HashSet<(String, String)> = HashSet::new();

    'outer: for (index, row) in table.rows.iter().enumerate() {
        if filters
            .iter()
            .any(|(column, value)| row.get(column).map(|s| s.as_str()).unwrap_or("") != value)
        {
            skipped += 1;
            continue;
        }
        let payload = row
            .get(&schema.payload_column)
            .map(|s| s.trim())
            .unwrap_or("");
        if payload.is_empty() {
            skipped += 1;
            continue;
        }

        let metadata: BTreeMap<String, String> = table
            .columns
            .iter()
            .filter(|column| condition_hints.contains(&normalize(column)))
            .filter_map(|column| {
                row.get(column)
                    .filter(|value| !value.is_empty())
                    .map(|value| (column.clone(), value.clone()))
            })
            .collect();
        let group = options
            .group_column
            .and_then(|column| row.get(column))
            .filter(|value| !value.is_empty())
            .cloned();

        for variant in 0..options.variants {
            let style = &styles[variant % styles.len()];
            let prompt = render_prompt(
                schema,
                row,
                &PromptOptions {
                    system_prompt: options.system_prompt,
                    include_extra: options.include_extra,
                    style,
                    prompt_fields: options.prompt_fields,
                    shuffle_fields: options.variants > 1 && variant > 0,
                    seed: options.seed + (index as i64) * (options.variants as i64) + variant as i64,
                },
            )?;
            let completion = format!("\n{}\n", payload);
            let key = (prompt.clone(), completion.clone());
            if options.dedupe && seen.contains(&key) {
                skipped += 1;
                continue;
            }
            seen.insert(key);
            examples.push(Example {
                prompt,
                completion,
                source_index: index,
                group: group.clone(),
                metadata: metadata.clone(),
                messages: None,
                tools: None,
            });
            if let Some(max_rows) = options.max_rows {
                if examples.len() >= max_rows {
                    break 'outer;
                }
            }
        }
    }

    if examples.is_empty() {
        return Err(RabidityError::data(
            "no training examples produced; check --payload-column and --where filters",
        ));
    }
    Ok((examples, skipped))
}

pub fn summarize(examples: &[Example], schema: &Schema, table: &Table) -> Value {
    let prompt_lengths: Vec<usize> = examples.iter().map(|e| e.prompt.chars().count()).collect();
    let completion_lengths: Vec<usize> = examples.iter().map(|e| e.completion.chars().count()).collect();
    let mut report = Map::new();
    report.insert("source_rows".into(), Value::from(table.rows.len()));
    report.insert("examples".into(), Value::from(examples.len()));
    report.insert(
        "prompt_column".into(),
        Value::String(
            schema
                .prompt_column
                .clone()
                .unwrap_or_else(|| "<synthesized>".to_string()),
        ),
    );
    report.insert(
        "payload_column".into(),
        Value::String(schema.payload_column.clone()),
    );
    report.insert("spec_columns".into(), Value::from(schema.spec_columns.len()));
    report.insert(
        "prompt_chars".into(),
        length_stats(&prompt_lengths),
    );
    report.insert(
        "payload_chars".into(),
        length_stats(&completion_lengths),
    );
    if table.columns.iter().any(|column| column == "classification") {
        let mut order: Vec<String> = Vec::new();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for row in &table.rows {
            let key = row.get("classification").cloned().unwrap_or_default();
            if !counts.contains_key(&key) {
                order.push(key.clone());
            }
            *counts.entry(key).or_default() += 1;
        }
        let mut pairs: Vec<(String, usize)> = order
            .into_iter()
            .map(|key| {
                let count = counts[&key];
                (key, count)
            })
            .collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1));
        let distribution: Map<String, Value> = pairs
            .into_iter()
            .take(8)
            .map(|(key, count)| (key, Value::from(count)))
            .collect();
        report.insert("label_distribution".into(), Value::Object(distribution));
    }
    Value::Object(report)
}

fn length_stats(lengths: &[usize]) -> Value {
    let min = lengths.iter().copied().min().unwrap_or(0);
    let max = lengths.iter().copied().max().unwrap_or(0);
    let mean = if lengths.is_empty() {
        0.0
    } else {
        let sum: usize = lengths.iter().sum();
        ((sum as f64 / lengths.len() as f64) * 10.0).round() / 10.0
    };
    let mut map = Map::new();
    map.insert("min".into(), Value::from(min));
    map.insert("max".into(), Value::from(max));
    map.insert("mean".into(), Value::from(mean));
    Value::Object(map)
}

fn py_round_ties_even(value: f64) -> f64 {
    value.round_ties_even()
}

pub fn split_examples(
    examples: &[Example],
    holdout: f64,
    seed: i64,
    group_aware: bool,
) -> Result<(Vec<Example>, Vec<Example>)> {
    if !(0.0..1.0).contains(&holdout) {
        return Err(RabidityError::data("holdout must be in [0.0, 1.0)"));
    }
    if holdout == 0.0 {
        return Ok((examples.to_vec(), Vec::new()));
    }

    let mut rng = StdRng::seed_from_u64(seed as u64);
    if group_aware {
        let mut order: Vec<String> = Vec::new();
        let mut groups: HashMap<String, Vec<Example>> = HashMap::new();
        for example in examples {
            let key = example
                .group
                .clone()
                .unwrap_or_else(|| format!("row-{}", example.source_index));
            if !groups.contains_key(&key) {
                order.push(key.clone());
            }
            groups.entry(key).or_default().push(example.clone());
        }
        let mut keys = order;
        keys.shuffle(&mut rng);
        let target = std::cmp::max(1, py_round_ties_even(keys.len() as f64 * holdout) as usize);
        let held_out: HashSet<String> = keys
            .iter()
            .take(std::cmp::min(target, keys.len().saturating_sub(1)))
            .cloned()
            .collect();
        let mut train = Vec::new();
        let mut evaluation = Vec::new();
        for key in &keys {
            let bucket = &groups[key];
            if held_out.contains(key) {
                evaluation.extend(bucket.iter().cloned());
            } else {
                train.extend(bucket.iter().cloned());
            }
        }
        return Ok((train, evaluation));
    }

    let mut shuffled = examples.to_vec();
    shuffled.shuffle(&mut rng);
    let cut = (shuffled.len() as f64 * (1.0 - holdout)) as usize;
    let evaluation = shuffled.split_off(cut);
    Ok((shuffled, evaluation))
}

pub fn write_jsonl(examples: &[Example], path: &Path) -> Result<usize> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_path(parent)?;
        }
    }
    let mut handle = File::create(path).with_path(path)?;
    for example in examples {
        let line = serde_json::to_string(&example.as_dict())?;
        writeln!(handle, "{}", line).with_path(path)?;
    }
    Ok(examples.len())
}

pub fn read_jsonl(path: &Path) -> Result<Vec<Example>> {
    if !path.is_file() {
        return Err(RabidityError::data(format!(
            "training file does not exist: {}",
            path.display()
        )));
    }
    let file = File::open(path).with_path(path)?;
    let reader = BufReader::new(file);
    let mut examples = Vec::new();
    for (line_number, line) in reader.lines().enumerate() {
        let line = line.with_path(path)?;
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(&line).map_err(|error| {
            RabidityError::data(format!(
                "{}:{}: invalid JSON: {}",
                path.display(),
                line_number + 1,
                error
            ))
        })?;
        let object = value.as_object().ok_or_else(|| {
            RabidityError::data(format!(
                "{}:{}: expected a JSON object",
                path.display(),
                line_number + 1
            ))
        })?;

        if let Some(raw_messages) = object.get("messages") {
            let messages = raw_messages.as_array().ok_or_else(|| {
                RabidityError::data(format!(
                    "{}:{}: messages must be a non-empty list",
                    path.display(),
                    line_number + 1
                ))
            })?;
            if messages.is_empty() {
                return Err(RabidityError::data(format!(
                    "{}:{}: messages must be a non-empty list",
                    path.display(),
                    line_number + 1
                )));
            }
            for message in messages {
                let valid = message
                    .as_object()
                    .map(|m| m.contains_key("role"))
                    .unwrap_or(false);
                if !valid {
                    return Err(RabidityError::data(format!(
                        "{}:{}: each message needs a role",
                        path.display(),
                        line_number + 1
                    )));
                }
            }
            let raw_tools = object.get("tools");
            if let Some(tools) = raw_tools {
                if !tools.is_array() {
                    return Err(RabidityError::data(format!(
                        "{}:{}: tools must be a list",
                        path.display(),
                        line_number + 1
                    )));
                }
            }
            examples.push(Example {
                prompt: String::new(),
                completion: String::new(),
                source_index: line_number + 1,
                group: None,
                metadata: BTreeMap::new(),
                messages: Some(messages.clone()),
                tools: raw_tools
                    .and_then(|value| value.as_array())
                    .filter(|tools| !tools.is_empty())
                    .cloned(),
            });
            continue;
        }

        let prompt = object.get("prompt").ok_or_else(|| {
            RabidityError::data(format!(
                "{}:{}: missing prompt or completion",
                path.display(),
                line_number + 1
            ))
        })?;
        let completion = object.get("completion").ok_or_else(|| {
            RabidityError::data(format!(
                "{}:{}: missing prompt or completion",
                path.display(),
                line_number + 1
            ))
        })?;
        let mut metadata = BTreeMap::new();
        if let Some(raw) = object.get("metadata") {
            let decoded = match raw {
                Value::String(text) => serde_json::from_str::<Value>(text).ok(),
                other => Some(other.clone()),
            };
            if let Some(Value::Object(map)) = decoded {
                for (key, value) in map {
                    metadata.insert(key, value_to_string(&value));
                }
            }
        }
        examples.push(Example {
            prompt: value_to_string(prompt),
            completion: value_to_string(completion),
            source_index: line_number + 1,
            group: object.get("group").map(value_to_string),
            metadata,
            messages: None,
            tools: None,
        });
    }
    if examples.is_empty() {
        return Err(RabidityError::data(format!(
            "{} contains no examples",
            path.display()
        )));
    }
    Ok(examples)
}

fn value_to_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}
