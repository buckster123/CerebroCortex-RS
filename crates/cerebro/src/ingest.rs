//! File ingestion for the `ingest_file` Tier-7 tool.
//!
//! Port of the Python `cerebro.ingestion` package (adapters + pipeline),
//! folded into one module: the file is routed by extension to a format
//! handler, split into memory-sized chunks, and every chunk stored through
//! the normal `remember()` pipeline (thalamus gate → amygdala → …), so
//! ingested content behaves like any other memory.
//!
//! Format parity with the Python adapters, with two deliberate divergences:
//! - **Images** route through the tiered `cerebro::vision` backend
//!   (`describe` caption + CLIP `index_image`) instead of Python's
//!   Ollama-or-filename fallback — better captions, and the image lands in
//!   `search_vision`'s recall space. No OCR pass (the VLM caption covers
//!   visible text; tesseract would be a system dependency).
//! - **PDF** uses pure-Rust `lopdf` text extraction (Python needed the
//!   optional PyMuPDF). Embedded-image extraction is not ported.
//!
//! `session_id`/episode tracking is not advertised or accepted: the Rust
//! `remember()` has no session plumbing, and accepting-then-ignoring a
//! documented arg is exactly the C1 bug class the backport waves fixed.

use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Result};
use serde::Serialize;

use crate::{
    cortex::CerebroCortex,
    types::{MemoryType, VisibilityScope},
};

/// Python TextAdapter.MAX_CHUNK_WORDS — a paragraph larger than this is split
/// at sentence boundaries into ≤500-word pieces.
const MAX_CHUNK_WORDS: usize = 500;
/// Python TextAdapter.MIN_CHUNK_LENGTH — shorter chunks are skipped (also the
/// thalamus MIN_CONTENT_LENGTH, so pre-skipping avoids per-chunk gate errors).
const MIN_CHUNK_LENGTH: usize = 10;
/// Python CSVAdapter.ROW_THRESHOLD — above this, store a schema summary
/// instead of one memory per row.
const CSV_ROW_THRESHOLD: usize = 200;
/// Maximum size for text/code/markdown/json/csv/html ingestion (16 MiB, `H-10`).
const MAX_TEXT_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum size for PDF ingestion (32 MiB, `H-10`).
const MAX_PDF_FILE_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum size for `.wav` acoustic ingestion (32 MiB, `Slice P3`, `H-10`).
const MAX_AUDIO_FILE_BYTES: u64 = 32 * 1024 * 1024;

/// What the router decided a file is — reported back so the caller can see
/// which handler ran (and tests can assert routing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    Text,
    Markdown,
    Json,
    Csv,
    Html,
    Pdf,
    Image,
    Audio,
    Telemetry,
}

/// Mirrors the Python `IngestionResult.to_dict()` shape (minus attachments,
/// which the Rust schema does not have).
#[derive(Debug, Default, Serialize)]
pub struct IngestReport {
    pub file: String,
    pub kind: Option<FileKind>,
    pub memories_imported: usize,
    pub memories_skipped: usize,
    pub memory_ids: Vec<String>,
    pub errors: Vec<String>,
    pub duration_secs: f64,
}

/// Extensions the plain-text handler accepts (Python TextAdapter.SUPPORTED,
/// minus the ones owned by a more specific handler: .md/.json route there).
const TEXT_EXTENSIONS: &[&str] = &[
    "txt",
    "py",
    "js",
    "ts",
    "rs",
    "go",
    "java",
    "rb",
    "sh",
    "c",
    "cpp",
    "h",
    "hpp",
    "cs",
    "swift",
    "kt",
    "scala",
    "r",
    "m",
    "mm",
    "sql",
    "yaml",
    "yml",
    "xml",
    "toml",
    "ini",
    "cfg",
    "conf",
    "properties",
    "rst",
    "log",
];

const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "gif", "webp"];
const AUDIO_EXTENSIONS: &[&str] = &["wav"];

/// Route a file by extension (`D3` zero-schema-drift extension routing).
/// Note: `*.mts.json` and `*.vitals.json` route to `FileKind::Telemetry` while generic
/// `*.json` continues routing to `FileKind::Json`.
pub fn classify(path: &Path) -> Option<FileKind> {
    let fname_lower = path.file_name()?.to_str()?.to_ascii_lowercase();
    if fname_lower.ends_with(".mts.json") || fname_lower.ends_with(".vitals.json") {
        return Some(FileKind::Telemetry);
    }
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "md" | "markdown" | "mdown" | "mkd" => Some(FileKind::Markdown),
        "mts" => Some(FileKind::Telemetry),
        "json" => Some(FileKind::Json),
        "csv" => Some(FileKind::Csv),
        "html" | "htm" => Some(FileKind::Html),
        "pdf" => Some(FileKind::Pdf),
        e if AUDIO_EXTENSIONS.contains(&e) => Some(FileKind::Audio),
        e if IMAGE_EXTENSIONS.contains(&e) => Some(FileKind::Image),
        e if TEXT_EXTENSIONS.contains(&e) => Some(FileKind::Text),
        _ => None,
    }
}

/// Ingest one file into memory. `extra_tags` are applied to every stored
/// memory; the file name is always stamped as a `source:<name>` tag so the
/// whole import can be found (and cleaned up) via `find_by_tags`.
pub async fn ingest_file(
    cortex: &CerebroCortex,
    path: &Path,
    extra_tags: Vec<String>,
    scope: VisibilityScope,
) -> Result<IngestReport> {
    let start = Instant::now();
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());

    if !path.exists() {
        return Err(anyhow!("file not found: {}", path.display()));
    }
    let Some(kind) = classify(path) else {
        if !path.is_file() {
            return Err(anyhow!("not a file: {}", path.display()));
        }
        return Err(anyhow!(
            "no handler for file type '{}' (supported: text/code, md, json, csv, html, pdf, png/jpg/gif/webp, wav, mts/mts.json/vitals.json)",
            path.extension().and_then(|e| e.to_str()).unwrap_or("<none>"),
        ));
    };

    let mut report = IngestReport {
        file: file_name.clone(),
        kind: Some(kind),
        ..Default::default()
    };

    // `source:<name>` on everything — the provenance/cleanup key.
    let mut base_tags = extra_tags;
    base_tags.push(format!("source:{file_name}"));

    match kind {
        FileKind::Text => {
            let text = read_text(path).await?;
            store_chunks(
                cortex,
                chunk_text(&text),
                MemoryType::Semantic,
                &base_tags,
                &scope,
                &mut report,
            )
            .await;
        }
        FileKind::Html => {
            let text = strip_html(&read_text(path).await?);
            store_chunks(
                cortex,
                chunk_text(&text),
                MemoryType::Semantic,
                &base_tags,
                &scope,
                &mut report,
            )
            .await;
        }
        FileKind::Markdown => {
            let text = read_text(path).await?;
            ingest_markdown(cortex, &text, base_tags.clone(), &scope, &mut report).await;
        }
        FileKind::Json => {
            let text = read_text(path).await?;
            ingest_json(cortex, &text, &base_tags, &scope, &mut report).await;
        }
        FileKind::Csv => {
            let mut csv_tags = base_tags.clone();
            csv_tags.push("csv".to_string());
            csv_tags.push(format!("file:{file_name}"));
            let text = read_text(path).await?;
            ingest_csv(cortex, &text, &csv_tags, &scope, &mut report).await;
        }
        FileKind::Pdf => match extract_pdf_text_async(path).await {
            Ok(text) => {
                store_chunks(
                    cortex,
                    chunk_text(&text),
                    MemoryType::Semantic,
                    &base_tags,
                    &scope,
                    &mut report,
                )
                .await
            }
            Err(e) => report.errors.push(format!("pdf extraction failed: {e}")),
        },
        FileKind::Image => {
            ingest_image(cortex, path, base_tags.clone(), &scope, &mut report).await;
        }
        FileKind::Audio => {
            ingest_audio(cortex, path, base_tags.clone(), &scope, &mut report).await;
        }
        FileKind::Telemetry => {
            ingest_telemetry(cortex, path, base_tags.clone(), &scope, &mut report).await;
        }
    }

    report.duration_secs = start.elapsed().as_secs_f64();
    Ok(report)
}

async fn read_text(path: &Path) -> Result<String> {
    let owned = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let (_, bytes) = crate::vision::read_bounded_regular_file(&owned, MAX_TEXT_FILE_BYTES)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    })
    .await?
}

/// Store a list of chunks through `remember`, tallying into the report.
async fn store_chunks(
    cortex: &CerebroCortex,
    chunks: Vec<String>,
    memory_type: MemoryType,
    tags: &[String],
    scope: &VisibilityScope,
    report: &mut IngestReport,
) {
    let micro_batch = cortex.brain_tier.ingest_micro_batch().max(1);
    let yield_batches = cortex.brain_tier.yield_between_batches();
    let mut processed_in_batch = 0usize;

    for chunk in chunks {
        let chunk = chunk.trim();
        if chunk.len() < MIN_CHUNK_LENGTH {
            report.memories_skipped += 1;
            continue;
        }
        match cortex
            .remember(
                chunk.to_string(),
                Some(memory_type),
                Some(tags.to_vec()),
                None,
                scope.clone(),
            )
            .await
        {
            Ok(node) => {
                report.memories_imported += 1;
                report.memory_ids.push(node.id.0);
            }
            Err(e) => {
                report.memories_skipped += 1;
                report.errors.push(format!("chunk rejected: {e}"));
            }
        }
        processed_in_batch += 1;
        if yield_batches && processed_in_batch.is_multiple_of(micro_batch) {
            tokio::task::yield_now().await;
        }
    }
}

// ── chunking (Python TextAdapter._chunk_text) ───────────────────────────────

/// Split text into memory-sized chunks: blank-line paragraphs, with any
/// paragraph over `MAX_CHUNK_WORDS` re-split at sentence boundaries.
pub fn chunk_text(text: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    for para in split_paragraphs(text) {
        let words = para.split_whitespace().count();
        if words <= MAX_CHUNK_WORDS {
            chunks.push(para);
            continue;
        }
        // Pack sentences up to the word cap (Python's sentence re-split).
        let mut current: Vec<&str> = Vec::new();
        let mut current_words = 0usize;
        for sentence in split_sentences(&para) {
            let s_words = sentence.split_whitespace().count();
            if current_words + s_words > MAX_CHUNK_WORDS && !current.is_empty() {
                chunks.push(current.join(" "));
                current.clear();
                current_words = 0;
            }
            current.push(sentence);
            current_words += s_words;
        }
        if !current.is_empty() {
            chunks.push(current.join(" "));
        }
    }
    chunks
}

/// Split on blank lines (Python `re.split(r"\n\s*\n", text)`).
fn split_paragraphs(text: &str) -> Vec<String> {
    let mut paras = Vec::new();
    let mut current = String::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !current.trim().is_empty() {
                paras.push(current.trim().to_string());
            }
            current.clear();
        } else {
            if !current.is_empty() {
                current.push('\n');
            }
            current.push_str(line);
        }
    }
    if !current.trim().is_empty() {
        paras.push(current.trim().to_string());
    }
    paras
}

/// Split after `.`/`!`/`?` followed by whitespace (Python
/// `re.split(r"(?<=[.!?])\s+", para)`). Returns borrowed slices.
fn split_sentences(para: &str) -> Vec<&str> {
    let bytes = para.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'.' | b'!' | b'?')
            && bytes.get(i + 1).is_some_and(|b| b.is_ascii_whitespace())
        {
            let end = i + 1;
            let sentence = para[start..end].trim();
            if !sentence.is_empty() {
                out.push(sentence);
            }
            // Skip the whitespace run to the next sentence start.
            let mut j = end;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            start = j;
            i = j;
        } else {
            i += 1;
        }
    }
    let tail = para[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

// ── markdown (Python MarkdownAdapter) ───────────────────────────────────────

async fn ingest_markdown(
    cortex: &CerebroCortex,
    text: &str,
    mut tags: Vec<String>,
    scope: &VisibilityScope,
    report: &mut IngestReport,
) {
    let (front, body) = parse_frontmatter(text);

    let default_type = front
        .iter()
        .find(|(k, _)| k == "type")
        .and_then(|(_, v)| serde_json::from_value::<MemoryType>(serde_json::json!(v)).ok())
        .unwrap_or(MemoryType::Semantic);
    for (k, v) in &front {
        if k == "tags" {
            tags.extend(
                v.split(',')
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty()),
            );
        }
    }

    let (intro, sections) = extract_intro_and_sections(&body);
    if sections.is_empty() {
        // No headings → paragraph chunking, same tags.
        store_chunks(
            cortex,
            chunk_text(&body),
            default_type,
            &tags,
            scope,
            report,
        )
        .await;
        return;
    }

    // M-13: preserve pre-`##` introductory content instead of silently dropping it.
    if let Some(pre) = intro {
        store_chunks(cortex, chunk_text(&pre), default_type, &tags, scope, report).await;
    }

    for (title, content) in sections {
        let content = content.trim();
        if content.len() < 3 {
            report.memories_skipped += 1;
            continue;
        }
        let full = if title.is_empty() {
            content.to_string()
        } else {
            format!("{title}: {content}")
        };
        // Section title becomes a slug tag (Python: non-alnum → `_`).
        let mut sec_tags = tags.clone();
        if !title.is_empty() {
            let slug: String = title
                .to_lowercase()
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect::<String>()
                .split('_')
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("_");
            if !slug.is_empty() && !sec_tags.contains(&slug) {
                sec_tags.push(slug);
            }
        }
        // M-13: run section body through `chunk_text` so >500-word sections split cleanly.
        store_chunks(
            cortex,
            chunk_text(&full),
            default_type,
            &sec_tags,
            scope,
            report,
        )
        .await;
    }
}

/// Parse simple `key: value` YAML frontmatter between `---` fences (Python's
/// PyYAML-free parser). Returns (pairs, body).
fn parse_frontmatter(text: &str) -> (Vec<(String, String)>, String) {
    let trimmed = text.trim_start();
    if !trimmed.starts_with("---") {
        return (Vec::new(), text.to_string());
    }
    let lines: Vec<&str> = trimmed.lines().collect();
    let Some(end) = lines.iter().skip(1).position(|l| l.trim() == "---") else {
        return (Vec::new(), text.to_string());
    };
    let end = end + 1; // index in `lines`
    let mut pairs = Vec::new();
    for line in &lines[1..end] {
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim().to_string();
            let v = v.trim().trim_matches(|c| c == '[' || c == ']').to_string();
            if !k.is_empty() {
                pairs.push((k, v.trim_matches(|c| c == '\'' || c == '"').to_string()));
            }
        }
    }
    (pairs, lines[end + 1..].join("\n"))
}

/// Extract `(optional_intro_before_first_h2, h2_sections)` while ignoring `## `
/// lines inside ```` ``` ```` or `~~~` fenced code blocks (`M-13`).
fn extract_intro_and_sections(text: &str) -> (Option<String>, Vec<(String, String)>) {
    let mut headings: Vec<(usize, usize, String)> = Vec::new();
    let mut offset = 0usize;
    let mut in_fence: Option<&str> = None;

    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if let Some(fence_marker) = in_fence {
            if trimmed.starts_with(fence_marker) {
                in_fence = None;
            }
        } else if trimmed.starts_with("```") {
            in_fence = Some("```");
        } else if trimmed.starts_with("~~~") {
            in_fence = Some("~~~");
        } else if let Some(title) = line.trim_end().strip_prefix("## ") {
            headings.push((offset, offset + line.len(), title.trim().to_string()));
        }
        offset += line.len();
    }
    if headings.is_empty() {
        return (None, Vec::new());
    }
    let first_start = headings[0].0;
    let intro = {
        let pre = text[..first_start].trim();
        if pre.len() >= MIN_CHUNK_LENGTH {
            Some(pre.to_string())
        } else {
            None
        }
    };
    let mut sections = Vec::new();
    for (i, (_, body_start, title)) in headings.iter().enumerate() {
        let end = headings
            .get(i + 1)
            .map_or(text.len(), |(next_start, _, _)| *next_start);
        let body = text[*body_start..end.max(*body_start)].trim().to_string();
        sections.push((title.clone(), body));
    }
    (intro, sections)
}

#[cfg(test)]
fn extract_sections(text: &str) -> Vec<(String, String)> {
    extract_intro_and_sections(text).1
}

// ── json (Python JSONAdapter) ───────────────────────────────────────────────

async fn ingest_json(
    cortex: &CerebroCortex,
    text: &str,
    base_tags: &[String],
    scope: &VisibilityScope,
    report: &mut IngestReport,
) {
    let data: serde_json::Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => {
            report.errors.push(format!("invalid JSON: {e}"));
            return;
        }
    };
    // A list of records, or a {"memories":[...]}/{"records":[...]} wrapper.
    let records = match &data {
        serde_json::Value::Array(a) => a.clone(),
        serde_json::Value::Object(o) => o
            .get("memories")
            .or_else(|| o.get("records"))
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default(),
        _ => {
            report
                .errors
                .push("JSON root must be a list or dict".to_string());
            return;
        }
    };
    for (i, record) in records.iter().enumerate() {
        let (content, mem_type, rec_tags, salience) = match record {
            serde_json::Value::String(s) => (s.clone(), None, Vec::new(), None),
            serde_json::Value::Object(o) => {
                let content = o.get("content").and_then(|v| v.as_str()).unwrap_or("");
                if content.len() < 3 {
                    report.memories_skipped += 1;
                    continue;
                }
                let mem_type: Option<MemoryType> = o
                    .get("type")
                    .and_then(|v| serde_json::from_value(v.clone()).ok());
                let rec_tags: Vec<String> = o
                    .get("tags")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|t| t.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let salience = o.get("salience").and_then(|v| v.as_f64()).map(|f| f as f32);
                (content.to_string(), mem_type, rec_tags, salience)
            }
            _ => {
                report
                    .errors
                    .push(format!("record {i}: expected string or dict"));
                report.memories_skipped += 1;
                continue;
            }
        };
        let mut tags = base_tags.to_vec();
        tags.extend(rec_tags);
        match cortex
            .remember(content, mem_type, Some(tags), salience, scope.clone())
            .await
        {
            Ok(node) => {
                report.memories_imported += 1;
                report.memory_ids.push(node.id.0);
            }
            Err(e) => {
                report.memories_skipped += 1;
                report.errors.push(format!("record {i} rejected: {e}"));
            }
        }
    }
}

// ── csv (Python CSVAdapter) ─────────────────────────────────────────────────

async fn ingest_csv(
    cortex: &CerebroCortex,
    text: &str,
    tags: &[String],
    scope: &VisibilityScope,
    report: &mut IngestReport,
) {
    let delim = sniff_delimiter(text);
    let mut parsed_rows = parse_csv_rows(text, delim);
    if parsed_rows.len() < 2 {
        report.errors.push("CSV file is empty".to_string());
        return;
    }
    let headers = parsed_rows.remove(0);
    let rows = parsed_rows;

    if rows.len() > CSV_ROW_THRESHOLD {
        let sample = rows[0]
            .iter()
            .zip(&headers)
            .map(|(v, h)| format!("{h}={v}"))
            .collect::<Vec<_>>()
            .join(", ");
        let summary = format!(
            "CSV dataset {}: {} rows, columns [{}]. Sample row: {}",
            report.file,
            rows.len(),
            headers.join(", "),
            sample,
        );
        let mut schema_tags = tags.to_vec();
        schema_tags.push("schema".to_string());
        store_chunks(
            cortex,
            vec![summary],
            MemoryType::Semantic,
            &schema_tags,
            scope,
            report,
        )
        .await;
        return;
    }

    for row in rows {
        let content = row
            .iter()
            .zip(&headers)
            .filter(|(v, _)| !v.is_empty())
            .map(|(v, h)| format!("{h}: {v}"))
            .collect::<Vec<_>>()
            .join(" | ");
        store_chunks(
            cortex,
            vec![content],
            MemoryType::Semantic,
            tags,
            scope,
            report,
        )
        .await;
    }
}

/// Pick the delimiter that splits the first line into the most unquoted fields (`M-13`),
/// defaulting to `','` on 1-column CSVs instead of tie-breaking to `'|'`.
fn sniff_delimiter(text: &str) -> char {
    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let mut best = ',';
    let mut best_count = 0usize;
    for cand in [',', ';', '\t', '|'] {
        let mut count = 0usize;
        let mut in_quotes = false;
        for ch in first.chars() {
            if ch == '"' {
                in_quotes = !in_quotes;
            } else if !in_quotes && ch == cand {
                count += 1;
            }
        }
        if count > best_count {
            best_count = count;
            best = cand;
        }
    }
    best
}

/// Quote-aware RFC-4180 CSV row/field parser (`M-13`).
fn parse_csv_rows(text: &str, delim: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut fields = Vec::new();
        let mut cur = String::new();
        let mut in_quotes = false;
        let mut chars = line.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_quotes {
                if ch == '"' {
                    if chars.peek() == Some(&'"') {
                        cur.push('"');
                        chars.next();
                    } else {
                        in_quotes = false;
                    }
                } else {
                    cur.push(ch);
                }
            } else if ch == '"' {
                in_quotes = true;
            } else if ch == delim {
                fields.push(cur.trim().to_string());
                cur.clear();
            } else {
                cur.push(ch);
            }
        }
        fields.push(cur.trim().to_string());
        rows.push(fields);
    }
    rows
}

// ── html ────────────────────────────────────────────────────────────────────

/// Case-insensitive ASCII prefix probe directly on `&str` without allocating a
/// `to_lowercase()` copy whose UTF-8 byte offsets diverge on multibyte chars (`H-09`).
fn starts_with_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    haystack
        .get(..needle.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(needle))
}

/// Case-insensitive search for an ASCII `needle` inside `haystack`.
/// Because ASCII bytes (`< 0x80`) never appear inside multibyte UTF-8 sequences,
/// any matched byte offset is guaranteed to be a valid UTF-8 char boundary (`H-09`).
fn find_ignore_ascii_case(haystack: &str, needle: &str) -> Option<usize> {
    debug_assert!(needle.is_ascii());
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || hb.len() < nb.len() {
        return None;
    }
    hb.windows(nb.len())
        .position(|w| w.eq_ignore_ascii_case(nb))
}

/// Drop `<script>`/`<style>` blocks, strip tags, decode the common entities.
pub fn strip_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut skip_until: Option<&'static str> = None;
    let mut i = 0usize;
    for (idx, c) in html.char_indices() {
        if idx < i {
            continue;
        }
        let rest = &html[idx..];
        if let Some(close) = skip_until {
            if let Some(pos) = find_ignore_ascii_case(rest, close) {
                i = idx + pos + close.len();
                skip_until = None;
            } else {
                break;
            }
            continue;
        }
        if c == '<' {
            if starts_with_ignore_ascii_case(rest, "<script") {
                skip_until = Some("</script>");
                continue;
            }
            if starts_with_ignore_ascii_case(rest, "<style") {
                skip_until = Some("</style>");
                continue;
            }
            if starts_with_ignore_ascii_case(rest, "</p>")
                || starts_with_ignore_ascii_case(rest, "</div>")
                || starts_with_ignore_ascii_case(rest, "</h")
                || starts_with_ignore_ascii_case(rest, "<br")
            {
                out.push('\n');
                out.push('\n');
            }
            if let Some(pos) = rest.find('>') {
                i = idx + pos + 1;
            } else {
                break;
            }
            continue;
        }
        out.push(c);
    }
    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

// ── pdf ─────────────────────────────────────────────────────────────────────

/// Extract all page text with `lopdf` over bounded file bytes (`H-10`).
fn extract_pdf_text(path: &Path) -> Result<String> {
    let (_, bytes) = crate::vision::read_bounded_regular_file(path, MAX_PDF_FILE_BYTES)?;
    let doc = lopdf::Document::load_mem(&bytes)?;
    let pages: Vec<u32> = doc.get_pages().keys().copied().collect();
    if pages.is_empty() {
        return Err(anyhow!("PDF has no pages"));
    }
    let text = doc.extract_text(&pages)?;
    if text.trim().is_empty() {
        return Err(anyhow!("no extractable text (scanned/image-only PDF?)"));
    }
    Ok(text)
}

async fn extract_pdf_text_async(path: &Path) -> Result<String> {
    let owned = path.to_path_buf();
    tokio::task::spawn_blocking(move || extract_pdf_text(&owned)).await?
}

// ── images ──────────────────────────────────────────────────────────────────

async fn ingest_image(
    cortex: &CerebroCortex,
    path: &Path,
    mut tags: Vec<String>,
    scope: &VisibilityScope,
    report: &mut IngestReport,
) {
    let path_str = path.to_string_lossy().to_string();
    let prep =
        tokio::task::spawn_blocking(move || crate::vision::prepare_from_path(&path_str)).await;
    let image = match prep {
        Ok(Ok(img)) => img,
        Ok(Err(e)) => {
            report.errors.push(format!("image read failed: {e}"));
            return;
        }
        Err(e) => {
            report.errors.push(format!("image read task failed: {e}"));
            return;
        }
    };
    let cfg = crate::vision::VisionConfig::from_env();
    let caption = match crate::vision::describe(&cfg, &image, None).await {
        Ok(c) => c,
        Err(e) => {
            report.errors.push(format!("caption failed: {e}"));
            return;
        }
    };
    if !tags.iter().any(|t| t == "vision") {
        tags.push("vision".to_string());
    }
    match cortex
        .remember(
            caption.text,
            Some(MemoryType::Episodic),
            Some(tags),
            None,
            scope.clone(),
        )
        .await
    {
        Ok(node) => {
            report.memories_imported += 1;
            if let Ok(bytes) = image.decoded() {
                if let Err(e) = cortex
                    .index_image(&node.id, bytes, Some(path.to_string_lossy().to_string()))
                    .await
                {
                    report
                        .errors
                        .push(format!("visual index failed (caption kept): {e}"));
                }
            }
            report.memory_ids.push(node.id.0);
        }
        Err(e) => {
            report.memories_skipped += 1;
            report.errors.push(format!("caption rejected: {e}"));
        }
    }
}

// ── Column 3 (`Auditus`) & Column 4 (`Soma`) ingestion (`Slice P3`, `D19`) ─

#[cfg(feature = "embeddings")]
static AUDIO_JEPA_ENCODER: tokio::sync::OnceCell<Option<cerebro_infer::AudioJepaEncoder>> =
    tokio::sync::OnceCell::const_new();

#[cfg(feature = "embeddings")]
static MTS_JEPA_ENCODER: tokio::sync::OnceCell<Option<cerebro_infer::MtsJepaEncoder>> =
    tokio::sync::OnceCell::const_new();

#[cfg(feature = "embeddings")]
static MTS_SPINOR_ENCODER: tokio::sync::OnceCell<Option<cerebro_infer::MtsSpinorEncoder>> =
    tokio::sync::OnceCell::const_new();

#[cfg(feature = "embeddings")]
async fn optional_mts_spinor() -> Option<cerebro_infer::MtsSpinorEncoder> {
    MTS_SPINOR_ENCODER
        .get_or_init(|| async {
            match crate::infer_hub::load_optional_mts_spinor_encoder().await {
                Ok(enc) => Some(enc),
                Err(e) => {
                    tracing::warn!(
                        "MTS-Spinor init failed ({e}) — falling back to MTS-JEPA / somatic digest"
                    );
                    None
                }
            }
        })
        .await
        .clone()
}

#[cfg(feature = "embeddings")]
async fn optional_audio_jepa() -> Option<cerebro_infer::AudioJepaEncoder> {
    AUDIO_JEPA_ENCODER
        .get_or_init(|| async {
            match crate::infer_hub::load_optional_audio_jepa_encoder().await {
                Ok(enc) => enc,
                Err(e) => {
                    tracing::warn!(
                        "Audio-JEPA checkpoint load failed ({e}) — acoustic digest fallback"
                    );
                    None
                }
            }
        })
        .await
        .clone()
}

#[cfg(feature = "embeddings")]
async fn optional_mts_jepa() -> Option<cerebro_infer::MtsJepaEncoder> {
    MTS_JEPA_ENCODER
        .get_or_init(|| async {
            match crate::infer_hub::load_optional_mts_jepa_encoder().await {
                Ok(enc) => enc,
                Err(e) => {
                    tracing::warn!(
                        "MTS-JEPA checkpoint load failed ({e}) — somatic digest fallback"
                    );
                    None
                }
            }
        })
        .await
        .clone()
}

async fn ingest_audio(
    cortex: &CerebroCortex,
    path: &Path,
    mut tags: Vec<String>,
    scope: &VisibilityScope,
    report: &mut IngestReport,
) {
    let owned = path.to_path_buf();
    let file_label = report.file.clone();
    let raw_res = tokio::task::spawn_blocking(move || {
        crate::vision::read_bounded_regular_file(&owned, MAX_AUDIO_FILE_BYTES)
    })
    .await;
    let bytes = match raw_res {
        Ok(Ok((_, b))) => b,
        Ok(Err(e)) => {
            report.errors.push(format!("audio read failed: {e}"));
            return;
        }
        Err(e) => {
            report.errors.push(format!("audio read task failed: {e}"));
            return;
        }
    };

    #[cfg(feature = "embeddings")]
    let (summary, neural_vec) = {
        let maybe_enc = optional_audio_jepa().await;
        let res = tokio::task::spawn_blocking(move || -> Result<(String, Option<Vec<f32>>)> {
            if let Some(enc) = maybe_enc {
                let out = enc.encode_wav_bytes(&bytes)?;
                let d = &out.acoustic;
                let text = format!(
                    "[Audio 16kHz WAV] file={file_label} duration={:.2}s orig_rate={}Hz ch={} rms={:.1}dBFS peak={:.1}dBFS dominant_freq={:.1}Hz zcr={:.4} patches={}",
                    d.duration_secs, d.orig_sample_rate, d.orig_channels, d.rms_dbfs, d.peak_dbfs, d.dominant_freq_hz, d.zero_crossing_rate, out.num_patches
                );
                Ok((text, Some(out.cls_plus_mean)))
            } else {
                let d = cerebro_infer::decode_wav_mono_16khz(&bytes)?;
                let (_, np) = cerebro_infer::compute_log_mel_patches_16x16(&d.samples_16khz, 256);
                let text = format!(
                    "[Audio 16kHz WAV] file={file_label} duration={:.2}s orig_rate={}Hz ch={} rms={:.1}dBFS peak={:.1}dBFS dominant_freq={:.1}Hz zcr={:.4} patches={np}",
                    d.duration_secs, d.orig_sample_rate, d.orig_channels, d.rms_dbfs, d.peak_dbfs, d.dominant_freq_hz, d.zero_crossing_rate
                );
                Ok((text, None))
            }
        })
        .await;
        match res {
            Ok(Ok(pair)) => pair,
            Ok(Err(e)) => {
                report.errors.push(format!("WAV decode failed: {e}"));
                return;
            }
            Err(e) => {
                report.errors.push(format!("WAV task failed: {e}"));
                return;
            }
        }
    };

    #[cfg(not(feature = "embeddings"))]
    let (summary, neural_vec): (String, Option<Vec<f32>>) = {
        if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            report
                .errors
                .push("WAV decode failed: invalid RIFF/WAVE header".to_string());
            return;
        }
        let sr = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]).max(1);
        let ch = u16::from_le_bytes([bytes[22], bytes[23]]).max(1);
        let approx_secs =
            (bytes.len().saturating_sub(44) as f32) / ((sr as f32) * (ch as f32) * 2.0);
        (
            format!(
                "[Audio WAV Nano] file={file_label} approx_duration={approx_secs:.2}s orig_rate={sr}Hz ch={ch}"
            ),
            None,
        )
    };

    for tag in ["audio", "wav"] {
        if !tags.iter().any(|t| t == tag) {
            tags.push(tag.to_string());
        }
    }

    match cortex
        .remember(
            summary,
            Some(MemoryType::Episodic),
            Some(tags),
            None,
            scope.clone(),
        )
        .await
    {
        Ok(node) => {
            if let Some(vec) = neural_vec {
                let _ = cortex
                    .storage
                    .read()
                    .await
                    .sqlite
                    .store_modality_metadata_embedding(
                        &node.id,
                        crate::jepa::META_KEY_AUDIO_EMBEDDING,
                        &vec,
                    )
                    .await;
            }
            report.memories_imported += 1;
            report.memory_ids.push(node.id.0);
        }
        Err(e) => {
            report.memories_skipped += 1;
            report.errors.push(format!("audio memory rejected: {e}"));
        }
    }
}

async fn ingest_telemetry(
    cortex: &CerebroCortex,
    path: &Path,
    mut tags: Vec<String>,
    scope: &VisibilityScope,
    report: &mut IngestReport,
) {
    let text = match read_text(path).await {
        Ok(t) => t,
        Err(e) => {
            report.errors.push(format!("telemetry read failed: {e}"));
            return;
        }
    };
    let file_label = report.file.clone();

    #[cfg(feature = "embeddings")]
    struct SomaticSpinorDiag {
        verdict: cerebro_infer::TwoKeyBtspVerdict,
        d_cos: f32,
        z_glial: f32,
        glial_tension: f32,
    }

    #[cfg(feature = "embeddings")]
    let (summary, peak_z, neural_vec, spinor_diag): (
        String,
        f32,
        Option<Vec<f32>>,
        Option<SomaticSpinorDiag>,
    ) = {
        let win = match cerebro_infer::MtsWindow::parse_str(&text) {
            Ok(w) => w,
            Err(e) => {
                report.errors.push(format!("MTS parse failed: {e}"));
                return;
            }
        };
        let summary = win.format_summary(&file_label);
        let peak_z = win.peak_abs_z;

        if cortex.spinor_config.mts_spinor {
            if let Some(spinor_enc) = optional_mts_spinor().await {
                let node_name = win.node_id.as_deref().unwrap_or("default_node").to_string();
                let spinal_bus = cortex.spinal.clone();
                let spinal_chan = spinal_bus.node_channel(&node_name);
                let soma_bridge = cortex.jepa_snapshot().soma_bridge.clone();
                let (cls_256, diag) = tokio::task::spawn_blocking(move || {
                    let (cls_opt, diag, hub_opt, vitals_preview) =
                        spinal_chan.with_spinor_state(|st, nom_hub_opt| {
                            let ticks = spinor_enc.stream_window(st, &win);
                            let Some(last_tick) = ticks.last().cloned() else {
                                return (
                                    None,
                                    SomaticSpinorDiag {
                                        verdict: cerebro_infer::TwoKeyBtspVerdict::Nominal,
                                        d_cos: 1.0,
                                        z_glial: 0.0,
                                        glial_tension: 0.0,
                                    },
                                    None,
                                    Vec::new(),
                                );
                            };

                            // Aggregate peak Glial z-score and minimum directional cosine across the burst
                            let mut max_z = last_tick.z_glial;
                            let mut min_d_cos = last_tick.d_cos_somatic;
                            let mut peak_tension = last_tick.glial_tension;
                            for tk in &ticks {
                                if tk.z_glial > max_z {
                                    max_z = tk.z_glial;
                                    peak_tension = tk.glial_tension;
                                }
                                let step_d_cos = if let Some(ref sb) = soma_bridge {
                                    if sb.bridge.in_dim == tk.cls_256.len() {
                                        let p_hub = sb.bridge.project_to_hub(&tk.cls_256);
                                        match nom_hub_opt {
                                            Some(ref nh) => {
                                                crate::storage::vector::cosine(&p_hub, nh)
                                            }
                                            None => 1.0,
                                        }
                                    } else {
                                        tk.d_cos_somatic
                                    }
                                } else {
                                    tk.d_cos_somatic
                                };
                                if step_d_cos < min_d_cos {
                                    min_d_cos = step_d_cos;
                                }
                            }

                            let warmed =
                                (st.nominal_count as usize) >= spinor_enc.config().warmup_ticks;
                            let verdict = if warmed {
                                cerebro_infer::classify_two_key_btsp(min_d_cos, max_z)
                            } else {
                                cerebro_infer::TwoKeyBtspVerdict::Nominal
                            };

                            let projected_hub = soma_bridge.as_ref().and_then(|sb| {
                                (sb.bridge.in_dim == last_tick.cls_256.len())
                                    .then(|| sb.bridge.project_to_hub(&last_tick.cls_256))
                            });

                            if verdict == cerebro_infer::TwoKeyBtspVerdict::Nominal {
                                if let Some(ref p_hub) = projected_hub {
                                    *nom_hub_opt = Some(match nom_hub_opt.take() {
                                        None => p_hub.clone(),
                                        Some(mut prev) => {
                                            let a = spinor_enc.config().glial_ema_alpha;
                                            let mut norm2 = 0.0f32;
                                            for (p, &cur) in prev.iter_mut().zip(p_hub.iter()) {
                                                *p = (1.0 - a) * (*p) + a * cur;
                                                norm2 += (*p) * (*p);
                                            }
                                            let n = norm2.sqrt().max(1e-8);
                                            for p in &mut prev {
                                                *p /= n;
                                            }
                                            prev
                                        }
                                    });
                                }
                            }

                            let vitals: Vec<f32> = win
                                .channels
                                .iter()
                                .take(32)
                                .map(|c| c.1.last().copied().unwrap_or(0.0))
                                .collect();

                            (
                                Some(last_tick.cls_256),
                                SomaticSpinorDiag {
                                    verdict,
                                    d_cos: min_d_cos,
                                    z_glial: max_z,
                                    glial_tension: peak_tension,
                                },
                                projected_hub,
                                vitals,
                            )
                        });

                    let v_code = match diag.verdict {
                        cerebro_infer::TwoKeyBtspVerdict::Nominal => 0,
                        cerebro_infer::TwoKeyBtspVerdict::SilentDrift => 1,
                        cerebro_infer::TwoKeyBtspVerdict::SensorSpike => 2,
                        cerebro_infer::TwoKeyBtspVerdict::AcuteBtsp => 3,
                    };
                    let _ = spinal_bus.publish_soma_observation(
                        &node_name,
                        hub_opt.as_deref(),
                        &vitals_preview,
                        diag.z_glial,
                        diag.glial_tension,
                        diag.d_cos,
                        v_code,
                    );
                    (cls_opt, diag)
                })
                .await
                .unwrap_or((
                    None,
                    SomaticSpinorDiag {
                        verdict: cerebro_infer::TwoKeyBtspVerdict::Nominal,
                        d_cos: 1.0,
                        z_glial: 0.0,
                        glial_tension: 0.0,
                    },
                ));
                (summary, peak_z, cls_256, Some(diag))
            } else {
                (summary, peak_z, None, None)
            }
        } else {
            let neural_vec = if let Some(enc) = optional_mts_jepa().await {
                tokio::task::spawn_blocking(move || enc.encode_window(&win).map(|o| o.cls_256))
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            } else {
                None
            };
            (summary, peak_z, neural_vec, None)
        }
    };

    #[cfg(not(feature = "embeddings"))]
    let (summary, peak_z, neural_vec): (String, f32, Option<Vec<f32>>) = {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            report
                .errors
                .push("MTS parse failed: empty telemetry payload".to_string());
            return;
        }
        let preview: String = trimmed.chars().take(320).collect();
        (
            format!("[Somatic Telemetry Nano] source={file_label} | {preview}"),
            0.0,
            None,
        )
    };

    for tag in ["telemetry", "soma"] {
        if !tags.iter().any(|t| t == tag) {
            tags.push(tag.to_string());
        }
    }

    #[cfg(feature = "embeddings")]
    let is_hazard = if let Some(ref sd) = spinor_diag {
        match sd.verdict {
            cerebro_infer::TwoKeyBtspVerdict::AcuteBtsp => {
                if !tags.iter().any(|t| t == "somatic_hazard") {
                    tags.push("somatic_hazard".to_string());
                }
                true
            }
            cerebro_infer::TwoKeyBtspVerdict::SilentDrift => {
                tracing::info!(
                    d_cos = sd.d_cos,
                    z_glial = sd.z_glial,
                    "mts-spinor-v1 silent somatic regime drift (working-layer update, no emergency BTSP)"
                );
                if !tags.iter().any(|t| t == "somatic_drift") {
                    tags.push("somatic_drift".to_string());
                }
                false
            }
            cerebro_infer::TwoKeyBtspVerdict::SensorSpike => {
                tracing::warn!(
                    d_cos = sd.d_cos,
                    z_glial = sd.z_glial,
                    "mts-spinor-v1 transient somatic shock / sensor spike quarantined from baseline"
                );
                if !tags.iter().any(|t| t == "somatic_sensor_spike") {
                    tags.push("somatic_sensor_spike".to_string());
                }
                false
            }
            cerebro_infer::TwoKeyBtspVerdict::Nominal => false,
        }
    } else {
        let h = peak_z >= cortex.l5_config.btsp_surprise_z;
        if h && !tags.iter().any(|t| t == "somatic_hazard") {
            tags.push("somatic_hazard".to_string());
        }
        h
    };

    #[cfg(not(feature = "embeddings"))]
    let is_hazard = {
        let h = peak_z >= cortex.l5_config.btsp_surprise_z;
        if h && !tags.iter().any(|t| t == "somatic_hazard") {
            tags.push("somatic_hazard".to_string());
        }
        h
    };

    match cortex
        .remember(
            summary,
            Some(MemoryType::Episodic),
            Some(tags),
            None,
            scope.clone(),
        )
        .await
    {
        Ok(mut node) => {
            if let Some(vec) = neural_vec {
                let _ = cortex
                    .storage
                    .read()
                    .await
                    .sqlite
                    .store_modality_metadata_embedding(
                        &node.id,
                        crate::jepa::META_KEY_SOMA_EMBEDDING,
                        &vec,
                    )
                    .await;
                if let Ok(Some(reloaded)) = cortex
                    .storage
                    .read()
                    .await
                    .sqlite
                    .get_memory(&node.id, scope)
                    .await
                {
                    node = reloaded;
                }
            }

            #[cfg(feature = "embeddings")]
            if let Some(ref sd) = spinor_diag {
                if !node.metadata.is_object() {
                    node.metadata = serde_json::json!({});
                }
                if let Some(obj) = node.metadata.as_object_mut() {
                    obj.insert("soma_engine".into(), serde_json::json!("mts_spinor_v1"));
                    obj.insert("soma_verdict".into(), serde_json::json!(sd.verdict));
                    obj.insert("soma_d_cos".into(), serde_json::json!(sd.d_cos));
                    obj.insert("soma_z_glial".into(), serde_json::json!(sd.z_glial));
                    obj.insert(
                        "soma_glial_tension".into(),
                        serde_json::json!(sd.glial_tension),
                    );
                    match sd.verdict {
                        cerebro_infer::TwoKeyBtspVerdict::SilentDrift => {
                            obj.insert("l5_plasticity".into(), serde_json::json!("silent_drift"));
                        }
                        cerebro_infer::TwoKeyBtspVerdict::SensorSpike => {
                            obj.insert(
                                "l5_plasticity".into(),
                                serde_json::json!("sensor_spike_quarantined"),
                            );
                        }
                        _ => {}
                    }
                }
            }

            // Somatic BTSP hazard consolidation (`L3` + `P3` + `SP4`, `D16`/`D19`/`D21`):
            // acute sensor anomalies (`peak_z >= btsp_surprise_z` or Two-Key `d_cos < 0.15 && z_glial > 3.0`)
            // trigger one-shot Trial-1 LongTerm + 3.5x FSRS plateau consolidation!
            if cortex.l5_config.enabled && is_hazard {
                node.layer = crate::types::MemoryLayer::LongTerm;
                node.salience = node.salience.max(0.85);
                node.emotional_intensity = node.emotional_intensity.max(0.80);
                node.strength.stability =
                    (node.strength.stability * 3.5).min(crate::config::FSRS_MAX_STABILITY);
                if !node.metadata.is_object() {
                    node.metadata = serde_json::json!({});
                }
                if let Some(obj) = node.metadata.as_object_mut() {
                    #[cfg(feature = "embeddings")]
                    let mode_label = if spinor_diag.is_some() {
                        "btsp_two_key_plateau"
                    } else {
                        "btsp_plateau"
                    };
                    #[cfg(not(feature = "embeddings"))]
                    let mode_label = "btsp_plateau";
                    obj.insert("l5_plasticity".into(), serde_json::json!(mode_label));
                    obj.insert("soma_peak_z".into(), serde_json::json!(peak_z));
                }
            }

            #[cfg(feature = "embeddings")]
            let should_persist_meta =
                (cortex.l5_config.enabled && is_hazard) || spinor_diag.is_some();
            #[cfg(not(feature = "embeddings"))]
            let should_persist_meta = cortex.l5_config.enabled && is_hazard;

            if should_persist_meta {
                let st = cortex.storage.read().await;
                let _ = st.sqlite.update_memory(&node).await;
                if crate::spinal::is_hot_reflex_candidate(&node) {
                    let _ = cortex.spinal.refresh_hot_slab(&st.sqlite, "").await;
                }
            }

            report.memories_imported += 1;
            report.memory_ids.push(node.id.0);
        }
        Err(e) => {
            report.memories_skipped += 1;
            report
                .errors
                .push(format!("telemetry memory rejected: {e}"));
        }
    }
}

// ── tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn classify_routes_by_extension() {
        let p = |s: &str| PathBuf::from(s);
        assert_eq!(classify(&p("notes.md")), Some(FileKind::Markdown));
        assert_eq!(classify(&p("data.JSON")), Some(FileKind::Json));
        assert_eq!(classify(&p("t.csv")), Some(FileKind::Csv));
        assert_eq!(classify(&p("page.html")), Some(FileKind::Html));
        assert_eq!(classify(&p("doc.pdf")), Some(FileKind::Pdf));
        assert_eq!(classify(&p("shot.PNG")), Some(FileKind::Image));
        assert_eq!(classify(&p("voice.wav")), Some(FileKind::Audio));
        assert_eq!(classify(&p("CLIP.WAV")), Some(FileKind::Audio));
        assert_eq!(classify(&p("pi5.mts.json")), Some(FileKind::Telemetry));
        assert_eq!(classify(&p("node.VITALS.JSON")), Some(FileKind::Telemetry));
        assert_eq!(classify(&p("imu.mts")), Some(FileKind::Telemetry));
        assert_eq!(classify(&p("main.rs")), Some(FileKind::Text));
        assert_eq!(classify(&p("binary.bin")), None);
        assert_eq!(classify(&p("no_extension")), None);
    }

    #[test]
    fn chunk_text_splits_paragraphs_and_long_ones_at_sentences() {
        // Two paragraphs → two chunks.
        let chunks = chunk_text("first paragraph here\n\nsecond paragraph here");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], "first paragraph here");

        // One >500-word paragraph of sentences → multiple ≤500-word chunks.
        let sentence = "This sentence has exactly seven words in. ";
        let big = sentence.repeat(100); // 700 words, one paragraph
        let chunks = chunk_text(&big);
        assert!(chunks.len() >= 2, "must split, got {}", chunks.len());
        for c in &chunks {
            assert!(
                c.split_whitespace().count() <= MAX_CHUNK_WORDS,
                "chunk exceeds cap: {} words",
                c.split_whitespace().count()
            );
        }
    }

    #[test]
    fn sentences_split_on_terminators() {
        let s = split_sentences("One. Two! Three? Four");
        assert_eq!(s, vec!["One.", "Two!", "Three?", "Four"]);
    }

    #[test]
    fn frontmatter_parses_and_strips() {
        let (front, body) =
            parse_frontmatter("---\ntype: procedural\ntags: [a, b]\n---\nBody text");
        assert!(front.iter().any(|(k, v)| k == "type" && v == "procedural"));
        assert!(front.iter().any(|(k, v)| k == "tags" && v == "a, b"));
        assert_eq!(body.trim(), "Body text");
        // No frontmatter → untouched.
        let (front, body) = parse_frontmatter("Just text");
        assert!(front.is_empty());
        assert_eq!(body, "Just text");
    }

    #[test]
    fn sections_extract_by_h2() {
        let md = "intro\n\n## First\nalpha beta\n\n## Second\ngamma delta\n";
        let sections = extract_sections(md);
        assert_eq!(sections.len(), 2);
        assert_eq!(sections[0].0, "First");
        assert!(sections[0].1.contains("alpha beta"));
        assert_eq!(sections[1].0, "Second");
        assert!(sections[1].1.contains("gamma delta"));
        // No ## headings → empty (caller falls back to paragraph chunking).
        assert!(extract_sections("plain\n\ntext").is_empty());
    }

    #[test]
    fn html_strips_tags_scripts_and_entities() {
        let html = "<html><head><style>body{color:red}</style>\
                    <script>var x=1;</script></head>\
                    <body><h1>Title</h1><p>Hello &amp; welcome</p></body></html>";
        let text = strip_html(html);
        assert!(text.contains("Title"));
        assert!(text.contains("Hello & welcome"));
        assert!(!text.contains("var x"), "script content must be dropped");
        assert!(!text.contains("color:red"), "style content must be dropped");
        assert!(!text.contains('<'), "no tags may survive");
    }

    #[test]
    fn strip_html_handles_multibyte_case_expanding_utf8_without_panic() {
        // H-09 regression: `'İ'` (2 bytes) expands to `"i\u{307}"` (3 bytes) under `to_lowercase()`,
        // which used to panic on UTF-8 char boundaries when slicing `lower[idx..]`.
        let html = "İ<b>Ç</b><SCRIPT>var s = 'İ';</SCRIPT><p>årsak &amp; café</p>";
        let text = strip_html(html);
        assert!(text.contains("İÇ"));
        assert!(text.contains("årsak & café"));
        assert!(!text.contains("var s"));
    }

    #[cfg(unix)]
    #[test]
    fn bounded_reader_rejects_proc_symlinks() {
        let dir = tempfile::TempDir::new().unwrap();
        let link = dir.path().join("sneaky.txt");
        std::os::unix::fs::symlink("/proc/self/cmdline", &link).unwrap();
        let err = crate::vision::read_bounded_regular_file(&link, 1024).unwrap_err();
        assert!(
            err.to_string().contains("virtual or device path"),
            "got: {err}"
        );
    }

    #[test]
    fn csv_delimiter_sniffing() {
        assert_eq!(sniff_delimiter("a,b,c\n1,2,3"), ',');
        assert_eq!(sniff_delimiter("a;b;c\n1;2;3"), ';');
        assert_eq!(sniff_delimiter("a\tb\tc"), '\t');
        assert_eq!(
            sniff_delimiter("single_column\nval1\nval2"),
            ',',
            "1-column CSV must default to ',' instead of '|'"
        );
        let rows = parse_csv_rows("city,note\n\"Oslo, Norway\",\"said \"\"hei\"\"\"", ',');
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1], vec!["Oslo, Norway", "said \"hei\""]);
    }

    #[test]
    fn markdown_preserves_intro_and_ignores_h2_inside_code_fences() {
        let md = "Introductory overview paragraph before any h2 section.\n\n\
                  ## Real Section\nSome prose.\n```bash\n## comment inside bash fence\necho ok\n```\nMore prose.\n";
        let (intro, sections) = extract_intro_and_sections(md);
        assert_eq!(
            intro.as_deref(),
            Some("Introductory overview paragraph before any h2 section.")
        );
        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0].0, "Real Section");
        assert!(sections[0].1.contains("## comment inside bash fence"));
    }

    // Build a one-page PDF with lopdf, then extract it back — proves the
    // extraction path without any binary fixture in the repo.
    #[test]
    fn pdf_roundtrip_extracts_text() {
        use lopdf::content::{Content, Operation};
        use lopdf::{dictionary, Document, Object, Stream};

        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font_id },
        });
        let content = Content {
            operations: vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 24.into()]),
                Operation::new("Td", vec![100.into(), 600.into()]),
                Operation::new(
                    "Tj",
                    vec![Object::string_literal("cerebro ingestion test page")],
                ),
                Operation::new("ET", vec![]),
            ],
        };
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id, "Contents" => content_id,
        });
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![page_id.into()],
                "Count" => 1,
                "Resources" => resources_id,
                "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            }),
        );
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog", "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("test.pdf");
        doc.save(&path).unwrap();

        let text = extract_pdf_text(&path).unwrap();
        assert!(
            text.contains("cerebro ingestion test page"),
            "extracted text must round-trip, got: {text:?}"
        );
    }

    #[cfg(feature = "embeddings")]
    #[tokio::test]
    async fn mts_spinor_ingest_persists_soma_embedding_and_two_key_metadata() {
        let dir = tempfile::TempDir::new().unwrap();
        let cfg = crate::config::Config {
            db_path: dir.path().join("sp4.db"),
            anthropic_key: None,
            embed_model: String::new(),
        };
        let spinor_cfg = crate::config::SpinorConfig {
            mts_spinor: true,
            ..crate::config::SpinorConfig::default()
        };
        let mut cortex = crate::CerebroCortex::new(cfg)
            .await
            .unwrap()
            .with_spinor_config(spinor_cfg);
        cortex.l5_config.enabled = true;

        let mts_path = dir.path().join("robot.mts.json");
        let mut series_a: Vec<f32> = (0..20).map(|t| ((t as f32) * 0.25).sin() * 0.4).collect();
        let mut series_b: Vec<f32> = (0..20).map(|t| ((t as f32) * 0.35).cos() * 0.4).collect();
        // Inject sharp cross-channel shock at tail
        for t in 20..26 {
            series_a.push(((t as f32) * 1.7).sin() * 14.0 - 9.0);
            series_b.push(((t as f32) * 2.1).cos() * -14.0 + 11.0);
        }
        let payload = serde_json::json!({
            "node_id": "unit-robot-sp4",
            "channels": {
                "cpu_load": series_a,
                "mujoco_torso_pitch": series_b,
            }
        });
        std::fs::write(&mts_path, payload.to_string()).unwrap();

        let scope = VisibilityScope::global();
        let rep = ingest_file(&cortex, &mts_path, vec![], scope.clone())
            .await
            .unwrap();
        assert_eq!(rep.memories_imported, 1, "errors: {:?}", rep.errors);
        let mid = crate::types::MemoryId(rep.memory_ids[0].clone());
        let stored = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_memory(&mid, &scope)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.metadata["soma_engine"], "mts_spinor_v1");
        assert!(
            stored.metadata["soma_z_glial"].as_f64().unwrap_or(0.0) > 3.0,
            "expected shock z_glial > 3.0, got {:?}",
            stored.metadata
        );
    }
}
