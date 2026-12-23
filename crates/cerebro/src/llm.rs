//! Unified pure-Rust LLM text-generation client for `DreamEngine` (`D6`, `H-07`).
//!
//! Primary providers (`D6`):
//! 1. **Google Gemini (`v1beta` SSE):** `:streamGenerateContent?alt=sse` with
//!    `180s` idle between-chunk timeout, `900s` total ceiling, `part["thought"] == true`
//!    filtering, and `x-goog-api-key` header (never putting API keys in logged URLs).
//! 2. **OpenAI-compatible / `ApexRouter`:** `POST {base_url}/chat/completions`
//!    (e.g. `http://127.0.0.1:8888/v1`).
//! 3. **Anthropic Messages API:** optional cloud fallback.
//! 4. **Ollama (`/api/generate`):** optional local/LAN fallback.

use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};

const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const DEFAULT_GEMINI_MODEL: &str = "gemini-2.5-flash";
const DEFAULT_OPENAI_MODEL: &str = "gemini-2.5-flash";
const DEFAULT_ANTHROPIC_MODEL: &str = "claude-haiku-4-5-20251001";
const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434";
const DEFAULT_OLLAMA_MODEL: &str = "llama3.2";

/// Between-chunk idle timeout for Gemini reasoning streams (`D6`).
const GEMINI_IDLE_CHUNK_TIMEOUT: Duration = Duration::from_secs(180);
/// Hard wall-clock ceiling for a single Gemini streaming call (`D6`).
const GEMINI_TOTAL_CEILING: Duration = Duration::from_secs(900);
/// Output token ceiling for Gemini `v1beta` (`thought` + visible JSON combined on `"thinking": true` models).
const GEMINI_MAX_OUTPUT_TOKENS: u32 = 16_384;
/// Output token ceiling for OpenAI-compatible and Anthropic completions.
const STANDARD_MAX_OUTPUT_TOKENS: u32 = 4_096;
/// Standard connect timeout across all HTTP LLM calls (`H-07`).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Request timeout for non-streaming OpenAI / Anthropic / Ollama calls (`H-07`).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmProvider {
    Gemini {
        base_url: String,
        api_key: String,
        model: String,
    },
    OpenAiCompat {
        base_url: String,
        api_key: Option<String>,
        model: String,
    },
    Anthropic {
        api_key: String,
        model: String,
    },
    Ollama {
        base_url: String,
        model: String,
    },
    Disabled,
}

impl LlmProvider {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Gemini { .. } => "gemini",
            Self::OpenAiCompat { .. } => "openai_compat",
            Self::Anthropic { .. } => "anthropic",
            Self::Ollama { .. } => "ollama",
            Self::Disabled => "disabled",
        }
    }

    pub fn is_configured(&self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

#[derive(Debug, Default, Clone)]
pub struct LlmEnvInputs {
    pub provider_hint: Option<String>,
    pub gemini_key: Option<String>,
    pub gemini_model: Option<String>,
    pub gemini_base_url: Option<String>,
    pub openai_base_url: Option<String>,
    pub openai_key: Option<String>,
    pub openai_model: Option<String>,
    pub anthropic_key: Option<String>,
    pub anthropic_model: Option<String>,
    pub ollama_url: Option<String>,
    pub ollama_model: Option<String>,
}

fn clean_opt(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn env_nonempty(name: &str) -> Option<String> {
    clean_opt(std::env::var(name).ok())
}

/// Pure provider resolution — unit-tested without mutating process env vars.
pub fn resolve_provider(inputs: LlmEnvInputs) -> LlmProvider {
    let hint = clean_opt(inputs.provider_hint)
        .unwrap_or_else(|| "auto".to_string())
        .to_ascii_lowercase();

    let gemini_key = clean_opt(inputs.gemini_key);
    let gemini_model =
        clean_opt(inputs.gemini_model).unwrap_or_else(|| DEFAULT_GEMINI_MODEL.to_string());
    let gemini_base_url = clean_opt(inputs.gemini_base_url)
        .unwrap_or_else(|| DEFAULT_GEMINI_BASE_URL.to_string())
        .trim_end_matches('/')
        .to_string();

    let openai_base =
        clean_opt(inputs.openai_base_url).map(|u| u.trim_end_matches('/').to_string());
    let openai_key = clean_opt(inputs.openai_key);
    let openai_model =
        clean_opt(inputs.openai_model).unwrap_or_else(|| DEFAULT_OPENAI_MODEL.to_string());

    let anthropic_key = clean_opt(inputs.anthropic_key);
    let anthropic_model =
        clean_opt(inputs.anthropic_model).unwrap_or_else(|| DEFAULT_ANTHROPIC_MODEL.to_string());

    let ollama_url = clean_opt(inputs.ollama_url)
        .unwrap_or_else(|| DEFAULT_OLLAMA_URL.to_string())
        .trim_end_matches('/')
        .to_string();
    let ollama_model_explicit = clean_opt(inputs.ollama_model);

    match hint.as_str() {
        "off" | "none" | "0" | "false" | "disabled" => LlmProvider::Disabled,
        "gemini" | "google" => match gemini_key {
            Some(api_key) => LlmProvider::Gemini {
                base_url: gemini_base_url,
                api_key,
                model: gemini_model,
            },
            None => LlmProvider::Disabled,
        },
        "openai" | "openai_compat" | "apexrouter" => {
            let base_url = openai_base.unwrap_or_else(|| "http://127.0.0.1:8888/v1".to_string());
            LlmProvider::OpenAiCompat {
                base_url,
                api_key: openai_key,
                model: openai_model,
            }
        }
        "anthropic" | "claude" => match anthropic_key {
            Some(api_key) => LlmProvider::Anthropic {
                api_key,
                model: anthropic_model,
            },
            None => LlmProvider::Disabled,
        },
        "ollama" | "local" => LlmProvider::Ollama {
            base_url: ollama_url,
            model: ollama_model_explicit.unwrap_or_else(|| DEFAULT_OLLAMA_MODEL.to_string()),
        },
        _ => {
            // `auto` priority (`D6`): Gemini -> OpenAI/ApexRouter -> Anthropic -> explicit Ollama.
            if let Some(api_key) = gemini_key {
                LlmProvider::Gemini {
                    base_url: gemini_base_url,
                    api_key,
                    model: gemini_model,
                }
            } else if openai_base.is_some() || openai_key.is_some() {
                LlmProvider::OpenAiCompat {
                    base_url: openai_base
                        .unwrap_or_else(|| "https://api.openai.com/v1".to_string()),
                    api_key: openai_key,
                    model: openai_model,
                }
            } else if let Some(api_key) = anthropic_key {
                LlmProvider::Anthropic {
                    api_key,
                    model: anthropic_model,
                }
            } else if let Some(model) = ollama_model_explicit {
                LlmProvider::Ollama {
                    base_url: ollama_url,
                    model,
                }
            } else {
                LlmProvider::Disabled
            }
        }
    }
}

pub struct LlmClient {
    provider: LlmProvider,
    http: reqwest::Client,
}

impl LlmClient {
    pub fn new(provider: LlmProvider) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { provider, http }
    }

    pub fn from_env_with_anthropic(anthropic_fallback: Option<String>) -> Self {
        let provider = resolve_provider(LlmEnvInputs {
            provider_hint: env_nonempty("CEREBRO_LLM_PROVIDER"),
            gemini_key: env_nonempty("GEMINI_API_KEY").or_else(|| env_nonempty("GOOGLE_API_KEY")),
            gemini_model: env_nonempty("CEREBRO_GEMINI_MODEL")
                .or_else(|| env_nonempty("CEREBRO_LLM_MODEL")),
            gemini_base_url: env_nonempty("CEREBRO_GEMINI_BASE_URL"),
            openai_base_url: env_nonempty("CEREBRO_LLM_BASE_URL")
                .or_else(|| env_nonempty("OPENAI_BASE_URL")),
            openai_key: env_nonempty("CEREBRO_LLM_API_KEY")
                .or_else(|| env_nonempty("OPENAI_API_KEY")),
            openai_model: env_nonempty("CEREBRO_LLM_MODEL"),
            anthropic_key: clean_opt(anthropic_fallback)
                .or_else(|| env_nonempty("ANTHROPIC_API_KEY")),
            anthropic_model: env_nonempty("CEREBRO_ANTHROPIC_MODEL"),
            ollama_url: env_nonempty("CEREBRO_OLLAMA_URL").or_else(|| env_nonempty("OLLAMA_HOST")),
            ollama_model: env_nonempty("CEREBRO_OLLAMA_MODEL"),
        });
        Self::new(provider)
    }

    pub fn is_configured(&self) -> bool {
        self.provider.is_configured()
    }

    pub fn provider_label(&self) -> &'static str {
        self.provider.label()
    }

    pub async fn complete(&self, system: &str, prompt: &str) -> Result<String> {
        match &self.provider {
            LlmProvider::Disabled => Err(anyhow!(
                "no LLM provider configured (set GEMINI_API_KEY, CEREBRO_LLM_BASE_URL, or ANTHROPIC_API_KEY)"
            )),
            LlmProvider::Gemini {
                base_url,
                api_key,
                model,
            } => {
                self.complete_gemini_sse(base_url, api_key, model, system, prompt)
                    .await
            }
            LlmProvider::OpenAiCompat {
                base_url,
                api_key,
                model,
            } => {
                self.complete_openai(base_url, api_key.as_deref(), model, system, prompt)
                    .await
            }
            LlmProvider::Anthropic { api_key, model } => {
                self.complete_anthropic(api_key, model, system, prompt)
                    .await
            }
            LlmProvider::Ollama { base_url, model } => {
                self.complete_ollama(base_url, model, system, prompt).await
            }
        }
    }

    async fn complete_gemini_sse(
        &self,
        base_url: &str,
        api_key: &str,
        model: &str,
        system: &str,
        prompt: &str,
    ) -> Result<String> {
        let url = format!("{base_url}/models/{model}:streamGenerateContent?alt=sse");
        let body = json!({
            "systemInstruction": {
                "parts": [{ "text": system }]
            },
            "contents": [{
                "role": "user",
                "parts": [{ "text": prompt }]
            }],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS
            }
        });

        let stream_fut = async {
            let mut resp = self
                .http
                .post(&url)
                .header("x-goog-api-key", api_key)
                .header("content-type", "application/json")
                .json(&body)
                .send()
                .await
                .with_context(|| format!("Gemini SSE connect failed ({model})"))?;

            let status = resp.status();
            if !status.is_success() {
                let err_text = resp.text().await.unwrap_or_default();
                let msg = serde_json::from_str::<Value>(&err_text)
                    .ok()
                    .and_then(|v| v["error"]["message"].as_str().map(String::from))
                    .unwrap_or_else(|| truncate_err(&err_text));
                return Err(anyhow!("Gemini {status}: {msg}"));
            }

            let mut line_buf = String::new();
            let mut assembled = String::new();

            loop {
                let next_chunk = tokio::time::timeout(GEMINI_IDLE_CHUNK_TIMEOUT, resp.chunk())
                    .await
                    .map_err(|_| {
                        anyhow!(
                            "Gemini SSE stream idle for >{}s",
                            GEMINI_IDLE_CHUNK_TIMEOUT.as_secs()
                        )
                    })?
                    .context("Gemini SSE chunk read error")?;

                match next_chunk {
                    Some(bytes) => {
                        line_buf.push_str(&String::from_utf8_lossy(&bytes));
                        drain_sse_lines(&mut line_buf, false, &mut assembled)?;
                    }
                    None => {
                        drain_sse_lines(&mut line_buf, true, &mut assembled)?;
                        break;
                    }
                }
            }

            let trimmed = assembled.trim().to_string();
            if trimmed.is_empty() {
                return Err(anyhow!("Gemini returned empty non-thought text"));
            }
            Ok(trimmed)
        };

        tokio::time::timeout(GEMINI_TOTAL_CEILING, stream_fut)
            .await
            .map_err(|_| {
                anyhow!(
                    "Gemini SSE stream exceeded {}s ceiling",
                    GEMINI_TOTAL_CEILING.as_secs()
                )
            })?
    }

    async fn complete_openai(
        &self,
        base_url: &str,
        api_key: Option<&str>,
        model: &str,
        system: &str,
        prompt: &str,
    ) -> Result<String> {
        let url = format!("{base_url}/chat/completions");
        let body = json!({
            "model": model,
            "max_tokens": STANDARD_MAX_OUTPUT_TOKENS,
            "temperature": 0.3,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": prompt }
            ]
        });
        let mut req = self
            .http
            .post(&url)
            .timeout(REQUEST_TIMEOUT)
            .header("content-type", "application/json")
            .json(&body);
        if let Some(k) = api_key {
            req = req.bearer_auth(k);
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;
        let status = resp.status();
        let data: Value = resp
            .json()
            .await
            .context("OpenAI-compat response not JSON")?;
        if !status.is_success() {
            let msg = data["error"]["message"]
                .as_str()
                .or_else(|| data["error"].as_str())
                .unwrap_or("API error");
            return Err(anyhow!("OpenAI-compat {status}: {msg}"));
        }
        let text = data["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow!("OpenAI-compat: missing choices[0].message.content"))?
            .trim()
            .to_string();
        if text.is_empty() {
            return Err(anyhow!("OpenAI-compat returned empty completion"));
        }
        Ok(text)
    }

    async fn complete_anthropic(
        &self,
        api_key: &str,
        model: &str,
        system: &str,
        prompt: &str,
    ) -> Result<String> {
        let body = json!({
            "model": model,
            "max_tokens": STANDARD_MAX_OUTPUT_TOKENS,
            "system": system,
            "messages": [{ "role": "user", "content": prompt }]
        });
        let resp = self
            .http
            .post("https://api.anthropic.com/v1/messages")
            .timeout(REQUEST_TIMEOUT)
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await
            .context("POST anthropic messages")?;
        let status = resp.status();
        let data: Value = resp.json().await.context("Anthropic response not JSON")?;
        if !status.is_success() {
            let msg = data["error"]["message"].as_str().unwrap_or("API error");
            return Err(anyhow!("Anthropic {status}: {msg}"));
        }
        let text = data["content"]
            .as_array()
            .and_then(|arr| {
                arr.iter()
                    .find(|b| b["type"].as_str() == Some("text"))
                    .and_then(|b| b["text"].as_str())
            })
            .or_else(|| data["content"][0]["text"].as_str())
            .ok_or_else(|| anyhow!("unexpected Anthropic response shape"))?
            .trim()
            .to_string();
        if text.is_empty() {
            return Err(anyhow!("Anthropic returned empty completion"));
        }
        Ok(text)
    }

    async fn complete_ollama(
        &self,
        base_url: &str,
        model: &str,
        system: &str,
        prompt: &str,
    ) -> Result<String> {
        let url = format!("{base_url}/api/generate");
        let body = json!({
            "model": model,
            "system": system,
            "prompt": prompt,
            "stream": false
        });
        let resp = self
            .http
            .post(&url)
            .timeout(REQUEST_TIMEOUT)
            .json(&body)
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;
        let status = resp.status();
        let data: Value = resp.json().await.context("Ollama response not JSON")?;
        if !status.is_success() {
            let msg = data["error"].as_str().unwrap_or("Ollama error");
            return Err(anyhow!("Ollama {status}: {msg}"));
        }
        let text = data["response"]
            .as_str()
            .ok_or_else(|| anyhow!("Ollama: missing 'response' field"))?
            .trim()
            .to_string();
        if text.is_empty() {
            return Err(anyhow!("Ollama returned empty completion"));
        }
        Ok(text)
    }
}

fn truncate_err(s: &str) -> String {
    s.chars().take(200).collect()
}

/// Drain complete `\n`-terminated SSE lines (or the final EOF remainder when `flush_eof == true`),
/// appending non-thought Gemini text fragments to `out`.
pub(crate) fn drain_sse_lines(buf: &mut String, flush_eof: bool, out: &mut String) -> Result<()> {
    while let Some(nl) = buf.find('\n') {
        let line = buf[..nl].trim().to_string();
        buf.drain(..=nl);
        if let Some(fragment) = parse_gemini_sse_data_line(&line)? {
            out.push_str(&fragment);
        }
    }
    if flush_eof {
        let tail = buf.trim().to_string();
        buf.clear();
        if !tail.is_empty() {
            if let Some(fragment) = parse_gemini_sse_data_line(&tail)? {
                out.push_str(&fragment);
            }
        }
    }
    Ok(())
}

/// Parse one SSE line (`data: {...}`), filtering out `part["thought"] == true` reasoning parts (`D6`).
pub fn parse_gemini_sse_data_line(line: &str) -> Result<Option<String>> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return Ok(None);
    }
    let Some(payload) = trimmed.strip_prefix("data:").map(str::trim) else {
        return Ok(None);
    };
    if payload.is_empty() || payload == "[DONE]" {
        return Ok(None);
    }
    let val: Value = serde_json::from_str(payload)
        .with_context(|| format!("invalid Gemini SSE JSON frame: {}", truncate_err(payload)))?;
    if let Some(err_msg) = val["error"]["message"].as_str() {
        return Err(anyhow!("Gemini stream error: {err_msg}"));
    }
    Ok(Some(extract_gemini_non_thought_text(&val)))
}

/// Extract concatenated text from `candidates[0].content.parts`, skipping `thought: true` parts.
pub fn extract_gemini_non_thought_text(val: &Value) -> String {
    let mut out = String::new();
    if let Some(parts) = val["candidates"][0]["content"]["parts"].as_array() {
        for part in parts {
            if part["thought"].as_bool() == Some(true) {
                continue;
            }
            if let Some(t) = part["text"].as_str() {
                out.push_str(t);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_resolution_prioritizes_gemini_then_openai_then_anthropic_and_ignores_empty_keys() {
        // Empty whitespace keys must NOT activate a provider (`C-05` / `D6`).
        let empty = resolve_provider(LlmEnvInputs {
            gemini_key: Some("   ".into()),
            anthropic_key: Some("".into()),
            ..Default::default()
        });
        assert_eq!(empty, LlmProvider::Disabled);

        // Both Gemini and Anthropic set -> Gemini wins (`D6`).
        let gem = resolve_provider(LlmEnvInputs {
            gemini_key: Some("gem-key".into()),
            anthropic_key: Some("ant-key".into()),
            ..Default::default()
        });
        assert!(matches!(gem, LlmProvider::Gemini { .. }));

        // ApexRouter keyless local base URL -> OpenAiCompat.
        let apex = resolve_provider(LlmEnvInputs {
            openai_base_url: Some("http://127.0.0.1:8888/v1/".into()),
            ..Default::default()
        });
        assert_eq!(
            apex,
            LlmProvider::OpenAiCompat {
                base_url: "http://127.0.0.1:8888/v1".into(),
                api_key: None,
                model: DEFAULT_OPENAI_MODEL.into(),
            }
        );

        // Explicit hint overrides auto priority.
        let forced_ant = resolve_provider(LlmEnvInputs {
            provider_hint: Some("anthropic".into()),
            gemini_key: Some("gem-key".into()),
            anthropic_key: Some("ant-key".into()),
            ..Default::default()
        });
        assert!(matches!(forced_ant, LlmProvider::Anthropic { .. }));
    }

    #[test]
    fn gemini_sse_parser_filters_thought_parts_and_reassembles_split_tcp_chunks() {
        let frame1 = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"thought\":true,\"text\":\"internal chain of thought\"},{\"text\":\"{\\\"content\\\": \"}]}}]}\n";
        let frame2 = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"\\\"distilled skill\\\"}\"}]}}]}\n\n";
        let combined = format!("{frame1}{frame2}");

        // Feed 7 bytes at a time to exercise mid-line TCP chunk boundaries.
        let mut buf = String::new();
        let mut out = String::new();
        for chunk in combined.as_bytes().chunks(7) {
            buf.push_str(&String::from_utf8_lossy(chunk));
            drain_sse_lines(&mut buf, false, &mut out).unwrap();
        }
        drain_sse_lines(&mut buf, true, &mut out).unwrap();

        assert_eq!(out, "{\"content\": \"distilled skill\"}");
        assert!(!out.contains("internal chain of thought"));
    }
}
