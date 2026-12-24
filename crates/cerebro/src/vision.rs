//! Tiered VLM client for the `describe_image` Tier-7 tool.
//!
//! One tool, two transports, three deployment tiers (André's steer so a node
//! with no local compute still gets eyes):
//!
//! | Tier | Hardware                  | Transport            |
//! |------|---------------------------|----------------------|
//! | a    | tiny VLM on the Pi        | Ollama @ localhost   |
//! | b    | the laptop over LAN       | Ollama @ a LAN URL   ← same transport as (a) |
//! | c    | external VLM API          | Anthropic (haiku)    |
//!
//! Tiers (a) and (b) are the **same** Ollama transport — point
//! `CEREBRO_VISION_URL` at a different node and the cluster's vision backend
//! hot-swaps with no code change, mirroring how inference backends move.
//!
//! Backend is selected by `CEREBRO_VISION_BACKEND` (`auto`|`ollama`|`anthropic`|
//! `off`). `auto` (default) prefers a reachable Ollama, falls back to Anthropic
//! when `ANTHROPIC_API_KEY` is set, else returns an honest "no backend" error.

use std::path::Path;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use base64::Engine;
use serde_json::json;

/// Default Ollama endpoint — covers Pi-local **and** a LAN vision node (just
/// change the URL).
const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434";
/// Default Ollama vision model — moondream is tiny (~1.6B) and Pi-friendly.
const DEFAULT_OLLAMA_MODEL: &str = "moondream";
/// Default Gemini vision model (`D6`).
const DEFAULT_GEMINI_VISION_MODEL: &str = "gemini-2.5-flash";
const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// Cheapest Anthropic vision-capable model for captioning.
const ANTHROPIC_VISION_MODEL: &str = "claude-haiku-4-5";
/// Captioning instruction used when the caller passes none.
const DEFAULT_PROMPT: &str = "Describe this image in detail for a searchable memory. \
    Note any visible text, objects, people, and the overall scene.";

/// Which transport `describe` uses (`D6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionBackend {
    /// Prefer reachable Ollama -> Gemini -> OpenAI/ApexRouter -> Anthropic.
    Auto,
    /// Local or LAN Ollama only.
    Ollama,
    /// Google Gemini `v1beta` VLM.
    Gemini,
    /// OpenAI-compatible / `ApexRouter` VLM.
    OpenAi,
    /// External Anthropic VLM only.
    Anthropic,
    /// Vision disabled — `describe` returns an error.
    Off,
}

impl VisionBackend {
    fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "ollama" | "lan" | "local" => Self::Ollama,
            "gemini" | "google" => Self::Gemini,
            "openai" | "openai_compat" | "apexrouter" => Self::OpenAi,
            "anthropic" | "api" | "external" | "claude" => Self::Anthropic,
            "off" | "none" | "0" | "false" | "disabled" => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// Resolved vision configuration, read once per `describe_image` call.
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub backend: VisionBackend,
    pub ollama_url: String,
    pub ollama_model: String,
    pub gemini_key: Option<String>,
    pub gemini_model: String,
    pub gemini_base_url: String,
    pub openai_base_url: Option<String>,
    pub openai_key: Option<String>,
    pub openai_model: String,
    pub anthropic_key: Option<String>,
    pub anthropic_model: String,
}

fn env_trimmed(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

impl VisionConfig {
    /// Read backend selection + endpoints from the environment (`D6`).
    pub fn from_env() -> Self {
        let backend = env_trimmed("CEREBRO_VISION_BACKEND")
            .map(|s| VisionBackend::parse(&s))
            .unwrap_or(VisionBackend::Auto);
        let ollama_url =
            env_trimmed("CEREBRO_VISION_URL").unwrap_or_else(|| DEFAULT_OLLAMA_URL.to_string());
        let ollama_model =
            env_trimmed("CEREBRO_VISION_MODEL").unwrap_or_else(|| DEFAULT_OLLAMA_MODEL.to_string());
        let gemini_key = env_trimmed("GEMINI_API_KEY").or_else(|| env_trimmed("GOOGLE_API_KEY"));
        let gemini_model = env_trimmed("CEREBRO_GEMINI_VISION_MODEL")
            .or_else(|| env_trimmed("CEREBRO_GEMINI_MODEL"))
            .unwrap_or_else(|| DEFAULT_GEMINI_VISION_MODEL.to_string());
        let gemini_base_url = env_trimmed("CEREBRO_GEMINI_BASE_URL")
            .unwrap_or_else(|| DEFAULT_GEMINI_BASE_URL.to_string())
            .trim_end_matches('/')
            .to_string();
        let openai_base_url = env_trimmed("CEREBRO_VISION_OPENAI_URL")
            .or_else(|| env_trimmed("CEREBRO_LLM_BASE_URL"))
            .map(|u| u.trim_end_matches('/').to_string());
        let openai_key =
            env_trimmed("CEREBRO_LLM_API_KEY").or_else(|| env_trimmed("OPENAI_API_KEY"));
        let openai_model = env_trimmed("CEREBRO_VISION_OPENAI_MODEL")
            .or_else(|| env_trimmed("CEREBRO_LLM_MODEL"))
            .unwrap_or_else(|| DEFAULT_GEMINI_VISION_MODEL.to_string());
        let anthropic_key = env_trimmed("ANTHROPIC_API_KEY");
        Self {
            backend,
            ollama_url: ollama_url.trim_end_matches('/').to_string(),
            ollama_model,
            gemini_key,
            gemini_model,
            gemini_base_url,
            openai_base_url,
            openai_key,
            openai_model,
            anthropic_key,
            anthropic_model: ANTHROPIC_VISION_MODEL.to_string(),
        }
    }
}

/// An image ready to send to a VLM: base64 payload + its media type.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub b64: String,
    pub media_type: String,
}

impl PreparedImage {
    /// Decode the prepared base64 back to raw image bytes (for CLIP embedding).
    pub fn decoded(&self) -> Result<Vec<u8>> {
        base64::engine::general_purpose::STANDARD
            .decode(self.b64.trim())
            .map_err(|e| anyhow!("decode image b64: {e}"))
    }
}

/// Maximum image size read from disk or decoded from base64 (20 MiB, `H-10`).
pub const MAX_IMAGE_BYTES: u64 = 20 * 1024 * 1024;

/// Canonicalize `path`, reject virtual/device filesystems (`/proc`, `/sys`, `/dev`),
/// verify the target is a regular file within `max_bytes`, and read bounded bytes (`H-10`).
pub(crate) fn read_bounded_regular_file(
    path: &Path,
    max_bytes: u64,
) -> Result<(std::path::PathBuf, Vec<u8>)> {
    use std::io::Read;

    let canon = std::fs::canonicalize(path)
        .with_context(|| format!("file not found or inaccessible: {}", path.display()))?;
    for forbidden in ["/proc", "/sys", "/dev"] {
        if canon == Path::new(forbidden) || canon.starts_with(format!("{forbidden}/")) {
            return Err(anyhow!(
                "refusing to read virtual or device path: {}",
                canon.display()
            ));
        }
    }

    let meta = std::fs::metadata(&canon)
        .with_context(|| format!("stat failed for {}", canon.display()))?;
    if !meta.is_file() {
        return Err(anyhow!("not a regular file: {}", canon.display()));
    }
    if meta.len() > max_bytes {
        return Err(anyhow!(
            "file {} ({} bytes) exceeds {} MiB limit",
            canon.display(),
            meta.len(),
            max_bytes / (1024 * 1024)
        ));
    }

    let file =
        std::fs::File::open(&canon).with_context(|| format!("opening {}", canon.display()))?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(max_bytes as usize));
    file.take(max_bytes + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading {}", canon.display()))?;
    if bytes.len() as u64 > max_bytes {
        return Err(anyhow!(
            "file {} grew past {} MiB limit while reading",
            canon.display(),
            max_bytes / (1024 * 1024)
        ));
    }
    Ok((canon, bytes))
}

/// Read an image off disk, sniff its media type, and base64-encode it.
pub fn prepare_from_path(path: &str) -> Result<PreparedImage> {
    let p = Path::new(path);
    let (_, bytes) = read_bounded_regular_file(p, MAX_IMAGE_BYTES)?;
    if bytes.is_empty() {
        return Err(anyhow!("image {path} is empty"));
    }
    let media_type = detect_media_type(&bytes, p);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(PreparedImage { b64, media_type })
}

/// Accept caller-supplied base64 (validating it decodes) with an optional
/// media-type hint; sniff the type from the bytes when none is given.
pub fn prepare_from_b64(b64: &str, media_type: Option<&str>) -> Result<PreparedImage> {
    let trimmed = b64.trim();
    let max_b64_len = (MAX_IMAGE_BYTES as usize) * 4 / 3 + 64;
    if trimmed.len() > max_b64_len {
        return Err(anyhow!(
            "base64 image exceeds {} MiB limit",
            MAX_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(trimmed)
        .context("invalid base64 image data")?;
    if bytes.is_empty() {
        return Err(anyhow!("decoded image is empty"));
    }
    if bytes.len() as u64 > MAX_IMAGE_BYTES {
        return Err(anyhow!(
            "decoded image exceeds {} MiB limit",
            MAX_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let media_type = media_type
        .map(|m| m.to_string())
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| detect_media_type(&bytes, Path::new("")));
    Ok(PreparedImage {
        b64: trimmed.to_string(),
        media_type,
    })
}

/// Detect an image media type from magic bytes, falling back to the file
/// extension, then to `image/png` (which every backend accepts).
fn detect_media_type(bytes: &[u8], path: &Path) -> String {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return "image/jpeg".into();
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        return "image/png".into();
    }
    if bytes.starts_with(b"GIF8") {
        return "image/gif".into();
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "image/webp".into();
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg") | Some("jpeg") => "image/jpeg".into(),
        Some("png") => "image/png".into(),
        Some("gif") => "image/gif".into(),
        Some("webp") => "image/webp".into(),
        _ => "image/png".into(),
    }
}

/// A produced caption plus provenance (which tier/model answered).
#[derive(Debug, Clone)]
pub struct Caption {
    pub text: String,
    pub backend: &'static str,
    pub model: String,
}

/// Describe `image`, routing to the configured backend. `prompt` overrides the
/// default captioning instruction when non-empty.
pub async fn describe(
    cfg: &VisionConfig,
    image: &PreparedImage,
    prompt: Option<&str>,
) -> Result<Caption> {
    let prompt = prompt
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .unwrap_or(DEFAULT_PROMPT);

    match cfg.backend {
        VisionBackend::Off => Err(anyhow!(
            "vision backend disabled (CEREBRO_VISION_BACKEND=off)"
        )),
        VisionBackend::Ollama => describe_ollama(cfg, image, prompt).await,
        VisionBackend::Gemini => describe_gemini(cfg, image, prompt).await,
        VisionBackend::OpenAi => describe_openai(cfg, image, prompt).await,
        VisionBackend::Anthropic => describe_anthropic(cfg, image, prompt).await,
        VisionBackend::Auto => match describe_ollama(cfg, image, prompt).await {
            Ok(c) => Ok(c),
            Err(ollama_err) => {
                if cfg.gemini_key.is_some() {
                    return describe_gemini(cfg, image, prompt)
                        .await
                        .map_err(|gem_err| {
                            anyhow!(
                            "vision auto: ollama failed ({ollama_err}); gemini failed ({gem_err})"
                        )
                        });
                }
                if cfg.openai_base_url.is_some() || cfg.openai_key.is_some() {
                    return describe_openai(cfg, image, prompt).await.map_err(|oai_err| {
                        anyhow!(
                            "vision auto: ollama failed ({ollama_err}); openai-compat failed ({oai_err})"
                        )
                    });
                }
                if cfg.anthropic_key.is_some() {
                    return describe_anthropic(cfg, image, prompt).await.map_err(|api_err| {
                        anyhow!(
                            "vision auto: ollama failed ({ollama_err}); anthropic failed ({api_err})"
                        )
                    });
                }
                Err(anyhow!(
                    "vision auto: ollama unreachable ({ollama_err}) and no GEMINI_API_KEY, \
                     CEREBRO_VISION_OPENAI_URL, or ANTHROPIC_API_KEY configured"
                ))
            }
        },
    }
}

/// Google Gemini `v1beta` `:streamGenerateContent?alt=sse` VLM captioning (`D6`).
async fn describe_gemini(
    cfg: &VisionConfig,
    image: &PreparedImage,
    prompt: &str,
) -> Result<Caption> {
    let key = cfg
        .gemini_key
        .as_deref()
        .ok_or_else(|| anyhow!("gemini vision: GEMINI_API_KEY not set"))?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .build()?;
    let url = format!(
        "{}/models/{}:streamGenerateContent?alt=sse",
        cfg.gemini_base_url, cfg.gemini_model
    );
    let body = json!({
        "contents": [{
            "role": "user",
            "parts": [
                {
                    "inline_data": {
                        "mime_type": image.media_type,
                        "data": image.b64
                    }
                },
                { "text": prompt }
            ]
        }],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 8192
        }
    });

    let stream_fut = async {
        let mut resp = client
            .post(&url)
            .header("x-goog-api-key", key)
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await
            .context("POST gemini vision SSE")?;
        let status = resp.status();
        if !status.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            return Err(anyhow!("gemini vision {status}: {txt}"));
        }
        let mut line_buf = String::new();
        let mut assembled = String::new();
        loop {
            let next_chunk = tokio::time::timeout(Duration::from_secs(180), resp.chunk())
                .await
                .map_err(|_| anyhow!("gemini vision SSE idle >180s"))?
                .context("gemini vision SSE read error")?;
            match next_chunk {
                Some(bytes) => {
                    line_buf.push_str(&String::from_utf8_lossy(&bytes));
                    crate::llm::drain_sse_lines(&mut line_buf, false, &mut assembled)?;
                }
                None => {
                    crate::llm::drain_sse_lines(&mut line_buf, true, &mut assembled)?;
                    break;
                }
            }
        }
        let text = assembled.trim().to_string();
        if text.is_empty() {
            return Err(anyhow!("gemini vision returned an empty caption"));
        }
        Ok(Caption {
            text,
            backend: "gemini",
            model: cfg.gemini_model.clone(),
        })
    };

    tokio::time::timeout(Duration::from_secs(900), stream_fut)
        .await
        .map_err(|_| anyhow!("gemini vision exceeded 900s ceiling"))?
}

/// OpenAI-compatible / `ApexRouter` VLM (`/chat/completions` with `image_url` data URI).
async fn describe_openai(
    cfg: &VisionConfig,
    image: &PreparedImage,
    prompt: &str,
) -> Result<Caption> {
    let base_url = cfg
        .openai_base_url
        .as_deref()
        .unwrap_or("http://127.0.0.1:8888/v1");
    let url = format!("{base_url}/chat/completions");
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(180))
        .build()?;
    let data_uri = format!("data:{};base64,{}", image.media_type, image.b64);
    let body = json!({
        "model": cfg.openai_model,
        "max_tokens": 4096,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": data_uri } },
                { "type": "text", "text": prompt }
            ]
        }]
    });
    let mut req = client.post(&url).json(&body);
    if let Some(ref k) = cfg.openai_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.context("openai vision not JSON")?;
    if !status.is_success() {
        let msg = data["error"]["message"].as_str().unwrap_or("API error");
        return Err(anyhow!("openai vision {status}: {msg}"));
    }
    let text = data["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| anyhow!("openai vision: missing message content"))?
        .trim()
        .to_string();
    if text.is_empty() {
        return Err(anyhow!("openai vision returned an empty caption"));
    }
    Ok(Caption {
        text,
        backend: "openai_compat",
        model: cfg.openai_model.clone(),
    })
}

/// Tier (a)/(b): an Ollama vision model over `/api/generate`.
async fn describe_ollama(
    cfg: &VisionConfig,
    image: &PreparedImage,
    prompt: &str,
) -> Result<Caption> {
    // Short connect timeout so `auto` fails fast to the Anthropic fallback when
    // no Ollama is running; generous overall timeout for slow Pi inference.
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(120))
        .build()?;
    let url = format!("{}/api/generate", cfg.ollama_url);
    let body = json!({
        "model": cfg.ollama_model,
        "prompt": prompt,
        "images": [image.b64],
        "stream": false,
    });
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("POST {url}"))?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.context("ollama response not JSON")?;
    if !status.is_success() {
        let msg = data["error"].as_str().unwrap_or("unknown error");
        return Err(anyhow!("ollama {status}: {msg}"));
    }
    let text = data["response"]
        .as_str()
        .ok_or_else(|| anyhow!("ollama: no 'response' field in {data}"))?
        .trim()
        .to_string();
    if text.is_empty() {
        return Err(anyhow!("ollama returned an empty caption"));
    }
    Ok(Caption {
        text,
        backend: "ollama",
        model: cfg.ollama_model.clone(),
    })
}

/// Tier (c): the Anthropic Messages API with a base64 image content block.
async fn describe_anthropic(
    cfg: &VisionConfig,
    image: &PreparedImage,
    prompt: &str,
) -> Result<Caption> {
    let key = cfg
        .anthropic_key
        .as_deref()
        .ok_or_else(|| anyhow!("anthropic vision: ANTHROPIC_API_KEY not set"))?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()?;
    let body = json!({
        "model": cfg.anthropic_model,
        "max_tokens": 4096,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64",
                    "media_type": image.media_type,
                    "data": image.b64,
                }},
                {"type": "text", "text": prompt},
            ],
        }],
    });
    let resp = client
        .post("https://api.anthropic.com/v1/messages")
        .header("x-api-key", key)
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .json(&body)
        .send()
        .await
        .context("POST anthropic messages")?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.context("anthropic response not JSON")?;
    if !status.is_success() {
        let msg = data["error"]["message"].as_str().unwrap_or("unknown error");
        return Err(anyhow!("anthropic {status}: {msg}"));
    }
    let text = data["content"][0]["text"]
        .as_str()
        .ok_or_else(|| anyhow!("anthropic: unexpected response: {data}"))?
        .trim()
        .to_string();
    if text.is_empty() {
        return Err(anyhow!("anthropic returned an empty caption"));
    }
    Ok(Caption {
        text,
        backend: "anthropic",
        model: cfg.anthropic_model.clone(),
    })
}

/// Visual embedding target space selector (`CEREBRO_VISION_MODE`, Slice `I4` & `P1`, `D18`/`D19`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionEmbedMode {
    /// Prefer `384d` `VL-JEPA` when `vl-jepa-bge384-v1` is installed locally; else `512d` `CLIP`.
    Auto,
    /// Require `384d` `VL-JEPA` direct BGE semantic space projection.
    VlJepa,
    /// Platonic `1536d` independent unit-RMS `[CLS ; mean_patch]` space (`arXiv:2610.39302` Table 12).
    Platonic,
    /// Classic `512d` OpenAI CLIP dual-tower space.
    Clip,
}

impl VisionEmbedMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "vl_jepa" | "vljepa" | "vl-jepa" | "bge384" => Self::VlJepa,
            "platonic" | "cls_mean" | "cls_plus_mean" | "1536" => Self::Platonic,
            "clip" | "clip512" => Self::Clip,
            _ => Self::Auto,
        }
    }

    pub fn from_env() -> Self {
        env_trimmed("CEREBRO_VISION_MODE")
            .map(|s| Self::parse(&s))
            .unwrap_or(Self::Auto)
    }
}

// ── CLIP & `384d` `VL-JEPA` visual embeddings (`search_vision` & `index_image`) ─
// Pure-Rust `cerebro_infer::ClipVitB32Encoder` + optional `VlJepaPredictor` (`D18`).

#[cfg(feature = "embeddings")]
static CLIP_ENCODER: tokio::sync::OnceCell<Option<cerebro_infer::ClipVitB32Encoder>> =
    tokio::sync::OnceCell::const_new();

#[cfg(feature = "embeddings")]
static VL_JEPA_PREDICTOR: tokio::sync::OnceCell<Option<cerebro_infer::VlJepaPredictor>> =
    tokio::sync::OnceCell::const_new();

#[cfg(feature = "embeddings")]
async fn vl_jepa_predictor() -> Option<cerebro_infer::VlJepaPredictor> {
    VL_JEPA_PREDICTOR
        .get_or_init(|| async {
            match crate::infer_hub::load_optional_vl_jepa_predictor().await {
                Ok(Some(pred)) => {
                    tracing::info!(
                        "cerebro-infer VL-JEPA loaded (384d BGE target space, simd={:?})",
                        cerebro_infer::active_simd_backend()
                    );
                    Some(pred)
                }
                Ok(None) => None,
                Err(e) => {
                    tracing::warn!(
                        "cerebro-infer VL-JEPA load failed ({e}) — falling back to CLIP"
                    );
                    None
                }
            }
        })
        .await
        .clone()
}

#[cfg(feature = "embeddings")]
async fn clip_encoder() -> Option<cerebro_infer::ClipVitB32Encoder> {
    CLIP_ENCODER
        .get_or_init(|| async {
            match crate::infer_hub::load_clip_vit_b32_encoder().await {
                Ok(enc) => {
                    tracing::info!(
                        "cerebro-infer CLIP dual-tower loaded (clip-vit-base-patch32, 512-dim, simd={:?})",
                        cerebro_infer::active_simd_backend()
                    );
                    Some(enc)
                }
                Err(e) => {
                    tracing::warn!(
                        "cerebro-infer CLIP load failed ({e}) — visual recall degrades to caption/FTS"
                    );
                    None
                }
            }
        })
        .await
        .clone()
}

/// Embed raw image bytes into the CLIP image space (512-dim). `Err` if the tower
/// can't load (offline / uncached / `--no-default-features`) — caller decides the fallback.
pub async fn clip_embed_image(bytes: Vec<u8>) -> Result<Vec<f32>> {
    #[cfg(feature = "embeddings")]
    {
        let model = clip_encoder()
            .await
            .ok_or_else(|| anyhow!("CLIP image tower unavailable"))?;
        tokio::task::spawn_blocking(move || model.encode_image(&bytes).map_err(anyhow::Error::from))
            .await?
    }
    #[cfg(not(feature = "embeddings"))]
    {
        let _ = bytes;
        Err(anyhow!("compiled without `embeddings` feature"))
    }
}

/// Embed raw image bytes into BOTH the `512d` CLIP vector AND `[50 * 768]` pre-pool
/// spatial patch tokens for `I4` `VL-JEPA`.
pub async fn clip_embed_image_with_patches(bytes: Vec<u8>) -> Result<(Vec<f32>, Vec<f32>)> {
    #[cfg(feature = "embeddings")]
    {
        let model = clip_encoder()
            .await
            .ok_or_else(|| anyhow!("CLIP image tower unavailable"))?;
        tokio::task::spawn_blocking(move || {
            model
                .encode_image_with_patches(&bytes)
                .map_err(anyhow::Error::from)
        })
        .await?
    }
    #[cfg(not(feature = "embeddings"))]
    {
        let _ = bytes;
        Err(anyhow!("compiled without `embeddings` feature"))
    }
}

/// Embed raw image bytes into the full `PlatonicVisionFeatures` bundle (`512d`, `1536d` `[CLS ; mean_patch]`,
/// and `[50 * 768]` patches, `Slice P1`).
#[cfg(feature = "embeddings")]
pub async fn clip_embed_platonic_features(
    bytes: Vec<u8>,
) -> Result<cerebro_infer::PlatonicVisionFeatures> {
    let model = clip_encoder()
        .await
        .ok_or_else(|| anyhow!("CLIP image tower unavailable"))?;
    tokio::task::spawn_blocking(move || {
        model
            .encode_image_platonic_features(&bytes)
            .map_err(anyhow::Error::from)
    })
    .await?
}

/// Embed a multi-frame video/screen burst (up to `8` evenly-spaced frames) into nuisance-canceled
/// `PlatonicVisionFeatures` (`arXiv:2610.39302` Theorem 3 & Table 11, `Slice P1`).
#[cfg(feature = "embeddings")]
pub async fn clip_embed_frame_burst(
    frames: Vec<Vec<u8>>,
) -> Result<cerebro_infer::PlatonicVisionFeatures> {
    let model = clip_encoder()
        .await
        .ok_or_else(|| anyhow!("CLIP image tower unavailable"))?;
    tokio::task::spawn_blocking(move || {
        let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        model.encode_frame_burst(&refs).map_err(anyhow::Error::from)
    })
    .await?
}

/// Embed raw image bytes according to `CEREBRO_VISION_MODE` (`auto` | `vl_jepa` | `platonic` | `clip`):
/// returns a **`384d` BGE vector** (`vl_jepa`), **`1536d` `[CLS ; mean_patch]` vector** (`platonic`),
/// or **`512d` CLIP vector** (`clip` / `auto` fallback).
pub async fn embed_image_for_memory(bytes: Vec<u8>) -> Result<Vec<f32>> {
    #[cfg(feature = "embeddings")]
    {
        match VisionEmbedMode::from_env() {
            VisionEmbedMode::Clip => clip_embed_image(bytes).await,
            VisionEmbedMode::Platonic => clip_embed_platonic_features(bytes)
                .await
                .map(|f| f.cls_plus_mean_1536),
            VisionEmbedMode::VlJepa => {
                let clip = clip_encoder()
                    .await
                    .ok_or_else(|| anyhow!("CLIP ViT patch stem unavailable for VL-JEPA"))?;
                let vl = vl_jepa_predictor().await.ok_or_else(|| {
                    anyhow!(
                        "VL-JEPA checkpoint not installed (CEREBRO_VISION_MODE=vl_jepa; \
                         place model.safetensors in ~/.cache/cerebro-models/vl-jepa-bge384-v1/)"
                    )
                })?;
                tokio::task::spawn_blocking(move || {
                    vl.encode_image_to_bge384(&clip, &bytes, None)
                        .map(|o| o.embedding)
                        .map_err(anyhow::Error::from)
                })
                .await?
            }
            VisionEmbedMode::Auto => {
                if let Some(vl) = vl_jepa_predictor().await {
                    if let Some(clip) = clip_encoder().await {
                        return tokio::task::spawn_blocking(move || {
                            vl.encode_image_to_bge384(&clip, &bytes, None)
                                .map(|o| o.embedding)
                                .map_err(anyhow::Error::from)
                        })
                        .await?;
                    }
                }
                clip_embed_image(bytes).await
            }
        }
    }
    #[cfg(not(feature = "embeddings"))]
    {
        let _ = bytes;
        Err(anyhow!("compiled without `embeddings` feature"))
    }
}

/// Returns `true` when `384d` `VL-JEPA` is active (`CEREBRO_VISION_MODE=vl_jepa`, or `auto` with loaded checkpoint).
pub async fn is_vl_jepa_active() -> bool {
    #[cfg(feature = "embeddings")]
    {
        match VisionEmbedMode::from_env() {
            VisionEmbedMode::Clip | VisionEmbedMode::Platonic => false,
            VisionEmbedMode::VlJepa => true,
            VisionEmbedMode::Auto => vl_jepa_predictor().await.is_some(),
        }
    }
    #[cfg(not(feature = "embeddings"))]
    {
        false
    }
}

/// Embed a text query into the CLIP text space (512-dim, shared with images).
pub async fn clip_embed_text(text: String) -> Result<Vec<f32>> {
    #[cfg(feature = "embeddings")]
    {
        let model = clip_encoder()
            .await
            .ok_or_else(|| anyhow!("CLIP text tower unavailable"))?;
        tokio::task::spawn_blocking(move || model.encode_text(&text).map_err(anyhow::Error::from))
            .await?
    }
    #[cfg(not(feature = "embeddings"))]
    {
        let _ = text;
        Err(anyhow!("compiled without `embeddings` feature"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_backend_aliases() {
        assert_eq!(VisionBackend::parse("ollama"), VisionBackend::Ollama);
        assert_eq!(VisionBackend::parse("LAN"), VisionBackend::Ollama);
        assert_eq!(VisionBackend::parse("gemini"), VisionBackend::Gemini);
        assert_eq!(VisionBackend::parse("GOOGLE"), VisionBackend::Gemini);
        assert_eq!(VisionBackend::parse("apexrouter"), VisionBackend::OpenAi);
        assert_eq!(VisionBackend::parse("openai"), VisionBackend::OpenAi);
        assert_eq!(VisionBackend::parse("anthropic"), VisionBackend::Anthropic);
        assert_eq!(VisionBackend::parse("api"), VisionBackend::Anthropic);
        assert_eq!(VisionBackend::parse("off"), VisionBackend::Off);
        assert_eq!(VisionBackend::parse("disabled"), VisionBackend::Off);
        assert_eq!(VisionBackend::parse("whatever"), VisionBackend::Auto);
        assert_eq!(VisionBackend::parse(""), VisionBackend::Auto);
        assert_eq!(VisionEmbedMode::parse("vl_jepa"), VisionEmbedMode::VlJepa);
        assert_eq!(VisionEmbedMode::parse("VL-JEPA"), VisionEmbedMode::VlJepa);
        assert_eq!(
            VisionEmbedMode::parse("platonic"),
            VisionEmbedMode::Platonic
        );
        assert_eq!(VisionEmbedMode::parse("1536"), VisionEmbedMode::Platonic);
        assert_eq!(VisionEmbedMode::parse("clip"), VisionEmbedMode::Clip);
        assert_eq!(VisionEmbedMode::parse("auto"), VisionEmbedMode::Auto);
    }

    #[test]
    fn detects_media_type_from_magic_bytes() {
        assert_eq!(
            detect_media_type(&[0xFF, 0xD8, 0xFF, 0x00], Path::new("x")),
            "image/jpeg"
        );
        assert_eq!(
            detect_media_type(&[0x89, b'P', b'N', b'G'], Path::new("x")),
            "image/png"
        );
        assert_eq!(detect_media_type(b"GIF89a", Path::new("x")), "image/gif");
        let webp = b"RIFF\x00\x00\x00\x00WEBPVP8 ";
        assert_eq!(detect_media_type(webp, Path::new("x")), "image/webp");
    }

    #[test]
    fn falls_back_to_extension_then_png() {
        // Unknown magic, known extension.
        assert_eq!(
            detect_media_type(&[0, 1, 2, 3], Path::new("a.jpeg")),
            "image/jpeg"
        );
        assert_eq!(
            detect_media_type(&[0, 1, 2, 3], Path::new("a.WEBP")),
            "image/webp"
        );
        // Unknown everything → safe default.
        assert_eq!(
            detect_media_type(&[0, 1, 2, 3], Path::new("a.bin")),
            "image/png"
        );
    }

    #[test]
    fn prepare_from_b64_roundtrips_and_sniffs() {
        // 1x1 PNG (magic bytes intact) → png sniffed from the decoded payload.
        let png = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let b64 = base64::engine::general_purpose::STANDARD.encode(png);
        let img = prepare_from_b64(&b64, None).unwrap();
        assert_eq!(img.media_type, "image/png");
        assert_eq!(img.b64, b64);
        // Explicit media-type hint wins.
        let img = prepare_from_b64(&b64, Some("image/jpeg")).unwrap();
        assert_eq!(img.media_type, "image/jpeg");
    }

    #[test]
    fn prepare_from_b64_rejects_garbage() {
        assert!(prepare_from_b64("not valid base64!!!", None).is_err());
    }

    fn test_cfg(backend: VisionBackend) -> VisionConfig {
        VisionConfig {
            backend,
            ollama_url: DEFAULT_OLLAMA_URL.into(),
            ollama_model: DEFAULT_OLLAMA_MODEL.into(),
            gemini_key: None,
            gemini_model: DEFAULT_GEMINI_VISION_MODEL.into(),
            gemini_base_url: DEFAULT_GEMINI_BASE_URL.into(),
            openai_base_url: None,
            openai_key: None,
            openai_model: DEFAULT_GEMINI_VISION_MODEL.into(),
            anthropic_key: None,
            anthropic_model: ANTHROPIC_VISION_MODEL.into(),
        }
    }

    #[tokio::test]
    async fn describe_off_backend_errors() {
        let cfg = test_cfg(VisionBackend::Off);
        let img = PreparedImage {
            b64: "AAAA".into(),
            media_type: "image/png".into(),
        };
        let err = describe(&cfg, &img, None).await.unwrap_err().to_string();
        assert!(err.contains("disabled"), "got: {err}");
    }

    #[tokio::test]
    async fn describe_anthropic_and_gemini_without_keys_error_honestly() {
        let img = PreparedImage {
            b64: "AAAA".into(),
            media_type: "image/png".into(),
        };
        let err = describe(&test_cfg(VisionBackend::Anthropic), &img, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("ANTHROPIC_API_KEY"), "got: {err}");

        let gerr = describe(&test_cfg(VisionBackend::Gemini), &img, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(gerr.contains("GEMINI_API_KEY"), "got: {gerr}");
    }
}
