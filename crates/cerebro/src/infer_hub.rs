//! Pure-Rust model cache, offline `$HF_HOME` snapshot discovery, and atomic `.q8.safetensors`
//! first-boot packer (`CHARTER.md` `D18`, Slice `I2`, `MSG-019` #5 & `MSG-020` #3).
//!
//! Zero OpenSSL, zero `hf-hub`, zero C++ runtime:
//! 1. Resolves cache root from `CEREBRO_MODEL_DIR` -> `FASTEMBED_CACHE_DIR` -> `~/.cache/cerebro-models`.
//! 2. Checks local `$HF_HOME` / `~/.cache/huggingface/hub` (including `0_CLIPModel/`) and `.fastembed_cache`
//!    snapshots first so airgapped / LAN nodes boot completely offline when weights are present.
//! 3. Fetches any missing `.safetensors` / `tokenizer.json` over HTTPS via `reqwest` (`rustls-tls`)
//!    with atomic `.part` -> `rename` writes, then packs 64-byte-aligned `model.q8.safetensors` once
//!    on `spawn_blocking` and memory-maps it via `MmapWeights`.

#![cfg(feature = "embeddings")]

use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{anyhow, Context, Result};
use cerebro_infer::{
    pack_safetensors_file_to_q8, AudioJepaConfig, AudioJepaEncoder, BertConfig, BgeSmallEncoder,
    ClipBpeTokenizer, ClipConfig, ClipVitB32Encoder, MmapWeights, MtsJepaConfig, MtsJepaEncoder,
    PrecisionMode, VlJepaConfig, VlJepaPredictor, WernickeConfig, WernickeRouter,
    WordPieceTokenizer,
};

const HF_BGE_BASE: &str = "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main";
const HF_CLIP_BASE: &str = "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main";
pub const HF_CEREBRO_MODELS_BASE: &str =
    "https://huggingface.co/buckmazzta/cerebro-models/resolve/main";
pub const ROBOTICS_V1_4_SUBDIR: &str = "robotics-v1.4";
pub const PULVINAR_SLOTS_Q8_FILE: &str = "pulvinar_slots_v1.q8.safetensors";
pub const CEREBELLUM_MF_Q8_FILE: &str = "cerebellum_mf_v1.q8.safetensors";
pub const PURKINJE_WM_Q8_FILE: &str = "purkinje_wm_v1.q8.safetensors";
pub const MTS_SPINOR_V1_2_Q8_FILE: &str = "mts_spinor_v1_2.q8.safetensors";

/// Resolve canonical subfolder inside `buckmazzta/cerebro-models` for official Platonic text tiers.
pub fn resolve_platonic_text_subdir(requested_model: &str) -> Option<&'static str> {
    match requested_model.trim() {
        "cerebro-platonic-text-33m"
        | "buckmazzta/cerebro-models/cerebro-platonic-text-33m"
        | "buckmazzta/cerebro-platonic-text-33m" => Some("cerebro-platonic-text-33m"),
        "cerebro-platonic-text-109m"
        | "buckmazzta/cerebro-models/cerebro-platonic-text-109m"
        | "buckmazzta/cerebro-platonic-text-109m" => Some("cerebro-platonic-text-109m"),
        _ => None,
    }
}

fn auto_fetch_cerebro_models_enabled() -> bool {
    std::env::var("CEREBRO_AUTO_FETCH_MODELS")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Resolve the local model cache root (`CEREBRO_MODEL_DIR` -> `FASTEMBED_CACHE_DIR` -> `~/.cache/cerebro-models`).
pub fn model_cache_root() -> PathBuf {
    for var in ["CEREBRO_MODEL_DIR", "FASTEMBED_CACHE_DIR"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
    }
    dirs_next::cache_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("cerebro-models")
}

/// Load (and if needed, discover/download + atomically Q8-pack) `BAAI/bge-small-en-v1.5`
/// or a local custom/Foundry `BertJepaEncoder` directory (`Slice P1`, `D19`).
pub async fn load_bge_small_encoder(requested_model: &str) -> Result<BgeSmallEncoder> {
    let custom_dir = Path::new(requested_model.trim());
    let cache_named = model_cache_root().join(requested_model.trim());
    let local_foundry_dir = if custom_dir.is_dir()
        && (custom_dir.join("model.q8.safetensors").is_file()
            || custom_dir.join("model.safetensors").is_file())
    {
        Some(custom_dir.to_path_buf())
    } else if requested_model != "BAAI/bge-small-en-v1.5"
        && cache_named.is_dir()
        && (cache_named.join("model.q8.safetensors").is_file()
            || cache_named.join("model.safetensors").is_file())
    {
        Some(cache_named)
    } else {
        None
    };

    if let Some(dir) = local_foundry_dir {
        let precision = PrecisionMode::from_env();
        let q8_cand = dir.join("model.q8.safetensors");
        let raw_cand = dir.join("model.safetensors");
        if precision == PrecisionMode::Q8_0 && !q8_cand.is_file() && raw_cand.is_file() {
            let src = raw_cand.clone();
            let dst = q8_cand.clone();
            tokio::task::spawn_blocking(move || pack_safetensors_file_to_q8(&src, &dst))
                .await
                .context("Foundry BertJepaEncoder Q8 packer join failed")?
                .context("packing Foundry BertJepaEncoder model.q8.safetensors")?;
        }
        return tokio::task::spawn_blocking(move || {
            let enc = BgeSmallEncoder::from_dir_with_matryoshka(
                &dir,
                Some(crate::config::EMBEDDING_DIM),
            )?;
            Ok(enc)
        })
        .await
        .context("Foundry BertJepaEncoder init join failed")?;
    }

    if let Some(plat_subdir) = resolve_platonic_text_subdir(requested_model) {
        let model_dir = model_cache_root().join(plat_subdir);
        let local_candidates = discover_cerebro_models_subdir(&model_dir, plat_subdir);
        if let (Some(q8_src), Some(tok_src)) = (
            find_file_in_dirs(&local_candidates, "model.q8.safetensors"),
            find_file_in_dirs(&local_candidates, "tokenizer.json"),
        ) {
            let snap_dir = q8_src
                .parent()
                .filter(|p| p.join("tokenizer.json").is_file())
                .map(Path::to_path_buf);
            if let Some(dir) = snap_dir {
                return tokio::task::spawn_blocking(move || {
                    Ok(BgeSmallEncoder::from_dir_with_matryoshka(
                        &dir,
                        Some(crate::config::EMBEDDING_DIM),
                    )?)
                })
                .await
                .context("Foundry HF snapshot BertJepaEncoder init join failed")?;
            }
            std::fs::create_dir_all(&model_dir)?;
            if !model_dir.join("tokenizer.json").is_file() {
                std::fs::copy(&tok_src, model_dir.join("tokenizer.json"))?;
            }
            if !model_dir.join("model.q8.safetensors").is_file() {
                std::fs::copy(&q8_src, model_dir.join("model.q8.safetensors"))?;
            }
        } else {
            std::fs::create_dir_all(&model_dir).with_context(|| {
                format!("creating Platonic model cache dir {}", model_dir.display())
            })?;
            for asset in [
                "foundry_meta.json",
                "tokenizer.json",
                "model.q8.safetensors",
            ] {
                download_file_atomic(
                    &format!("{HF_CEREBRO_MODELS_BASE}/{plat_subdir}/{asset}"),
                    &model_dir.join(asset),
                )
                .await?;
            }
        }
        return tokio::task::spawn_blocking(move || {
            Ok(BgeSmallEncoder::from_dir_with_matryoshka(
                &model_dir,
                Some(crate::config::EMBEDDING_DIM),
            )?)
        })
        .await
        .context("Fetched Platonic BertJepaEncoder init join failed")?;
    }

    if requested_model != "BAAI/bge-small-en-v1.5" {
        tracing::warn!(
            "unsupported embed model '{requested_model}' — falling back to BAAI/bge-small-en-v1.5 \
             (set CEREBRO_EMBED_MODEL=BAAI/bge-small-en-v1.5 or a local BertJepaEncoder dir to silence)"
        );
    }

    let model_dir = model_cache_root().join("bge-small-en-v1.5");
    std::fs::create_dir_all(&model_dir)
        .with_context(|| format!("creating model cache dir {}", model_dir.display()))?;

    let local_candidates = discover_bge_local_dirs(&model_dir);

    // 1. Ensure `tokenizer.json` (or `vocab.txt`).
    let tok_dest = model_dir.join("tokenizer.json");
    let vocab_dest = model_dir.join("vocab.txt");
    let tok_source = find_file_in_dirs(&local_candidates, "tokenizer.json");
    let vocab_source = find_file_in_dirs(&local_candidates, "vocab.txt");
    if tok_source.is_none() && vocab_source.is_none() {
        download_file_atomic(&format!("{HF_BGE_BASE}/tokenizer.json"), &tok_dest).await?;
    }

    // 2. Ensure `config.json` (optional; falls back to `BertConfig::bge_small_en_v1_5()`).
    let cfg_source = find_file_in_dirs(&local_candidates, "config.json");

    // 3. Ensure weights (`model.q8.safetensors` for default `Q8_0`, or raw `model.safetensors`).
    let precision = PrecisionMode::from_env();
    let q8_dest = model_dir.join("model.q8.safetensors");
    let raw_dest = model_dir.join("model.safetensors");

    let weights_path = if precision == PrecisionMode::Q8_0 && q8_dest.is_file() {
        q8_dest
    } else {
        let raw_source = match find_file_in_dirs(&local_candidates, "model.safetensors") {
            Some(local) => local,
            None => {
                download_file_atomic(&format!("{HF_BGE_BASE}/model.safetensors"), &raw_dest)
                    .await?;
                raw_dest.clone()
            }
        };
        if precision == PrecisionMode::Q8_0 {
            let src_for_pack = raw_source.clone();
            let dst_for_pack = q8_dest.clone();
            tokio::task::spawn_blocking(move || {
                pack_safetensors_file_to_q8(&src_for_pack, &dst_for_pack)
            })
            .await
            .context("BGE Q8 packer join failed")?
            .context("packing BGE model.q8.safetensors")?;
            // Remove transient raw download if we fetched it into `model_dir` (keep external `$HF_HOME` untouched!).
            if raw_source == raw_dest && raw_dest.is_file() {
                let _ = std::fs::remove_file(&raw_dest);
            }
            q8_dest
        } else {
            raw_source
        }
    };

    tokio::task::spawn_blocking(move || {
        let cfg = match cfg_source {
            Some(p) => BertConfig::from_json_bytes(&std::fs::read(p)?)
                .unwrap_or_else(|_| BertConfig::bge_small_en_v1_5()),
            None => BertConfig::bge_small_en_v1_5(),
        };
        let tokenizer = if let Some(tp) =
            tok_source.or_else(|| tok_dest.is_file().then_some(tok_dest))
        {
            WordPieceTokenizer::from_tokenizer_json_bytes(&std::fs::read(tp)?, 512)?
        } else if let Some(vp) = vocab_source.or_else(|| vocab_dest.is_file().then_some(vocab_dest))
        {
            WordPieceTokenizer::from_vocab_txt_str(&std::fs::read_to_string(vp)?, 512)?
        } else {
            return Err(anyhow!("BGE tokenizer missing after cache check"));
        };
        let weights = MmapWeights::open(&weights_path)?;
        Ok(BgeSmallEncoder::new(weights, tokenizer, cfg)?)
    })
    .await
    .context("BGE encoder init join failed")?
}

/// Load (and if needed, discover/download + atomically Q8-pack) `openai/clip-vit-base-patch32`.
pub async fn load_clip_vit_b32_encoder() -> Result<ClipVitB32Encoder> {
    let model_dir = model_cache_root().join("clip-vit-base-patch32");
    std::fs::create_dir_all(&model_dir)
        .with_context(|| format!("creating CLIP cache dir {}", model_dir.display()))?;

    let local_candidates = discover_clip_local_dirs(&model_dir);

    // 1. Ensure `tokenizer.json` (or `vocab.json` + `merges.txt`).
    let tok_dest = model_dir.join("tokenizer.json");
    let tok_source = find_file_in_dirs(&local_candidates, "tokenizer.json");
    let vocab_merges = find_file_in_dirs(&local_candidates, "vocab.json")
        .zip(find_file_in_dirs(&local_candidates, "merges.txt"));
    if tok_source.is_none() && vocab_merges.is_none() {
        download_file_atomic(&format!("{HF_CLIP_BASE}/tokenizer.json"), &tok_dest).await?;
    }

    let cfg_source = find_file_in_dirs(&local_candidates, "config.json");

    // 2. Ensure `model.q8.safetensors` (~158 MiB) or raw `model.safetensors`.
    let precision = PrecisionMode::from_env();
    let q8_dest = model_dir.join("model.q8.safetensors");
    let raw_dest = model_dir.join("model.safetensors");

    let weights_path = if precision == PrecisionMode::Q8_0 && q8_dest.is_file() {
        q8_dest
    } else {
        let raw_source = match find_file_in_dirs(&local_candidates, "model.safetensors") {
            Some(local) => local,
            None => {
                download_file_atomic(&format!("{HF_CLIP_BASE}/model.safetensors"), &raw_dest)
                    .await?;
                raw_dest.clone()
            }
        };
        if precision == PrecisionMode::Q8_0 {
            let src_for_pack = raw_source.clone();
            let dst_for_pack = q8_dest.clone();
            tokio::task::spawn_blocking(move || {
                pack_safetensors_file_to_q8(&src_for_pack, &dst_for_pack)
            })
            .await
            .context("CLIP Q8 packer join failed")?
            .context("packing CLIP model.q8.safetensors")?;
            if raw_source == raw_dest && raw_dest.is_file() {
                let _ = std::fs::remove_file(&raw_dest);
            }
            q8_dest
        } else {
            raw_source
        }
    };

    tokio::task::spawn_blocking(move || {
        let cfg = match cfg_source {
            Some(p) => ClipConfig::from_json_bytes(&std::fs::read(p)?)
                .unwrap_or_else(|_| ClipConfig::vit_b32_default()),
            None => ClipConfig::vit_b32_default(),
        };
        let tokenizer =
            if let Some(tp) = tok_source.or_else(|| tok_dest.is_file().then_some(tok_dest)) {
                ClipBpeTokenizer::from_tokenizer_json_bytes(&std::fs::read(tp)?)?
            } else if let Some((vp, mp)) = vocab_merges {
                ClipBpeTokenizer::from_vocab_and_merges(
                    &std::fs::read(vp)?,
                    &std::fs::read_to_string(mp)?,
                )?
            } else {
                return Err(anyhow!("CLIP tokenizer missing after cache check"));
            };
        let weights = MmapWeights::open(&weights_path)?;
        Ok(ClipVitB32Encoder::new(weights, tokenizer, cfg)?)
    })
    .await
    .context("CLIP encoder init join failed")?
}

/// Discover and load an optional local `VlJepaPredictor` (`384d` BGE target space, Slice `I4`).
///
/// Looks for `CEREBRO_VL_JEPA_PATH` first, then `<cache_root>/vl-jepa-bge384-v1/model.q8.safetensors`
/// (or `model.safetensors`), or `<cache_root>/vl_jepa_bge384_v1.safetensors`. Returns `Ok(None)`
/// cleanly when no `VL-JEPA` checkpoint is installed on this node.
pub async fn load_optional_vl_jepa_predictor() -> Result<Option<VlJepaPredictor>> {
    let root = model_cache_root();
    let subdir = root.join("vl-jepa-bge384-v1");

    let explicit = std::env::var("CEREBRO_VL_JEPA_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let precision = PrecisionMode::from_env();
    let q8_cand = subdir.join("model.q8.safetensors");
    let raw_cands = [
        subdir.join("model.safetensors"),
        root.join("vl_jepa_bge384_v1.safetensors"),
    ];

    let resolved_weights = if let Some(exp) = explicit {
        if !exp.is_file() {
            return Err(anyhow!(
                "CEREBRO_VL_JEPA_PATH does not exist: {}",
                exp.display()
            ));
        }
        exp
    } else if precision == PrecisionMode::Q8_0 && q8_cand.is_file() {
        q8_cand
    } else if let Some(raw_src) = raw_cands.into_iter().find(|p| p.is_file()) {
        if precision == PrecisionMode::Q8_0 {
            std::fs::create_dir_all(&subdir)?;
            let src_cl = raw_src.clone();
            let dst_cl = q8_cand.clone();
            tokio::task::spawn_blocking(move || pack_safetensors_file_to_q8(&src_cl, &dst_cl))
                .await
                .context("VL-JEPA Q8 packer join failed")?
                .context("packing VL-JEPA model.q8.safetensors")?;
            q8_cand
        } else {
            raw_src
        }
    } else {
        return Ok(None);
    };

    let cfg_cand = subdir.join("config.json");
    let predictor = tokio::task::spawn_blocking(move || -> Result<VlJepaPredictor> {
        let cfg = if cfg_cand.is_file() {
            VlJepaConfig::from_json_bytes(&std::fs::read(&cfg_cand)?)
                .unwrap_or_else(|_| VlJepaConfig::bge384_v1())
        } else {
            VlJepaConfig::bge384_v1()
        };
        let weights = MmapWeights::open(&resolved_weights)?;
        Ok(VlJepaPredictor::new(weights, cfg)?)
    })
    .await
    .context("VL-JEPA predictor init join failed")??;

    Ok(Some(predictor))
}

/// Discover and load an optional local `AudioJepaEncoder` (`CEREBRO_AUDIO_JEPA_PATH` or
/// `<cache_root>/audio-jepa-v1/model.{q8.}safetensors`, `Slice P3`, `D19`).
pub async fn load_optional_audio_jepa_encoder() -> Result<Option<AudioJepaEncoder>> {
    let root = model_cache_root();
    let subdir = root.join("audio-jepa-v1");
    let explicit = std::env::var("CEREBRO_AUDIO_JEPA_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let precision = PrecisionMode::from_env();
    let q8_cand = subdir.join("model.q8.safetensors");
    let raw_cands = [
        subdir.join("model.safetensors"),
        root.join("audio_jepa_v1.safetensors"),
    ];

    let hf_snaps = discover_cerebro_models_subdir(&subdir, "audio-jepa-v1");
    let resolved_weights = if let Some(exp) = explicit {
        if !exp.is_file() {
            return Err(anyhow!(
                "CEREBRO_AUDIO_JEPA_PATH does not exist: {}",
                exp.display()
            ));
        }
        exp
    } else if precision == PrecisionMode::Q8_0 && q8_cand.is_file() {
        q8_cand
    } else if precision == PrecisionMode::Q8_0
        && find_file_in_dirs(&hf_snaps, "model.q8.safetensors").is_some()
    {
        find_file_in_dirs(&hf_snaps, "model.q8.safetensors").expect("checked above")
    } else if let Some(raw_src) = raw_cands.into_iter().find(|p| p.is_file()) {
        if precision == PrecisionMode::Q8_0 {
            std::fs::create_dir_all(&subdir)?;
            let src_cl = raw_src.clone();
            let dst_cl = q8_cand.clone();
            tokio::task::spawn_blocking(move || pack_safetensors_file_to_q8(&src_cl, &dst_cl))
                .await
                .context("Audio-JEPA Q8 packer join failed")?
                .context("packing Audio-JEPA model.q8.safetensors")?;
            q8_cand
        } else {
            raw_src
        }
    } else if precision == PrecisionMode::Q8_0 && auto_fetch_cerebro_models_enabled() {
        std::fs::create_dir_all(&subdir)?;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/audio-jepa-v1/foundry_meta.json"),
            &subdir.join("foundry_meta.json"),
        )
        .await;
        download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/audio-jepa-v1/model.q8.safetensors"),
            &q8_cand,
        )
        .await?;
        q8_cand
    } else {
        return Ok(None);
    };

    let cfg_cand = subdir.join("config.json");
    let enc = tokio::task::spawn_blocking(move || -> Result<AudioJepaEncoder> {
        let weights = MmapWeights::open(&resolved_weights)?;
        let cfg = if cfg_cand.is_file() {
            AudioJepaConfig::from_json_bytes(&std::fs::read(&cfg_cand)?).unwrap_or_default()
        } else {
            AudioJepaConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        Ok(AudioJepaEncoder::new(weights, cfg)?)
    })
    .await
    .context("Audio-JEPA encoder init join failed")??;
    Ok(Some(enc))
}

/// Discover and load an optional local `MtsJepaEncoder` (`CEREBRO_MTS_JEPA_PATH` or
/// `<cache_root>/mts-jepa-v1/model.{q8.}safetensors`, `Slice P3`, `D19`).
pub async fn load_optional_mts_jepa_encoder() -> Result<Option<MtsJepaEncoder>> {
    let root = model_cache_root();
    let subdir = root.join("mts-jepa-v1");
    let explicit = std::env::var("CEREBRO_MTS_JEPA_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let precision = PrecisionMode::from_env();
    let q8_cand = subdir.join("model.q8.safetensors");
    let raw_cands = [
        subdir.join("model.safetensors"),
        root.join("mts_jepa_v1.safetensors"),
    ];

    let hf_snaps = discover_cerebro_models_subdir(&subdir, "mts-jepa-v1");
    let resolved_weights = if let Some(exp) = explicit {
        if !exp.is_file() {
            return Err(anyhow!(
                "CEREBRO_MTS_JEPA_PATH does not exist: {}",
                exp.display()
            ));
        }
        exp
    } else if precision == PrecisionMode::Q8_0 && q8_cand.is_file() {
        q8_cand
    } else if precision == PrecisionMode::Q8_0
        && find_file_in_dirs(&hf_snaps, "model.q8.safetensors").is_some()
    {
        find_file_in_dirs(&hf_snaps, "model.q8.safetensors").expect("checked above")
    } else if let Some(raw_src) = raw_cands.into_iter().find(|p| p.is_file()) {
        if precision == PrecisionMode::Q8_0 {
            std::fs::create_dir_all(&subdir)?;
            let src_cl = raw_src.clone();
            let dst_cl = q8_cand.clone();
            tokio::task::spawn_blocking(move || pack_safetensors_file_to_q8(&src_cl, &dst_cl))
                .await
                .context("MTS-JEPA Q8 packer join failed")?
                .context("packing MTS-JEPA model.q8.safetensors")?;
            q8_cand
        } else {
            raw_src
        }
    } else if precision == PrecisionMode::Q8_0 && auto_fetch_cerebro_models_enabled() {
        std::fs::create_dir_all(&subdir)?;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/mts-jepa-v1/foundry_meta.json"),
            &subdir.join("foundry_meta.json"),
        )
        .await;
        download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/mts-jepa-v1/model.q8.safetensors"),
            &q8_cand,
        )
        .await?;
        q8_cand
    } else {
        return Ok(None);
    };

    let cfg_cand = subdir.join("config.json");
    let enc = tokio::task::spawn_blocking(move || -> Result<MtsJepaEncoder> {
        let weights = MmapWeights::open(&resolved_weights)?;
        let cfg = if cfg_cand.is_file() {
            MtsJepaConfig::from_json_bytes(&std::fs::read(&cfg_cand)?).unwrap_or_default()
        } else {
            MtsJepaConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        Ok(MtsJepaEncoder::new(weights, cfg)?)
    })
    .await
    .context("MTS-JEPA encoder init join failed")??;
    Ok(Some(enc))
}

/// Discover and load an optional `MtsSpinorEncoder` (`CEREBRO_MTS_SPINOR_PATH` or
/// `<cache_root>/mts-spinor-v1/model.{q8.}safetensors`, falling back to `deterministic_default`
/// when `CEREBRO_MTS_SPINOR=true`, `Slice SP4`, `D21`).
pub async fn load_optional_mts_spinor_encoder() -> Result<cerebro_infer::MtsSpinorEncoder> {
    use cerebro_infer::{MtsSpinorConfig, MtsSpinorEncoder};

    let root = model_cache_root();
    let subdir = root.join("mts-spinor-v1");
    let explicit = std::env::var("CEREBRO_MTS_SPINOR_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let precision = PrecisionMode::from_env();
    let q8_cand = subdir.join("model.q8.safetensors");
    let v12_cand = root
        .join(ROBOTICS_V1_4_SUBDIR)
        .join(MTS_SPINOR_V1_2_Q8_FILE);
    let raw_cands = [
        subdir.join("model.safetensors"),
        root.join("mts_spinor_v1.safetensors"),
    ];
    let hf_snaps = discover_cerebro_models_subdir(&subdir, "mts-spinor-v1");
    let hf_rob_snaps =
        discover_cerebro_models_subdir(&root.join(ROBOTICS_V1_4_SUBDIR), ROBOTICS_V1_4_SUBDIR);

    let resolved_opt = if let Some(exp) = explicit {
        if !exp.is_file() {
            return Err(anyhow!(
                "CEREBRO_MTS_SPINOR_PATH does not exist: {}",
                exp.display()
            ));
        }
        Some(exp)
    } else if precision == PrecisionMode::Q8_0 && q8_cand.is_file() {
        Some(q8_cand)
    } else if precision == PrecisionMode::Q8_0
        && find_file_in_dirs(&hf_snaps, "model.q8.safetensors").is_some()
    {
        find_file_in_dirs(&hf_snaps, "model.q8.safetensors")
    } else if precision == PrecisionMode::Q8_0 && v12_cand.is_file() {
        Some(v12_cand)
    } else if precision == PrecisionMode::Q8_0
        && find_file_in_dirs(&hf_rob_snaps, MTS_SPINOR_V1_2_Q8_FILE).is_some()
    {
        find_file_in_dirs(&hf_rob_snaps, MTS_SPINOR_V1_2_Q8_FILE)
    } else if let Some(raw_src) = raw_cands.into_iter().find(|p| p.is_file()) {
        if precision == PrecisionMode::Q8_0 {
            std::fs::create_dir_all(&subdir)?;
            let src_cl = raw_src.clone();
            let dst_cl = q8_cand.clone();
            tokio::task::spawn_blocking(move || pack_safetensors_file_to_q8(&src_cl, &dst_cl))
                .await
                .context("MTS-Spinor Q8 packer join failed")?
                .context("packing MTS-Spinor model.q8.safetensors")?;
            Some(q8_cand)
        } else {
            Some(raw_src)
        }
    } else if precision == PrecisionMode::Q8_0 && auto_fetch_cerebro_models_enabled() {
        std::fs::create_dir_all(&subdir)?;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/mts-spinor-v1/foundry_meta.json"),
            &subdir.join("foundry_meta.json"),
        )
        .await;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/mts-spinor-v1/config.json"),
            &subdir.join("config.json"),
        )
        .await;
        download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/mts-spinor-v1/model.q8.safetensors"),
            &q8_cand,
        )
        .await?;
        Some(q8_cand)
    } else {
        None
    };

    tokio::task::spawn_blocking(move || -> Result<MtsSpinorEncoder> {
        if let Some(path) = resolved_opt {
            let weights = MmapWeights::open(&path)?;
            let cfg_cand = path
                .parent()
                .map(|p| p.join("config.json"))
                .filter(|p| p.is_file());
            let cfg = if let Some(cp) = cfg_cand {
                MtsSpinorConfig::from_json_bytes(&std::fs::read(cp)?).unwrap_or_default()
            } else {
                MtsSpinorConfig::from_weights_metadata(&weights).unwrap_or_default()
            };
            Ok(MtsSpinorEncoder::new(weights, cfg)?)
        } else {
            Ok(MtsSpinorEncoder::deterministic_default(
                MtsSpinorConfig::default(),
            )?)
        }
    })
    .await
    .context("MTS-Spinor encoder init join failed")?
}

/// Discover and load an optional local `WernickeRouter` (`CEREBRO_WERNICKE_PATH`,
/// `<cache_root>/wernicke-v1/model.{q8.}safetensors`, or `buckmazzta/cerebro-models`, `Slice B1`, `D20`).
pub async fn load_optional_wernicke_router() -> Result<Option<WernickeRouter>> {
    let root = model_cache_root();
    let subdir = root.join("wernicke-v1");
    let alt_subdir = root.join("cerebro-wernicke-v1");
    let explicit = std::env::var("CEREBRO_WERNICKE_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let precision = PrecisionMode::from_env();
    let q8_cand = subdir.join("model.q8.safetensors");
    let alt_q8_cand = alt_subdir.join("model.q8.safetensors");
    let raw_cands = [
        subdir.join("model.safetensors"),
        alt_subdir.join("model.safetensors"),
        root.join("cerebro-wernicke-v1.q8.safetensors"),
        root.join("cerebro-wernicke-v1.safetensors"),
    ];

    let hf_snaps = discover_cerebro_models_subdir(&subdir, "wernicke-v1");
    let resolved_weights = if let Some(exp) = explicit {
        if !exp.is_file() {
            return Err(anyhow!(
                "CEREBRO_WERNICKE_PATH does not exist: {}",
                exp.display()
            ));
        }
        exp
    } else if precision == PrecisionMode::Q8_0 && q8_cand.is_file() {
        q8_cand
    } else if precision == PrecisionMode::Q8_0 && alt_q8_cand.is_file() {
        alt_q8_cand
    } else if precision == PrecisionMode::Q8_0
        && find_file_in_dirs(&hf_snaps, "model.q8.safetensors").is_some()
    {
        find_file_in_dirs(&hf_snaps, "model.q8.safetensors").expect("checked above")
    } else if let Some(raw_src) = raw_cands.into_iter().find(|p| p.is_file()) {
        let is_already_q8 = raw_src
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".q8.safetensors"));
        if precision == PrecisionMode::Q8_0 && !is_already_q8 {
            std::fs::create_dir_all(&subdir)?;
            let src_cl = raw_src.clone();
            let dst_cl = q8_cand.clone();
            tokio::task::spawn_blocking(move || pack_safetensors_file_to_q8(&src_cl, &dst_cl))
                .await
                .context("Wernicke Q8 packer join failed")?
                .context("packing Wernicke model.q8.safetensors")?;
            q8_cand
        } else {
            raw_src
        }
    } else if precision == PrecisionMode::Q8_0 && auto_fetch_cerebro_models_enabled() {
        std::fs::create_dir_all(&subdir)?;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/wernicke-v1/foundry_meta.json"),
            &subdir.join("foundry_meta.json"),
        )
        .await;
        download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/wernicke-v1/model.q8.safetensors"),
            &q8_cand,
        )
        .await?;
        q8_cand
    } else {
        return Ok(None);
    };

    let cfg_cand = resolved_weights
        .parent()
        .map(|p| p.join("config.json"))
        .filter(|p| p.is_file());
    let router = tokio::task::spawn_blocking(move || -> Result<WernickeRouter> {
        let weights = MmapWeights::open(&resolved_weights)?;
        let cfg = if let Some(cp) = cfg_cand {
            WernickeConfig::from_json_bytes(&std::fs::read(cp)?).unwrap_or_default()
        } else {
            WernickeConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        Ok(WernickeRouter::new(weights, cfg)?)
    })
    .await
    .context("WernickeRouter init join failed")??;
    Ok(Some(router))
}

/// Lazily load the optional pure-Rust `BrocaFidDecoder` (`~32.4M` params, `Slice B2`, `D20`).
pub async fn load_optional_broca_decoder() -> Result<Option<cerebro_infer::BrocaFidDecoder>> {
    use cerebro_infer::{BrocaConfig, BrocaFidDecoder};

    if matches!(
        std::env::var("CEREBRO_BROCA_ENABLED")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "False" | "off" | "no")
    ) {
        return Ok(None);
    }

    let root = model_cache_root();
    let subdir = root.join("broca-32m-v1");
    let alt_subdir = root.join("cerebro-broca-32m-v1");
    let precision = PrecisionMode::from_env();

    let explicit = std::env::var("CEREBRO_BROCA_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let q8_cand = subdir.join("model.q8.safetensors");
    let alt_q8_cand = alt_subdir.join("model.q8.safetensors");
    let raw_cands = [
        subdir.join("model.safetensors"),
        alt_subdir.join("model.safetensors"),
        root.join("cerebro-broca-32m-v1.q8.safetensors"),
        root.join("cerebro-broca-32m-v1.safetensors"),
    ];

    let hf_snaps = discover_cerebro_models_subdir(&subdir, "broca-32m-v1");
    let resolved_weights = if let Some(exp) = explicit {
        if !exp.is_file() {
            return Err(anyhow!(
                "CEREBRO_BROCA_PATH does not exist: {}",
                exp.display()
            ));
        }
        exp
    } else if precision == PrecisionMode::Q8_0 && q8_cand.is_file() {
        q8_cand
    } else if precision == PrecisionMode::Q8_0 && alt_q8_cand.is_file() {
        alt_q8_cand
    } else if precision == PrecisionMode::Q8_0
        && find_file_in_dirs(&hf_snaps, "model.q8.safetensors").is_some()
    {
        find_file_in_dirs(&hf_snaps, "model.q8.safetensors").expect("checked above")
    } else if let Some(raw_src) = raw_cands.into_iter().find(|p| p.is_file()) {
        let is_already_q8 = raw_src
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".q8.safetensors"));
        if precision == PrecisionMode::Q8_0 && !is_already_q8 {
            std::fs::create_dir_all(&subdir)?;
            let src_cl = raw_src.clone();
            let dst_cl = q8_cand.clone();
            tokio::task::spawn_blocking(move || pack_safetensors_file_to_q8(&src_cl, &dst_cl))
                .await
                .context("Broca Q8 packer join failed")?
                .context("packing Broca model.q8.safetensors")?;
            q8_cand
        } else {
            raw_src
        }
    } else if precision == PrecisionMode::Q8_0 && auto_fetch_cerebro_models_enabled() {
        std::fs::create_dir_all(&subdir)?;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/broca-32m-v1/foundry_meta.json"),
            &subdir.join("foundry_meta.json"),
        )
        .await;
        download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/broca-32m-v1/model.q8.safetensors"),
            &q8_cand,
        )
        .await?;
        q8_cand
    } else {
        return Ok(None);
    };

    let cfg_cand = resolved_weights
        .parent()
        .map(|p| p.join("config.json"))
        .filter(|p| p.is_file());
    let decoder = tokio::task::spawn_blocking(move || -> Result<BrocaFidDecoder> {
        let weights = MmapWeights::open(&resolved_weights)?;
        let cfg = if let Some(cp) = cfg_cand {
            BrocaConfig::from_json_bytes(&std::fs::read(cp)?).unwrap_or_default()
        } else {
            BrocaConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        Ok(BrocaFidDecoder::new(weights, cfg)?)
    })
    .await
    .context("BrocaFidDecoder init join failed")??;
    Ok(Some(decoder))
}

/// Lazily load the optional pure-Rust `StriatumTrm` (`~2.25 MiB` `striatum-trm-v1/model.q8.safetensors`,
/// `Slice SP5`, `CHARTER.md` `D21`).
pub async fn load_optional_striatum_trm() -> Result<Option<cerebro_infer::StriatumTrm>> {
    use cerebro_infer::{StriatumConfig, StriatumTrm};

    let root = model_cache_root();
    let subdir = root.join("striatum-trm-v1");
    let alt_subdir = root.join("cerebro-striatum-trm-v1");
    let precision = PrecisionMode::from_env();

    let explicit = std::env::var("CEREBRO_STRIATUM_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let q8_cand = subdir.join("model.q8.safetensors");
    let alt_q8_cand = alt_subdir.join("model.q8.safetensors");
    let raw_cands = [
        subdir.join("model.safetensors"),
        alt_subdir.join("model.safetensors"),
        root.join("striatum-trm-v1.q8.safetensors"),
        root.join("striatum-trm-v1.safetensors"),
    ];

    let hf_snaps = discover_cerebro_models_subdir(&subdir, "striatum-trm-v1");
    let resolved_weights = if let Some(exp) = explicit {
        if !exp.is_file() {
            return Err(anyhow!(
                "CEREBRO_STRIATUM_PATH does not exist: {}",
                exp.display()
            ));
        }
        exp
    } else if precision == PrecisionMode::Q8_0 && q8_cand.is_file() {
        q8_cand
    } else if precision == PrecisionMode::Q8_0 && alt_q8_cand.is_file() {
        alt_q8_cand
    } else if precision == PrecisionMode::Q8_0
        && find_file_in_dirs(&hf_snaps, "model.q8.safetensors").is_some()
    {
        find_file_in_dirs(&hf_snaps, "model.q8.safetensors").expect("checked above")
    } else if let Some(raw_src) = raw_cands.into_iter().find(|p| p.is_file()) {
        let is_already_q8 = raw_src
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".q8.safetensors"));
        if precision == PrecisionMode::Q8_0 && !is_already_q8 {
            std::fs::create_dir_all(&subdir)?;
            let src_cl = raw_src.clone();
            let dst_cl = q8_cand.clone();
            tokio::task::spawn_blocking(move || pack_safetensors_file_to_q8(&src_cl, &dst_cl))
                .await
                .context("Striatum-TRM Q8 packer join failed")?
                .context("packing Striatum-TRM model.q8.safetensors")?;
            q8_cand
        } else {
            raw_src
        }
    } else if precision == PrecisionMode::Q8_0 && auto_fetch_cerebro_models_enabled() {
        std::fs::create_dir_all(&subdir)?;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/striatum-trm-v1/foundry_meta.json"),
            &subdir.join("foundry_meta.json"),
        )
        .await;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/striatum-trm-v1/config.json"),
            &subdir.join("config.json"),
        )
        .await;
        download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/striatum-trm-v1/model.q8.safetensors"),
            &q8_cand,
        )
        .await?;
        q8_cand
    } else {
        return Ok(None);
    };

    let cfg_cand = resolved_weights
        .parent()
        .map(|p| p.join("config.json"))
        .filter(|p| p.is_file());
    let policy_env = std::env::var("CEREBRO_STRIATUM_COMMIT_POLICY").ok();
    let trm = tokio::task::spawn_blocking(move || -> Result<StriatumTrm> {
        let weights = MmapWeights::open(&resolved_weights)?;
        let mut cfg = if let Some(cp) = cfg_cand {
            StriatumConfig::from_json_bytes(&std::fs::read(cp)?).unwrap_or_default()
        } else {
            StriatumConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        apply_striatum_commit_policy_override(&mut cfg, policy_env.as_deref())?;
        Ok(StriatumTrm::new(weights, cfg)?)
    })
    .await
    .context("StriatumTrm init join failed")??;
    Ok(Some(trm))
}

/// Pure helper applying optional `CEREBRO_STRIATUM_COMMIT_POLICY` override onto `StriatumConfig` (`Issue #86`).
pub fn apply_striatum_commit_policy_override(
    cfg: &mut cerebro_infer::StriatumConfig,
    env_override: Option<&str>,
) -> Result<()> {
    let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let Some(policy) = cerebro_infer::StriatumCommitPolicy::parse_str(raw) else {
        return Err(anyhow!(
            "invalid CEREBRO_STRIATUM_COMMIT_POLICY={raw:?}; expected 'selective_best_effort' ('best_effort') or 'strict_converged' ('strict')"
        ));
    };
    cfg.commit_policy = policy;
    Ok(())
}

/// Pure helper resolving a `robotics-v1.4` organ `.q8.safetensors` path across an explicit path,
/// environment override, `<cache_root>/robotics-v1.4/<filename>`, or local `$HF_HOME`
/// `models--buckmazzta--cerebro-models` snapshots (`CHARTER.md` `D25`, `MSG-051` §1).
pub fn discover_robotics_v1_4_organ_in_roots(
    explicit_path: Option<&Path>,
    env_override: Option<&Path>,
    cache_root: &Path,
    hf_hub_dirs: &[PathBuf],
    env_label: &str,
    filename: &str,
) -> Result<Option<PathBuf>> {
    if let Some(exp) = explicit_path {
        if !exp.is_file() {
            return Err(anyhow!(
                "explicit robotics organ path does not exist: {}",
                exp.display()
            ));
        }
        return Ok(Some(exp.to_path_buf()));
    }
    if let Some(env_p) = env_override {
        if !env_p.is_file() {
            return Err(anyhow!("{env_label} does not exist: {}", env_p.display()));
        }
        return Ok(Some(env_p.to_path_buf()));
    }

    let rob_dir = cache_root.join(ROBOTICS_V1_4_SUBDIR);
    let mut dirs = vec![rob_dir, cache_root.to_path_buf()];
    for hub in hf_hub_dirs {
        let snaps = hub
            .join("models--buckmazzta--cerebro-models")
            .join("snapshots");
        if let Ok(entries) = std::fs::read_dir(snaps) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let sp = p.join(ROBOTICS_V1_4_SUBDIR);
                    if sp.is_dir() {
                        dirs.push(sp);
                    }
                    dirs.push(p);
                }
            }
        }
    }
    Ok(find_file_in_dirs(&dirs, filename))
}

/// Discover a local `robotics-v1.4` organ `.q8.safetensors` path without network I/O.
pub fn discover_local_robotics_v1_4_organ(
    explicit_path: Option<&Path>,
    env_var: &str,
    filename: &str,
) -> Result<Option<PathBuf>> {
    let env_opt = std::env::var(env_var)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let root = model_cache_root();
    let hubs = hf_hub_roots();
    discover_robotics_v1_4_organ_in_roots(
        explicit_path,
        env_opt.as_deref(),
        &root,
        &hubs,
        env_var,
        filename,
    )
}

/// Discover a local `stiefel-bridges/<filename>` `.cjep` dock across `CEREBRO_MODEL_DIR` and
/// `$HF_HOME` `buckmazzta/cerebro-models` snapshots.
pub fn discover_local_stiefel_bridge(
    explicit_path: Option<&Path>,
    filename: &str,
) -> Option<PathBuf> {
    if let Some(p) = explicit_path {
        return p.is_file().then(|| p.to_path_buf());
    }
    let root = model_cache_root();
    let subdir = root.join("stiefel-bridges");
    let dirs = discover_cerebro_models_subdir(&subdir, "stiefel-bridges");
    find_file_in_dirs(&dirs, filename)
}

/// Resolve a `robotics-v1.4` organ locally, or fetch it atomically over `rustls-tls` from
/// `buckmazzta/cerebro-models/resolve/main/robotics-v1.4/<filename>` when
/// `CEREBRO_AUTO_FETCH_MODELS=true` (`CHARTER.md` `D25`, `MSG-051` §1).
pub async fn resolve_or_fetch_robotics_v1_4_organ(
    explicit_path: Option<&Path>,
    env_var: &str,
    filename: &str,
) -> Result<Option<PathBuf>> {
    if let Some(found) = discover_local_robotics_v1_4_organ(explicit_path, env_var, filename)? {
        return Ok(Some(found));
    }
    if PrecisionMode::from_env() == PrecisionMode::Q8_0 && auto_fetch_cerebro_models_enabled() {
        let subdir = model_cache_root().join(ROBOTICS_V1_4_SUBDIR);
        std::fs::create_dir_all(&subdir)?;
        let _ = download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/{ROBOTICS_V1_4_SUBDIR}/foundry_meta.json"),
            &subdir.join("foundry_meta.json"),
        )
        .await;
        let dest = subdir.join(filename);
        download_file_atomic(
            &format!("{HF_CEREBRO_MODELS_BASE}/{ROBOTICS_V1_4_SUBDIR}/{filename}"),
            &dest,
        )
        .await?;
        return Ok(Some(dest));
    }
    Ok(None)
}

fn hf_hub_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        let trimmed = hf_home.trim();
        if !trimmed.is_empty() {
            roots.push(PathBuf::from(trimmed).join("hub"));
        }
    }
    if let Some(home) = dirs_next::home_dir() {
        roots.push(home.join(".cache/huggingface/hub"));
    }
    roots
}

fn collect_hf_snapshots(repo_folder: &str, subdir: Option<&str>, out: &mut Vec<PathBuf>) {
    for hub in hf_hub_roots() {
        let snaps = hub.join(repo_folder).join("snapshots");
        if let Ok(entries) = std::fs::read_dir(snaps) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    match subdir {
                        Some(sub) => {
                            let sp = p.join(sub);
                            if sp.is_dir() {
                                out.push(sp);
                            }
                            out.push(p);
                        }
                        None => out.push(p),
                    }
                }
            }
        }
    }
}

fn discover_bge_local_dirs(primary: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![primary.to_path_buf()];
    collect_hf_snapshots("models--BAAI--bge-small-en-v1.5", None, &mut dirs);
    // Check legacy `.fastembed_cache` for already-cached `tokenizer.json` / `config.json`.
    let fe_snaps = PathBuf::from(".fastembed_cache/models--Xenova--bge-small-en-v1.5/snapshots");
    if let Ok(entries) = std::fs::read_dir(fe_snaps) {
        for e in entries.flatten() {
            if e.path().is_dir() {
                dirs.push(e.path());
            }
        }
    }
    dirs
}

fn discover_clip_local_dirs(primary: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![primary.to_path_buf()];
    collect_hf_snapshots("models--openai--clip-vit-base-patch32", None, &mut dirs);
    collect_hf_snapshots(
        "models--sentence-transformers--clip-ViT-B-32",
        Some("0_CLIPModel"),
        &mut dirs,
    );
    dirs
}

fn discover_cerebro_models_subdir(primary: &Path, subdir: &str) -> Vec<PathBuf> {
    let mut dirs = vec![primary.to_path_buf()];
    collect_hf_snapshots(
        "models--buckmazzta--cerebro-models",
        Some(subdir),
        &mut dirs,
    );
    dirs
}

fn find_file_in_dirs(dirs: &[PathBuf], filename: &str) -> Option<PathBuf> {
    for d in dirs {
        let cand = d.join(filename);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

async fn download_file_atomic(url: &str, dest: &Path) -> Result<()> {
    if dest.is_file() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    tracing::info!("downloading model asset {url} -> {}", dest.display());
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(600))
        .user_agent("cerebro-cortex-rs/0.1")
        .build()
        .context("building rustls HTTP client")?;

    let mut resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(anyhow!("download failed ({status}) for {url}"));
    }

    let tmp = dest.with_extension(format!("part.{}", std::process::id()));
    let mut file = std::fs::File::create(&tmp)
        .with_context(|| format!("creating temp file {}", tmp.display()))?;
    while let Some(chunk) = resp
        .chunk()
        .await
        .with_context(|| format!("reading response stream from {url}"))?
    {
        file.write_all(&chunk)?;
    }
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, dest)
        .with_context(|| format!("renaming {} -> {}", tmp.display(), dest.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_official_platonic_text_model_aliases() {
        assert_eq!(
            resolve_platonic_text_subdir("cerebro-platonic-text-33m"),
            Some("cerebro-platonic-text-33m")
        );
        assert_eq!(
            resolve_platonic_text_subdir("buckmazzta/cerebro-models/cerebro-platonic-text-33m"),
            Some("cerebro-platonic-text-33m")
        );
        assert_eq!(
            resolve_platonic_text_subdir("buckmazzta/cerebro-platonic-text-109m"),
            Some("cerebro-platonic-text-109m")
        );
        assert_eq!(
            resolve_platonic_text_subdir("  buckmazzta/cerebro-models/cerebro-platonic-text-109m "),
            Some("cerebro-platonic-text-109m")
        );
        assert_eq!(resolve_platonic_text_subdir("BAAI/bge-small-en-v1.5"), None);
        assert_eq!(resolve_platonic_text_subdir("/custom/local/path"), None);
    }

    #[test]
    fn discovers_robotics_v1_4_organs_from_cache_and_hf_snapshots() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_root = dir.path().join("cerebro-models");
        let hf_hub = dir.path().join("hf-hub");
        let hf_snap_rob = hf_hub
            .join("models--buckmazzta--cerebro-models")
            .join("snapshots")
            .join("rev_v1_4_0")
            .join(ROBOTICS_V1_4_SUBDIR);
        std::fs::create_dir_all(&hf_snap_rob).unwrap();

        let hf_pulv = hf_snap_rob.join(PULVINAR_SLOTS_Q8_FILE);
        std::fs::write(&hf_pulv, b"stub_pulvinar_q8").unwrap();

        // 1. Discovers offline `$HF_HOME` snapshot when `CEREBRO_MODEL_DIR` lacks `robotics-v1.4/`.
        let found_hf = discover_robotics_v1_4_organ_in_roots(
            None,
            None,
            &cache_root,
            std::slice::from_ref(&hf_hub),
            "CEREBRO_PULVINAR_PATH",
            PULVINAR_SLOTS_Q8_FILE,
        )
        .unwrap();
        assert_eq!(found_hf.as_deref(), Some(hf_pulv.as_path()));

        // 2. Direct `<cache_root>/robotics-v1.4/` takes precedence over `$HF_HOME` snapshot.
        let cache_rob = cache_root.join(ROBOTICS_V1_4_SUBDIR);
        std::fs::create_dir_all(&cache_rob).unwrap();
        let cache_pulv = cache_rob.join(PULVINAR_SLOTS_Q8_FILE);
        std::fs::write(&cache_pulv, b"local_pulvinar_q8").unwrap();
        let found_cache = discover_robotics_v1_4_organ_in_roots(
            None,
            None,
            &cache_root,
            std::slice::from_ref(&hf_hub),
            "CEREBRO_PULVINAR_PATH",
            PULVINAR_SLOTS_Q8_FILE,
        )
        .unwrap();
        assert_eq!(found_cache.as_deref(), Some(cache_pulv.as_path()));

        // 3. Missing explicit path fails loudly (`D4` honesty invariant), while missing unconfigured organ returns `Ok(None)`.
        assert!(discover_robotics_v1_4_organ_in_roots(
            Some(&dir.path().join("nonexistent.q8.safetensors")),
            None,
            &cache_root,
            &[],
            "CEREBRO_PULVINAR_PATH",
            PULVINAR_SLOTS_Q8_FILE,
        )
        .is_err());
        assert_eq!(
            discover_robotics_v1_4_organ_in_roots(
                None,
                None,
                &cache_root,
                &[],
                "CEREBRO_PURKINJE_WM_PATH",
                PURKINJE_WM_Q8_FILE,
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn parses_striatum_commit_policy_env_override() {
        let mut cfg = cerebro_infer::StriatumConfig::default();
        assert_eq!(
            cfg.commit_policy,
            cerebro_infer::StriatumCommitPolicy::SelectiveBestEffort
        );
        apply_striatum_commit_policy_override(&mut cfg, Some("strict")).unwrap();
        assert_eq!(
            cfg.commit_policy,
            cerebro_infer::StriatumCommitPolicy::StrictConverged
        );
        apply_striatum_commit_policy_override(&mut cfg, Some("best_effort")).unwrap();
        assert_eq!(
            cfg.commit_policy,
            cerebro_infer::StriatumCommitPolicy::SelectiveBestEffort
        );
        apply_striatum_commit_policy_override(&mut cfg, Some("  ")).unwrap();
        assert!(apply_striatum_commit_policy_override(&mut cfg, Some("invalid_policy")).is_err());
    }
}
