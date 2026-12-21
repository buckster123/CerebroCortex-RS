use anyhow::{bail, ensure, Result};

pub const CJEP_MAGIC: [u8; 4] = *b"CJEP";
pub const CJEP_HEADER_BYTES: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub struct CjepPayload {
    pub arch_version: u32,
    pub embed_dim: u32,
    pub hidden_dim: u32,
    pub num_heads: u32,
    pub cond_dim: u32,
    pub params: Vec<f32>,
}

/// Deterministic 32-bit FNV-1a checksum over serialized little-endian payload bytes.
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/// Encode model parameters with the locked 32-byte `CJEP` header (`docs/jepa/GROUNDING_MAP.md` §2.3).
pub fn encode_cjep(
    arch_version: u32,
    embed_dim: u32,
    hidden_dim: u32,
    num_heads: u32,
    cond_dim: u32,
    params: &[f32],
) -> Vec<u8> {
    let param_count = params.len() as u32;
    let payload_len = std::mem::size_of_val(params);
    let mut payload = Vec::with_capacity(payload_len);
    for &p in params {
        payload.extend_from_slice(&p.to_le_bytes());
    }
    let checksum = fnv1a_32(&payload);

    let mut out = Vec::with_capacity(CJEP_HEADER_BYTES + payload_len);
    out.extend_from_slice(&CJEP_MAGIC);
    out.extend_from_slice(&arch_version.to_le_bytes());
    out.extend_from_slice(&embed_dim.to_le_bytes());
    out.extend_from_slice(&hidden_dim.to_le_bytes());
    out.extend_from_slice(&num_heads.to_le_bytes());
    out.extend_from_slice(&cond_dim.to_le_bytes());
    out.extend_from_slice(&param_count.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

/// Decode and integrity-check a `CJEP` binary blob.
pub fn decode_cjep(bytes: &[u8]) -> Result<CjepPayload> {
    ensure!(
        bytes.len() >= CJEP_HEADER_BYTES,
        "CJEP blob truncated ({} bytes < 32-byte header)",
        bytes.len()
    );
    if bytes[0..4] != CJEP_MAGIC {
        bail!("invalid CJEP magic bytes");
    }

    let read_u32 = |offset: usize| -> u32 {
        let mut arr = [0u8; 4];
        arr.copy_from_slice(&bytes[offset..offset + 4]);
        u32::from_le_bytes(arr)
    };

    let arch_version = read_u32(4);
    let embed_dim = read_u32(8);
    let hidden_dim = read_u32(12);
    let num_heads = read_u32(16);
    let cond_dim = read_u32(20);
    let param_count = read_u32(24) as usize;
    let expected_checksum = read_u32(28);

    let payload = &bytes[CJEP_HEADER_BYTES..];
    let expected_payload_bytes = param_count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow::anyhow!("CJEP param_count overflow"))?;
    ensure!(
        payload.len() == expected_payload_bytes,
        "CJEP payload size mismatch: got {} bytes, expected {} for {} params",
        payload.len(),
        expected_payload_bytes,
        param_count
    );

    let actual_checksum = fnv1a_32(payload);
    ensure!(
        actual_checksum == expected_checksum,
        "CJEP checksum mismatch (got {actual_checksum:#010x}, expected {expected_checksum:#010x})"
    );

    let (chunks, rem) = payload.as_chunks::<4>();
    debug_assert!(rem.is_empty());
    let mut params = Vec::with_capacity(param_count);
    for chunk in chunks {
        let val = f32::from_le_bytes(*chunk);
        ensure!(val.is_finite(), "CJEP blob contains non-finite parameter");
        params.push(val);
    }

    Ok(CjepPayload {
        arch_version,
        embed_dim,
        hidden_dim,
        num_heads,
        cond_dim,
        params,
    })
}
