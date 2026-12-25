# RFC-BROCA-01: `Wernicke-1.5M` & `Broca-32M` Pure-Rust Inference Architecture (`crates/cerebro-infer`)

**Target Crate:** `crates/cerebro-infer` (Zero new C/C++ or heavy dependencies; reuses `Separated Q8_0`, `ScratchArena`, `AVX512_VNNI`, `NEON SDOT`, and optional `CubeCL` Vulkan/CUDA)

---

## 1. Non-Breaking Token-Matrix & Byte-Offset Tap on `BertJepaEncoder`

Currently, `WordPieceTokenizer` returns token IDs and `BertJepaEncoder` (`crates/cerebro-infer/src/models/bert.rs`) runs 12 transformer layers (`[L, 384]`), slices row `0` (`[CLS]`), and discards rows `1..L`.

Add two zero-cost additive exports:
1. **Tokenizer UTF-8 Byte Offsets (`encode_with_offsets`):**
   ```rust
   pub struct TokenizedSequence {
       pub ids: Vec<u32>,                // [CLS, t_1, ..., t_n, SEP], len = L <= 512
       pub byte_spans: Vec<(u32, u32)>,  // (utf8_start, utf8_end) in raw input &str; (0,0) for [CLS]/[SEP]
   }
   ```
   Because `WordPieceTokenizer` scans `char_indices()` over the input `&str`, recording each subword's raw `(utf8_start, utf8_end)` before accent folding / lowercasing preserves exact case, punctuation, file paths, and hex IDs when `Wernicke` or `Broca` slices `input[start..end]`!
2. **Pre-Pool Hidden Matrix Export (`encode_tokens_and_cls`):**
   ```rust
   pub struct EncodedTextSequence {
       pub cls_norm: Vec<f32>,           // [384] L2-normalized (100% identical to existing embed_one!)
       pub token_states: Vec<f32>,       // [L * 384] final LayerNorm hidden states before CLS slice
       pub tokens: TokenizedSequence,
   }
   ```
   **Single-Pass Reuse:** When `cerebro_ask` runs, `encode_tokens_and_cls` embeds the user's question **once** — feeding `cls_norm` directly into `CerebroCortex::recall_with_embedding` while passing `token_states` straight to `Wernicke` and `Broca` (`0` duplicate BGE forward passes!).

---

## 2. Stage 1: `WernickeRouter` (`~1.5M` Params, `~1.5 MiB` `Separated Q8_0`)

`WernickeRouter` (`crates/cerebro-infer/src/models/wernicke.rs`) is a pure feed-forward + pointer-attention head operating on `EncodedTextSequence` plus optional cognitive state vectors from `Thalamus` / `Micro-JEPA`:

### 2.1 Inputs
- `cls_norm: [384]`
- `s_ctx: [384]` (from `Thalamus` `TrajectoryBuffer::peek_context_vector`, or zeros if empty)
- `s_pred_next: [384]` (from `MicroJepaPredictor` `TemporalNext` head, or zeros if immature)
- `session_flags: [16]` (1.0/0.0 indicators: `has_last_saved`, `recall_count`, `has_active_episode`, `has_pending_guarded`, `verb_is_ask`, `verb_is_save`, `verb_is_act`, etc.)

### 2.2 Architecture (`64`-Byte Aligned Projections)
1. **Context Trunk:** `trunk_in: [1168 -> 512]` *(pad `1168 -> 1216 = 19 * 64` with zeros)* $\to$ `RMSNorm(512)` $\to$ `SwiGLU(512 -> 1024 -> 512)` $\to$ `h_ctx: [512]`.
2. **Hierarchical Intent & Escalation Heads (from `h_ctx`):**
   - `family_head: [512 -> 8]` (`Recall`, `Store`, `GraphLink`, `Episode`, `Intention`, `Ingest`, `DreamMaint`, `TelemetryHealth`)
   - `opcode_head: [512 -> 72]` (`67` internal tool opcodes + `NOOP_CHAT`, `CLARIFY`, `CONFIRM_PENDING`, `CANCEL_PENDING`, `COMPOUND_CHAIN`)
   - `escalate_head: [512 -> 2]` (`DirectFastPath` vs. `NeedsBrocaPlan` — fires when multiple clauses/conjunctions require a 2–4 step chain).
3. **Bilinear UTF-8 Span Pointer Heads (over `token_states: [L, 384]`):**
   Project `token_states` via `tok_proj: [384 -> 256]` (`U: [L, 256]`). For each of `4` semantic slot roles (`PrimaryText/Query`, `SecondaryTarget`, `TagList`, `FilePath`):
   - Project `h_ctx` to `(q_start, q_end)` in $\mathbb{R}^{256}$.
   - Compute scores $a_i^{\text{start}} = \frac{1}{\sqrt{256}} \langle U_i, q_{\text{start}} \rangle$ and $a_j^{\text{end}} = \frac{1}{\sqrt{256}} \langle U_j, q_{\text{end}} \rangle$ for $0 \le i \le j < L$ (pointing to `(0, 0)` `[CLS]` indicates slot unused!).
   - Extract exact raw substring `&input[byte_spans[i].0 as usize .. byte_spans[j].1 as usize]`.
4. **Typed Enum & Scalar Heads (from `h_ctx`):**
   - `mem_type_head: [512 -> 6]` (`Episodic`, `Semantic`, `Procedural`, `Prospective`, `Affective`, `Schematic`)
   - `link_type_head: [512 -> 9]` (all 9 `LinkType` variants)
   - `register_ref_head: [512 -> 16]` (maps pronouns like *"that"*, *"the first hit"*, *"what I just saved"* to `$NONE`, `$LAST_SAVED`, `$RECALL_0..7`, `$ACTIVE_EPISODE`, `$INTENT_0..3` for `src` and `dst`)
   - `salience_head: [512 -> 1]` (`sigmoid`, `[0.1, 1.0]`).

### 2.3 Zero-Generation Extractive MMR Synthesizer (`extractive.rs`)
When `Broca-32M` is disabled/absent or `detail == "extractive"`, `CerebroCortex` formats outbound answers in `< 1 ms`:
- Split top-$k$ retrieved `MemoryNode`s into sentences, score each sentence against `cls_norm` via rapid token-IDF / cached sentence vectors with Maximal Marginal Relevance ($\lambda_{\text{MMR}} = 0.70$, suppressing duplicate facts across overlapping memories), and emit a tight 2–4 bullet digest with `[mem_id · type · layer]` citations.

---

## 3. Stage 2: `BrocaFidDecoder` (`~32.4M` Params, `~34 MiB` `Separated Q8_0`)

`BrocaFidDecoder` (`crates/cerebro-infer/src/models/broca.rs`) is a bespoke hardware-sympathetic **Fusion-in-Decoder (FiD)** causal transformer designed explicitly around `crates/cerebro-infer`'s `64`-byte SIMD & `CubeCL` rules.

### 3.1 Exact Model Hyperparameters (100% Multiple-of-64 Aligned)
- **Layers:** `8` decoder blocks
- **Hidden Dimension (`d_model`):** `512` (`8 × 64`)
- **Causal Self-Attention (`GQA`):** `8` query heads, `2` key/value heads (**`4:1` GQA**, **`head_dim = 64`**), `1D RoPE` ($\theta = 10\,000.0$), `no-bias`
- **FiD Encoder-Decoder Cross-Attention (`GQA`):** `8` query heads (`d_model = 512`), `2` key/value heads (`head_dim = 64`) attending over concatenated frozen encoder memory bank $M_{\text{enc}} \in \mathbb{R}^{N_{\text{mem}} \times 384}$:
  - **Pre-Computed Cross-KV Optimization:** Project $M_{\text{enc}}$ (`[N_mem, 384]`) via `cross_k: [384 -> 128]` and `cross_v: [384 -> 128]` **once** before token `0` is decoded! During autoregressive decoding, cross-attention never re-projects encoder states — it only runs `[1, 8, 64]` against cached `[N_mem, 2, 64]`!
- **Feed-Forward (`SwiGLU`):** `gate_proj: [512 -> 1536]`, `up_proj: [512 -> 1536]`, `down_proj: [1536 -> 512]`, `no-bias` (`1536 = 24 × 64`)
- **Normalization:** `RMSNorm(eps = 1e-6)` pre-self-attn, pre-cross-attn, pre-MLP, and final output
- **Vocabulary (`V = 30,656 = 479 × 64`):**
  - `0 .. 30,521`: Exact `BGE-small` WordPiece token IDs (**weight-tied** input/output via learned orthogonal/linear adapter `vocab_proj: [384 <-> 512]` over `BGE-small`'s frozen `[30522, 384]` `word_embeddings` — **saving `15.6M` redundant vocab parameters!** Or standalone `[30656, 512]` `Q8_0` table at `15.7 MiB` if untied scores higher in Foundry Phase 1; benchmark both on Vast.ai!).
  - `30,522 .. 30,655` (`134` dedicated control & bytecode tokens, padded to `30,656` for `64`-alignment!):
    - Mode & structural framing: `<BOS_PLAN>`, `<BOS_CHAT>`, `<EOS>`, `<ABSTAIN_NO_MATCH>`, `<CITE_0>..<CITE_7>`, `<SCHEMATIC>`, `<BTSP>`, `<STATS>`
    - All `67` tool opcodes: `<OP:recall>`, `<OP:remember>`, `<OP:associate>`, ...
    - Argument tags & session registers: `<ARG:query>`, `<ARG:content>`, `<ARG:src>`, `<ARG:dst>`, `<ARG:link>`, `<ARG:type>`, `<END_OP>`, `<REG:$LAST_SAVED>`, `<REG:$RECALL_0>..<REG:$RECALL_7>`, `<REG:$ACTIVE_EPISODE>`, plus typed `LinkType` & `MemoryType` enum tokens.

### 3.2 Pre-Allocated `BrocaKvCache` (`< 600 KiB` per Slot!)
With `8` layers, `2` KV heads, `head_dim = 64`, `max_gen_len = 256`, and `max_enc_tokens = 1024`:
- **Self-KV Cache:** `8 * 2 * 256 * 64 * 2 (K+V) * 2 bytes (f16)` = **`1.0 MiB`** (or `512 KiB` at `max_gen = 128`).
- **Cross-KV Cache (computed once per turn):** `8 * 2 * 1024 * 64 * 2 * 2 bytes` = **`4.0 MiB`**.
- Lives inside a bounded `2`-slot `BrocaArena` pool — zero per-token heap allocations!

### 3.3 Compile-Time Rust FSM Bytecode Grammar (`fsm.rs`)
During `<BOS_PLAN>` decoding (`max_plan_tokens = 64`, greedy $T = 0.0$):
```rust
pub enum PlanFsmState {
    ExpectOpOrEos { steps_emitted: u8 },             // Only <OP:*> (filtered by verb profile!) or <EOS>
    ExpectArgForOp { op: ToolOp, filled_mask: u16 }, // Only unfilled valid <ARG:*> for `op`, or <END_OP> once required_mask satisfied
    ExpectEnumValue { kind: EnumSlotKind },          // Only valid enum tokens (e.g., 9 LinkTypes)
    ExpectEntityRef,                                 // Only <REG:$*> (filtered to non-empty RelaySession registers!) or WordPiece literal
    InTextArgument { op: ToolOp, arg: ArgId, tok_len: u8 }, // WordPiece tokens until <ARG:*> or <END_OP>
}
```
Before `argmax`, `PlanFsmState::mask_logits(&self, session: &RelaySession, verb: SlmVerb, logits: &mut [f32])` sets all disallowed token IDs in `0..30656` to `f32::NEG_INFINITY`:
- **`cerebro_ask`:** FSM masks out every non-`Read` `<OP:*>` token at `ExpectOpOrEos` — structurally impossible to emit a write tool.
- **Dangling Register Prevention:** `<REG:$LAST_SAVED>` is masked to `-inf` unless `session.last_saved.is_some()`!
- **Max Chain Cap:** At `steps_emitted == 4`, `ExpectOpOrEos` permits only `<EOS>`, guaranteeing bounded sub-50ms execution.

---

## 4. Fusion-in-Decoder Memory Bank Assembly (`<BOS_CHAT>`)

To answer a question in `<BOS_CHAT>` mode (`max_gen_tokens = 128`, greedy or top-$p = 0.90, T = 0.25$):
1. `CerebroCortex` executes the compiled `Read`/`Write` plan (e.g. `recall_readonly` returning top $K \le 5$ memories + active `RecallTrace.topology` / `apical_bursts` + `/stats` summary if requested).
2. Prefix each retrieved snippet (`<= 160` tokens each) with its structural badges (`"[CITE_0 schematic long_term] ..."` or `"[CITE_1 episodic btsp] ..."`) and batch-encode the $K$ snippets through `BertJepaEncoder::encode_tokens_and_cls` (`K <= 5` takes `~25–35 ms` on Zen 5 `AVX512_VNNI` or Radeon 840M `Vulkan`).
3. Concatenate `[H_query ; H_cite_0 ; ... ; H_cite_{K-1} ; H_telemetry_card]` into $M_{\text{enc}} \in \mathbb{R}^{N_{\text{mem}} \times 384}$ ($N_{\text{mem}} \le 896$), add a tiny learned source-segment embedding `seg_emb[slot_idx]` (`Query`, `Cite0..7`, `Telemetry`, `TrajectoryCtx`), pre-compute `Cross-KV` once, and stream decoded tokens over SSE / MCP!
4. Every emitted `<CITE_k>` token maps deterministically back to `retrieved[k].id`, giving 100% verifiable citations with zero hallucinated memory IDs.