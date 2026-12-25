# RFC-BROCA-00: Onboard Wernicke + Broca Language Center & SLM Relay (`CHARTER.md` `D20`)

**Status:** Pre-Flight / Phase H Blueprint (Grounded on `main` post-`PR #66`)  
**Target Workspace:** `CerebroCortex-RS` (`crates/cerebro-infer`, `crates/cerebro`, `crates/cerebro-mcp`, `crates/cerebro-api`, `ui-web`)  
**License Invariant:** `100% MIT OR Apache-2.0` Cleanroom Provenance (`CHARTER.md` `D7`)

---

## 1. Problem & Architectural Thesis

Frontier coding agents (`1M` context models) easily absorb `CerebroCortex-RS`'s full **67-tool MCP catalog** (`~18,000–25,000` schema tokens). Small self-hosted models (`0.8B–8B` parameters running locally via `ApexOS-RS`, `Ollama`, or `llama.cpp` on laptops and SBCs) suffer two compounding penalties:
1. **Prompt Prefill & Routing Collapse:** Spending `~22k` tokens on 67 JSON schemas exhausts KV-cache RAM, slows prefill on edge/UMA hardware, and degrades tool-selection accuracy.
2. **Result Payload Pollution:** Raw multi-kilobyte `MemoryNode` + `RecallTrace` JSON arrays overwhelm small working windows.

At the same time, human operators inspecting a live `CerebroCortex-RS` brain in **Lucida (`ui-web`)** currently need an external cloud/local LLM configured just to ask natural-language questions about stored memories, cavities, or health metrics.

### The Flip: Cognitive Pre-Processing + Tiny Onboard Language Center
Because `CerebroCortex-RS` already performs retrieval (`sqlite-vec` + `FTS5`), multi-turn trajectory prediction (`Thalamus` + `Micro-JEPA` `D15`), dendritic surprise & apical goal ranking (`Layer-5` `D16`), structural abstraction (`Simplicial & Cavity Topology` `D17`), and omni-modal Stiefel projection (`Platonic Hub` `D19`) in pure Rust, **an onboard language model does not need world knowledge in its weights**.

By tapping the **already-`mmap`'d `BGE-small-en-v1.5` encoder** (`45.78 MiB`, `12.24 ms` on Zen 5), we add a stacked, two-stage pure-Rust language center inside `crates/cerebro-infer`:
- **Stage 1 — `Wernicke-1.5M` (`~1.5 MiB` `Q8_0`, Non-LLM Reflex):** Hierarchical intent router + UTF-8 token-span pointer network + enum slot classifiers + Maximal Marginal Relevance (MMR) extractive sentence synthesizer. Executes ~80% of single-tool operations in **`< 1 ms` incremental CPU time** with zero autoregressive generation (ideal for Pi Zero 2W / headless edge fallback).
- **Stage 2 — `Broca-32M` (`~34 MiB` `Q8_0`, Fusion-in-Decoder Cross-Attending Micro-LM):** `8`-layer `dim = 512`, `8Q / 2KV` Grouped-Query Attention (`head_dim = 64`), `RMSNorm`, `SwiGLU`, `1D RoPE` causal decoder cross-attending directly over frozen `BGE-small` token matrices (`[Query ; Top-K Retrieved Memories ; Brain Telemetry]`). Compiles multi-step tool chains under a **compile-time Rust FSM logit mask** (`<MODE:PLAN>`) and streams grounded conversational answers + honest abstentions (`<MODE:CHAT>`) at **`600–1,200+ tok/s` on Zen 5** and **`200–350+ tok/s` on Raspberry Pi 5**.

---

## 2. Preserving `CHARTER.md` `D3`: Dual MCP Profiles (`full` vs. `slm`)

`CHARTER.md` `D3` locks the canonical 67-tool MCP surface. Phase H preserves `D3` 100% by making profile selection explicit at `cerebro-mcp` startup (`--profile=full|slm` or `CEREBRO_MCP_PROFILE=full|slm`, defaulting to `full`):

| MCP Profile | Tool Count | Schema Token Cost | Target Caller | Exposed MCP Tools |
| :--- | :---: | :---: | :--- | :--- |
| **`full` (Default)** | **`67` tools** | `~22,000` tokens | Frontier coding/research agents (`FORGE`, Claude, Gemini, 27B+ w/ large context) | Exact existing 67-tool schema (`0` drift on `D3` contract tests). |
| **`slm` (Opt-In)** | **`3` tools** | **`~210` tokens (`-99%`)** | Small local models (`0.8B–8B`), `ApexOS` lightweight daemons, voice/chat bots | **`cerebro_ask`**, **`cerebro_save`**, **`cerebro_act`** |

### Exact 3-Verb `--profile=slm` Tool Contracts
1. **`cerebro_ask` (`Read`-Only Firewall Guaranteed):**
   - *Input:* `{ "question": string, "session_id"?: string, "agent_id"?: string, "detail"?: "concise" | "extractive" | "structured" }`
   - *Behavior:* Routes exclusively to read-only internal operations (`recall`, `search_vision`, `cortex_stats`, `memory_health`, `graph_neighbors`, `list_episodes`, `list_intentions`, `get_schema_sources`). **Hard-blocked in Rust from mutating SQLite or `GraphStore` even on adversarial prompt injection.**
   - *Output:* Concise grounded synthesis (`30–90` tokens), cited `[MemoryId]` chips, and structured key hits.
2. **`cerebro_save` (`Write`-Additive Only):**
   - *Input:* `{ "note": string, "hint"?: string, "session_id"?: string, "agent_id"?: string }`
   - *Behavior:* Infers `MemoryType` (`Episodic | Semantic | Procedural | Prospective | Affective`), `salience`, `tags`, `visibility`, or `ingest_file` path via `Wernicke` pointer/enum heads, commits via `CerebroCortex::remember` / `store_intention`, updates `$LAST_SAVED` in `RelaySession`, and returns a 1-line confirmation receipt.
3. **`cerebro_act` (`Write` + `Guarded` Firewall):**
   - *Input:* `{ "instruction": string, "confirm"?: boolean, "session_id"?: string, "agent_id"?: string }`
   - *Behavior:* Compiles single or multi-step operational chains (`associate`, `episode_start/step/end`, `update_memory`, `complete_intention`, `$0` `dream_run`, etc.). If the compiled plan touches any **`Guarded`** operation and `confirm != true`, execution halts before mutation and returns a deterministic dry-run preview + confirmation token.

---

## 3. Deterministic Session Coreference (`RelaySession` Register Table)

Small models must never be trusted to memorize or re-type raw UUIDs/hex memory IDs across turns. `CerebroCortex` (or a thin `RelayEngine` wrapper on `Arc<CerebroCortex>`) maintains an LRU-bounded (`cap = 64`, TTL `2h`) in-memory `RelaySession` map keyed by `(VisibilityScope, session_id)`:

```rust
pub struct RelaySession {
    pub session_id: String,
    pub last_recalled: Vec<MemoryId>,        // $RECALL_0 .. $RECALL_7 (most recent top-k)
    pub last_saved: Option<MemoryId>,        // $LAST_SAVED
    pub active_episode: Option<MemoryId>,    // $ACTIVE_EPISODE
    pub last_intentions: Vec<MemoryId>,      // $INTENT_0 .. $INTENT_3
    pub pending_guarded: Option<PendingPlan>,// Holds dry-run AST awaiting `confirm: true`
    pub turn_summaries: VecDeque<String>,    // Rolling 3-turn micro-context (<= 96 tokens)
    pub updated_at: Instant,
}
```

When a caller says *"Link the second result as causal to what I just saved"*, `Wernicke` / `Broca` simply emits symbolic register opcodes:
`<OP:associate> <SRC:$RECALL_1> <DST:$LAST_SAVED> <LINK:Causal> <W:0.85>`
Rust resolves `$RECALL_1` and `$LAST_SAVED` directly against `RelaySession` and enforces `VisibilityScope` read/write ownership (`CHARTER.md` `D5`) before touching storage.

---

## 4. Three-Tier Blast-Radius Firewall (`Read | Write | Guarded`)

Every one of the 67 internal `CerebroCortex` operations is statically classified in Rust (`ToolSafetyTier`):

1. **`ToolSafetyTier::Read` (Allowed in `cerebro_ask`, `cerebro_act`, and Lucida Chat):**
   - `recall` / `recall_readonly`, `search_vision`, `get_memory`, `list_memories`, `graph_neighbors`, `cortex_stats`, `memory_health`, `list_episodes`, `get_episode`, `list_intentions`, `get_schema_sources`, `dream_status` / `dream_reports`, etc.
2. **`ToolSafetyTier::Write` (Allowed in `cerebro_save`, `cerebro_act`, and Lucida Chat; Blocked in `cerebro_ask`):**
   - `remember`, `associate`, `update_memory` (non-destructive append/metadata/salience), `episode_start`, `episode_add_step`, `episode_end`, `store_intention`, `complete_intention`, `record_procedure_outcome`, `ingest_file` (within workspace/allowed path policy), and **`dream_run` with `max_llm_calls == 0`** (`$0` local consolidation).
3. **`ToolSafetyTier::Guarded` (Hard-Wall Preview Unless `confirm == true`):**
   - `delete_memory` / `forget`, `purge` / bulk prune, visibility downgrade/escalation across scopes (`Private -> Shared`), **`dream_run` with `max_llm_calls > 0`** (paid external API spend), and external VLM `describe_image` when cloud provider is active.
   - *Enforcement:* Enforced in the Rust bytecode executor **after** `Wernicke`/`Broca` planning—meaning even a jailbroken or misrouted `Broca` logit sequence cannot bypass the wall.

---

## 5. Graceful Hardware & Offline Degradation (`CHARTER.md` `D4`, `D10`)

| Runtime Asset State | Active Mode | Behavior |
| :--- | :--- | :--- |
| `--no-default-features` / `CEREBRO_EMBED_MODEL=""` (`23 MB` Nano) | **Rule + FTS5 Lite** | Keyword verb parser + FTS5 search + MMR card templates (`0` neural RAM). |
| `BGE-small` + `cerebro-wernicke-v1` (`+1.5 MiB` `mmap`) | **Wernicke Reflex** | Full neural 67-tool routing + UTF-8 span pointers + extractive MMR & telemetry briefings (`~13 ms`). |
| `BGE-small` + `Wernicke-1.5M` + `cerebro-broca-32m-v1` (`+35.5 MiB` `mmap`) | **Full Wernicke + Broca** | Compound multi-step bytecode execution + streaming natural-language answers in `--profile=slm` & Lucida `"Ask Cortex"`. |