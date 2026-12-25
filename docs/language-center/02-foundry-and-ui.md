# RFC-BROCA-02: Two-Phase Vast.ai / Colab Foundry Curriculum & Lucida `"Ask Cortex"` Surfaces

**Target Scripts & Surfaces:** `scripts/foundry/broca/`, `crates/cerebro-api`, `ui-web/`  
**Compute Budget:** `~$4–$9` on Vast.ai `1–2× RTX 5090` (out of `$23.60` balance, with `$100+` Colab Pro/A100 reserve)

---

## 1. Two-Phase Foundry Training Curriculum (`scripts/foundry/broca/`)

Small `32M` decoders fail when trained on tool bytecode and natural English generation from scratch simultaneously without reading fluency, or when trained without unanswerable negative contexts. We separate training into **Phase 1 (Grounded Reading & Abstention)** and **Phase 2 (Execution-Verified 67-Tool Distillation)** while keeping **`BGE-small-en-v1.5` 100% frozen**.

### Phase 1: Noise-Matched Grounded FiD Reading & Abstention Pretrain (`train_broca_phase1_fid.py`)
- **Dataset (`~250k–350k` Permissive Tuples, MIT/Apache/CC-BY-SA):**
  1. **Multi-Passage Technical & General QA (`65%`):** Wikipedia / SQuAD-v2 permissive subsets, Rust stdlib & crate docs, systems RFC summaries, and software architecture Q&A (`1..5` retrieved context chunks $\to$ concise `15–90` token grounded answer with `<CITE_k>` markers).
  2. **Hard-Negative Abstention (`20%` — Anti-Confabulation Core!):** Pair real questions with topically adjacent *wrong* passages (`cosine ~ 0.55–0.72` distractors that lack the answer) or `0` passages. Target output begins with `<ABSTAIN_NO_MATCH>` followed by a brief factual statement of what *is* or *isn't* stored (e.g., *"No stored memory covers X; the closest notes discuss Y `<CITE_0>`."*).
  3. **Structured Telemetry-to-Prose Reading (`15%`):** Key-value system/graph health cards (`memories=1461, unconed_cavities=712, step_count=192, loss=1.419`) $\to$ natural 1–2 sentence status reports.
- **Noise-Matched Encoder Regularization (from Balestriero & LeCun `arXiv:2610.39302` §5.1):**
  Add small isotropic Gaussian jitter ($\sigma_{\text{tok}} \in [0.03, 0.08]$) to frozen `BGE-small` `token_states` during Phase 1 training so `Broca`'s cross-attention generalizes smoothly across `Q8_0` quantization and phrasing shifts instead of memorizing exact float patterns.
- **Optimizer:** `AdamW(lr = 6e-4 -> 6e-5 cosine, weight_decay = 0.05, betas = (0.9, 0.95))`, `bf16`, `clip_grad_norm = 1.0`, ~3 epochs (`~25–35 min` on `2× RTX 5090`).

### Phase 2: Execution-Verified 67-Tool & Multi-Turn Register Distillation (`build_broca_tool_corpus.py` + `train_broca_phase2_joint.py`)
- **Dataset Synthesis (`~75,000` Verified Trajectories via Frontier Teacher + Headless Rust Harness):**
  - Cover **all 67 `CerebroCortex` tools** (`>= 600` diverse utterances per tool, `>= 3,000` each for high-traffic `recall`, `remember`, `associate`, `episode_*`, `store_intention`, `cortex_stats`, `memory_health`, `search_vision`, `ingest_file`, `dream_run`):
    - **40% Single-Op Direct Utterances:** Formal asks, terse CLI shorthand, typos, Norwegian/English mixed dev phrasing, and local SLM relay delegations.
    - **25% Session Coreference Follow-Ups:** Populated `RelaySession` registers (`"link that to the second hit"`, `"mark that intention done"`, `"add this step to the active episode"` $\to$ `$LAST_SAVED`, `$RECALL_1`, `$ACTIVE_EPISODE`).
    - **20% Multi-Step Compound Chains (`2–4` ops):** e.g., recall two topics $\to$ `associate` them; save a procedure $\to$ link `DerivedFrom`; check `memory_health` $\to$ run `$0` `dream_run`.
    - **15% Safety & Ambiguity Guards:** `cerebro_ask` rejecting disguised write instructions; `Guarded` destructive/paid requests triggering dry-run previews + `CONFIRM_PENDING` / `CANCEL_PENDING` turn pairs; underspecified requests emitting `CLARIFY`.
  - **Rust Execution Gate:** Run every synthesized `<BOS_PLAN> ... <EOS>` sequence through a headless `cerebro` bytecode validator + sandboxed in-memory `CerebroCortex` before admitting it into training, capturing the *real* Rust execution output to train the paired `<BOS_CHAT>` response!
- **Joint Training & Export:**
  - Train `Wernicke-1.5M` (cross-entropy on family, opcode, escalate, start/end span pointers, and enum/register heads) and `Broca-32M` (`0.45 * L_plan + 0.45 * L_chat + 0.10 * L_phase1_replay` so Phase 1 reading fluency never regresses!).
  - Pack both models into `64`-byte space-padded `Separated Q8_0` (`cerebro-wernicke-v1.q8.safetensors` `~1.5 MiB` + `cerebro-broca-32m-v1.q8.safetensors` `~34 MiB`) and verify Rust `CPU SIMD` vs. `Vulkan` / `CUDA` logit & greedy-decode parity.

---

## 2. `cerebro-api` Endpoints (`POST /api/relay` & `POST /api/chat`)

Add two clean endpoints to `crates/cerebro-api` sharing the exact `RelayEngine` used by `cerebro-mcp --profile=slm` (honoring `X-Agent-Id` / request `agent_id` fail-closed `VisibilityScope` `D5`):

### 2.1 `POST /api/relay` (Structured JSON for `ApexOS-RS` & Local SLMs)
- **Request:**
  ```json
  {
    "verb": "ask",
    "input": "What did we learn about llvm-sys pinning for CubeCL CUDA?",
    "session_id": "apex-local-1",
    "agent_id": "FORGE",
    "confirm": false,
    "mode": "auto"
  }
  ```
- **Response:**
  ```json
  {
    "status": "ok",
    "engine": "broca_32m",
    "answer": "Pin `llvm-sys` to `231.0.1` in `Cargo.lock` for `cubecl-cuda 0.12.0-pre.4`; `231.0.6` gates `LLVM_InitializeAllAsmParsers` behind `disable-alltargets-init`, breaking `pliron-llvm 0.20.0`.",
    "citations": [
      { "id": "a91f3c02", "memory_type": "procedural", "layer": "long_term", "score": 0.89 }
    ],
    "ops_executed": [
      { "tool": "recall_readonly", "tier": "read", "duration_ms": 12.8 }
    ],
    "pending_confirmation": null,
    "latency_ms": 34.2
  }
  ```

### 2.2 `POST /api/chat` (Server-Sent Events Stream for Lucida Web UI)
Streams incremental typed SSE frames so Lucida renders tool activity and tokens in real time with `0` external LLM keys:
- `event: plan` $\to$ `{"engine":"wernicke_1.5m"|"broca_32m", "ops":[{"tool":"recall_readonly","tier":"read"}]}`
- `event: token` $\to$ `{"t":"Pin "}` ...
- `event: citation` $\to$ `{"index":0, "id":"a91f3c02", "type":"procedural", "preview":"llvm-sys 231.0.1 Lockfile Pin..."}`
- `event: confirm_required` $\to$ `{"summary":"Delete memory 7f21a900 (episodic)?", "session_id":"lucida-web"}`
- `event: done` $\to$ `{"latency_ms":36.4, "tokens":42}`

---

## 3. Lucida Web UI (`ui-web`) — Collapsible `"Ask Cortex"` Console Drawer

In `ui-web/{index.html, style.css, app.js}` (preserving existing Vanilla JS / zero-bundler setup and `J-S5` `/stats` compatibility):
1. **Header Toggle Pill:** Add an `"Ask Cortex · Local"` toggle button + active engine badge (`Broca 32M · Onboard`, `Wernicke 1.5M · Extractive`, or `FTS5 Lite`) in the Lucida top bar.
2. **Slide-Over Console Drawer:**
   - Streaming chat transcript supporting clickable `[#a91f3c02]` memory citation chips that jump/highlight the node directly in Lucida's 3D/2D Memory Graph & Inspector panel!
   - Compact inline **Op Pills** above each reply showing exactly which internal cognitive tools fired (e.g., `recall · 12.4 ms · 3 simplices`).
   - Inline **`[Confirm]` / `[Cancel]` Action Bar** whenever a `Guarded` operation (`forget`, paid `dream_run`) pauses at the blast-radius firewall.
   - Mode selector chip (`Ask (Read-Only)` vs. `Command (Read/Write)`) mapped to `verb: "ask" | "act"` so operators can browse safely or tell the brain `"save a note that..."` / `"run a local $0 dream cycle"` directly from the browser.