# Contributing to CerebroCortex-RS

Read [`GEMINI.md`](GEMINI.md), [`docs/CHARTER.md`](docs/CHARTER.md), [`docs/gotchas.md`](docs/gotchas.md), and [`ARCHITECTURE.md`](ARCHITECTURE.md) before opening a PR.

---

## Core Contracts (`docs/CHARTER.md` `D1`–`D20`)

- **Sacred 67-Tool MCP Surface & Optional `--profile=slm` Relay (`D3`, `D20`):** `cerebro-mcp` speaks newline-delimited JSON-RPC 2.0 (`"2024-11-05"`). `stdout` is strictly reserved for JSON-RPC frames; all `tracing` output goes to `stderr`. Default `--profile=full` exposes all 67 canonical tools; `--profile=slm` (`CEREBRO_MCP_PROFILE=slm`) exposes the 3-verb SLM relay (`cerebro_ask`, `cerebro_save`, `cerebro_act`) backed by `cerebro::ops` (`ExecMode` + `38/17/12` Blast-Radius Firewall).
- **Single-File SQLite Truth (`D1`, `D2`):** SQLite (`WAL` + `busy_timeout`) is the single source of truth; `memory_vectors` (`sqlite-vec` with `distance_metric=cosine`) and `petgraph` are derived caches.
- **Commercial-Safe Pure-Rust Core (`D7`, `D8`, `D18`, `D19`):** Core crates (`cerebro-infer`, `cerebro`, `cerebro-mcp`, `cerebro-api`, `cerebro-cli`) are MIT-licensed with zero C++ ONNX Runtime / OpenSSL dependencies (`Separated Q8_0` `mmap` SIMD + opt-in `CubeCL` `vulkan`/`cuda` inference, pure-Rust `f64` One-Sided Jacobi Thin SVD Stiefel bridges, and `reqwest` `rustls-tls`). `ui-slint` (`cerebro-ui`) is an isolated desktop observatory binary outside workspace `default-members`.
- **Honest Degrades (`D4`):** Empty `CEREBRO_EMBED_MODEL=""` (or `--no-default-features` without `embeddings`) degrades cleanly to FTS5-only (~23 MB RSS); missing GPU drivers fall back cleanly (`CUDA -> Vulkan -> CpuSimd`); missing LLM keys skip LLM dream phases honestly while running all algorithmic phases.

---

## Branch & PR Discipline

1. **One slice = one branch off freshly-fetched `origin/main`** (`feat/...`, `fix/...`, `refactor/...`, `chore/...`, `docs/...`). Never commit directly to `main`, and never stack PRs onto another feature branch.
2. **Docs travel with code.** Update `ARCHITECTURE.md`, `docs/CHARTER.md`, and `docs/gotchas.md` in the same PR as any behavioral or wire change.
3. **Zero spend in tests.** Paid cloud LLM/VLM calls never auto-fire from `cargo test`.

---

## Verification Gate

Every PR must pass offline with zero warnings (matching `.github/workflows/ci.yml`):

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo check -p cerebro --no-default-features --locked
```

To regenerate Python activation parity fixtures (requires `../CerebroCortex` checked out alongside):

```bash
PYTHONPATH=../CerebroCortex/src python3 scripts/gen_activation_fixtures.py
```

---

## Local Binary Sync & Deployment

- Run `./scripts/backup-cerebro.sh --tag <label>` before schema migrations or live DB sweeps.
- Run `./scripts/install-local.sh` after changing `cerebro-mcp`, `cerebro-api`, or `cerebro` so `target/release/` and `~/.local/bin/` stay aligned (`--system` also updates `/usr/local/bin/` and restarts `cerebro-api.service` on `127.0.0.1:8765`).
- Systemd HTTP service unit lives at [`deploy/cerebro-api.service`](deploy/cerebro-api.service) (`127.0.0.1:8765`); `cerebro-mcp` runs as an stdio child of `agy` or `agentd`, never as a standalone `StandardInput=null` service.
