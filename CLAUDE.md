# CerebroCortex-RS — Agent Guide Pointer (`CLAUDE.md`)

> **Primary Project Charter Moved to [`GEMINI.md`](GEMINI.md).**

This repository now follows the Launchpad-RS / Antigravity (`agy`) Gemini garden standard. Whether you are running in Antigravity (`agy`), Claude Code, or another agent harness, load these canonical files before making changes:

1. **[`GEMINI.md`](GEMINI.md)** — Live project operating charter (`agent_id = "FORGE"`), 6-crate workspace map, two-brain workstation topology, verification gates, and self-evolutionary rules.
2. **[`docs/CHARTER.md`](docs/CHARTER.md)** — Binding architectural, security, licensing, Micro-JEPA, Layer-5, topology, pure-Rust inference, Platonic Stiefel hub, and onboard `Wernicke-1.5M` + `Broca-32M` Language Center decisions (`D1`–`D20`).
3. **[`docs/gotchas.md`](docs/gotchas.md)** — Failure-earned sharp edges and subsystem invariants (grep before editing!).
4. **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Cognitive math (ACT-R, FSRS, spreading activation, Layer-5 gating, flag-complex topology, Stiefel Procrustes bridges), `cerebro-infer` SIMD/Vulkan/CUDA substrate, SQLite schema, 9 engines, 8-phase Dream engine, 67-tool MCP contract, and `--profile=slm` / `"Ask Cortex"` Language Center.
5. **[`BACKLOG.md`](BACKLOG.md)** — Active trunk-based PR slice ledger (`S0..S2d` + `J0..J4` + `L0..L4` + `T0..T3` + `I0..I4` + `P0..P4` + `B0..B5`).

### Deployment & Credentials Note

- **Pi 5 Target (`arm64`, Debian trixie):** Build natively on the Pi (`cargo build --release -p cerebro-mcp`, ~2 min; stop any running binary before `cp` to avoid `"text file busy"`).
- **Environment & Secrets:** Runtime secrets and tokens live strictly in `0600` root-owned env files (`/etc/cerebro/env` or `/etc/agentd/env`) — never commit credentials or local `.claude/*.local.json` files to git.
- **Backups:** Always run `./scripts/backup-cerebro.sh --tag <label>` before schema migrations, live DB sweeps, or binary swaps.
