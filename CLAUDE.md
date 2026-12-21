# CerebroCortex-RS — Agent Guide Pointer (`CLAUDE.md`)

> **Primary Project Charter Moved to [`GEMINI.md`](GEMINI.md).**

This repository now follows the Launchpad-RS / Antigravity (`agy`) Gemini garden standard. Whether you are running in Antigravity (`agy`), Claude Code, or another agent harness, load these canonical files before making changes:

1. **[`GEMINI.md`](GEMINI.md)** — Live project operating charter (`agent_id = "FORGE"`), 5-crate workspace map, two-brain workstation topology, verification gates, and self-evolutionary rules.
2. **[`docs/CHARTER.md`](docs/CHARTER.md)** — Binding architectural, security, licensing, and Micro-JEPA decisions (`D1`–`D15`).
3. **[`docs/gotchas.md`](docs/gotchas.md)** — Failure-earned sharp edges and subsystem invariants (grep before editing!).
4. **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Cognitive math (ACT-R, FSRS, spreading activation), SQLite schema, 9 engines, 8-phase Dream engine, and 67-tool MCP contract.
5. **[`BACKLOG.md`](BACKLOG.md)** — Active trunk-based PR slice ledger (`S0..S2d` review remediation + `J0..J4` Micro-JEPA rollout).

### Deployment & Credentials Note

- **Pi 5 Target (`arm64`, Debian trixie):** Build natively on the Pi (`cargo build --release -p cerebro-mcp`, ~2 min; stop any running binary before `cp` to avoid `"text file busy"`).
- **Environment & Secrets:** Runtime secrets and tokens live strictly in `0600` root-owned env files (`/etc/cerebro/env` or `/etc/agentd/env`) — never commit credentials or local `.claude/*.local.json` files to git.
- **Backups:** Always run `./scripts/backup-cerebro.sh --tag <label>` before schema migrations, live DB sweeps, or binary swaps.
