#!/usr/bin/env bash
# Read-only field telemetry snapshot helper for CerebroCortex-RS.
# Queries `cortex_stats` from the local `cerebro-mcp` binary (mmap-backed zero-embed fast query)
# and prints a ready-to-paste Markdown row for `README.md` (plus optional `--write-site` update
# to `site/telemetry.json` for GitHub Pages).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${CEREBRO_DATA_DIR:-/home/andre/Projects/CerebroCortex/data}"
MODEL_DIR="${CEREBRO_MODEL_DIR:-$HOME/.cache/cerebro-models}"
EMBED_MODEL="${CEREBRO_EMBED_MODEL:-BAAI/bge-small-en-v1.5}"
VISION_MODE="${CEREBRO_VISION_MODE:-platonic}"
BIN="${CEREBRO_MCP_BIN:-$REPO_ROOT/target/release/cerebro-mcp}"
MILESTONE="Field Snapshot"
NOTE="Routine telemetry check"
WRITE_SITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --nano) EMBED_MODEL=""; shift ;;
    --milestone) MILESTONE="$2"; shift 2 ;;
    --note) NOTE="$2"; shift 2 ;;
    --write-site) WRITE_SITE=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--data-dir DIR] [--nano] [--milestone LABEL] [--note TEXT] [--write-site]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x "$BIN" ]]; then
  echo "error: release binary not found at $BIN (run: cargo build --release -p cerebro-mcp)" >&2
  exit 1
fi

RAW_OUT="$(
  printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"cortex_stats","arguments":{}}}\n' \
    | CEREBRO_DATA_DIR="$DATA_DIR" \
      CEREBRO_MODEL_DIR="$MODEL_DIR" \
      CEREBRO_EMBED_MODEL="$EMBED_MODEL" \
      CEREBRO_VISION_MODE="$VISION_MODE" \
      "$BIN" 2>/dev/null \
    | tail -n 1
)"

python3 -I - "$RAW_OUT" "$MILESTONE" "$NOTE" "$WRITE_SITE" "$REPO_ROOT/site/telemetry.json" <<'PY'
import datetime, json, math, pathlib, sys

frame = json.loads(sys.argv[1])
milestone, note, write_site, site_path = sys.argv[2], sys.argv[3], int(sys.argv[4]), pathlib.Path(sys.argv[5])
stats = json.loads(frame["result"]["content"][0]["text"])

today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

mems = stats.get("total_memories", 0)
links = stats.get("total_links", 0)
models = stats.get("jepa", {}).get("models", [])
assoc = next((m for m in models if m.get("model_key") == "associative_v1"), None)
bridges = [
    {
        "model_key": m.get("model_key"),
        "arch_version": m.get("arch_version"),
        "in_dim": m.get("in_dim"),
        "out_dim": m.get("embed_dim"),
        "heldout_cosine": round(float(m.get("heldout_cosine", 0.0)), 5),
        "matched_decoder_sigma": round(float(m.get("matched_decoder_sigma", 0.0)), 5),
        "step_count": m.get("step_count", 0),
        "blob_kib": round(m.get("blob_bytes", 0) / 1024.0, 1),
    }
    for m in models
    if m.get("arch_version") == 4
]

if assoc:
    steps = assoc.get("step_count", 0)
    ema_loss = assoc.get("ema_loss", 0.0)
    mu = assoc.get("ema_surprise", 0.0)
    std = math.sqrt(max(0.0, assoc.get("var_surprise", 0.0)))
    blob_mib = round(assoc.get("blob_bytes", 0) / (1024 * 1024), 2)
    loss_str = f"`{ema_loss:.3f}` (EMA)"
    surp_str = f"`{mu:.3f} ± {std:.3f}`"
else:
    steps, ema_loss, mu, std, blob_mib = 0, 0.0, 0.0, 0.0, 0.0
    loss_str = "`—`"
    surp_str = "`—`"

l5 = stats.get("l5", {})
nascent = l5.get("nascent_spines", 0)
mature = l5.get("mature_rem_spines", 0)
btsp = l5.get("btsp_memories", 0)
rpe = l5.get("rpe_alerts", 0)

row = (
    f"| `{today}` | {milestone} | `{mems:,}` / `{links:,}` | `{steps}` | "
    f"{loss_str} | {surp_str} | `{nascent}` / `{mature}` | `{btsp}` / `{rpe}` | {note} |"
)
print("\n# Paste into README.md -> Rolling Colony Brain Field Log:")
print(row)

if write_site and site_path.exists():
    doc = json.loads(site_path.read_text())
    doc["updated_at"] = now_iso
    doc["latest_brain"]["total_memories"] = mems
    doc["latest_brain"]["total_links"] = links
    doc["latest_brain"]["by_type"] = stats.get("by_type", {})
    doc["latest_brain"]["jepa"].update({
        "step_count": steps,
        "batch_loss": round(ema_loss, 3),
        "ema_loss": round(ema_loss, 3),
        "ema_surprise": round(mu, 3),
        "std_surprise": round(std, 3),
        "blob_mib": blob_mib,
        "procedure_outcomes": stats.get("jepa", {}).get("procedure_outcomes", 0),
    })
    doc["latest_brain"]["l5"] = {
        "enabled": bool(l5.get("enabled", True)),
        "nascent_spines": nascent,
        "mature_rem_spines": mature,
        "btsp_memories": btsp,
        "rpe_alerts": rpe,
    }
    if "topology" in stats:
        doc["latest_brain"]["topology"] = stats["topology"]
    if "platonic" in stats:
        doc["latest_brain"]["platonic"] = stats["platonic"]
    doc["latest_brain"]["stiefel_bridges"] = bridges

    new_entry = {
        "date": today,
        "milestone": milestone,
        "memories": mems,
        "links": links,
        "jepa_steps": steps,
        "batch_loss": round(ema_loss, 3),
        "ema_loss": round(ema_loss, 3),
        "surprise": f"{mu:.3f} ± {std:.3f}",
        "spines": f"{nascent} / {mature}",
        "btsp_rpe": f"{btsp} / {rpe}",
        "note": note,
    }
    history = [
        h for h in doc.get("history", [])
        if not (h.get("date") == today and h.get("milestone") == milestone)
    ]
    history.append(new_entry)
    doc["history"] = history
    site_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(f"\n# Updated {site_path}")
PY
