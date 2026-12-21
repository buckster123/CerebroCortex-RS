use std::sync::Arc;

use anyhow::Result;
use cerebro::CerebroCortex;
use tracing::info;

mod dispatch;
mod tools;
mod transport;

use transport::{Frame, StdioTransport};

/// cerebro-mcp — MCP-over-stdio server exposing the CerebroCortex tool surface:
/// 67 advertised tools, all functional (the last Tier-7 stub, ingest_file,
/// landed with the ingestion port).
/// Drop-in replacement for `python -m cerebrocortex.mcp` in plugins.toml.
#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr) // MCP uses stdout for JSON-RPC; logs go to stderr
        .init();

    let config = cerebro::config::Config::from_env()?;
    let brain = Arc::new(CerebroCortex::new(config).await?);

    info!("cerebro-mcp starting");

    let mut transport = StdioTransport::new();
    let mut initialized = false;

    // Main dispatch loop (C-RS-006: reject non-handshake calls until `initialize`
    // has succeeded; handling `initialize` inside the loop lets clients that probe
    // newer discovery methods like `server/discover` before falling back to
    // `initialize` complete the handshake cleanly).
    loop {
        let msg = match transport.read().await {
            // Genuine IO error on stdin — the stream is gone; stop serving.
            Err(e) => {
                tracing::error!("transport IO error: {e}");
                break;
            }
            // Clean client disconnect.
            Ok(Frame::Eof) => {
                if !initialized {
                    info!("cerebro-mcp: stdin closed before initialize");
                }
                break;
            }
            // CB-010: a single malformed frame is NOT fatal. Log, reply with a
            // JSON-RPC -32700 parse error, and keep the daemon alive for the
            // next frame instead of taking the whole memory subsystem down.
            Ok(Frame::ParseError(e)) => {
                tracing::warn!("dropping malformed JSON-RPC frame: {e}");
                transport.write(&dispatch::parse_error()).await?;
                continue;
            }
            // CB-029: an oversized frame is dropped (its tail already drained
            // to the next boundary) — bounded memory, daemon stays alive.
            Ok(Frame::Oversized { bytes }) => {
                tracing::warn!("dropping oversized JSON-RPC frame ({bytes} bytes > cap)");
                transport.write(&dispatch::parse_error()).await?;
                continue;
            }
            Ok(Frame::Value(v)) => v,
        };

        if let Some(resp) = dispatch::handle_frame(&mut initialized, msg, Arc::clone(&brain)).await
        {
            transport.write(&resp).await?;
        }
    }

    info!("cerebro-mcp exiting");
    Ok(())
}
