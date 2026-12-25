use std::sync::Arc;

use anyhow::Result;
use cerebro::CerebroCortex;
use tracing::info;

mod dispatch;
mod tools;
mod transport;

use dispatch::McpProfile;
use transport::{Frame, StdioTransport};

/// Parse `--profile=full|slm` / `--profile full|slm` from CLI args, falling back to
/// `CEREBRO_MCP_PROFILE=full|slm` and defaulting strictly to `McpProfile::Full` (`CHARTER.md` `D3`, `D20`).
fn resolve_mcp_profile_from_args_and_env(args: &[String]) -> Result<McpProfile> {
    let mut cli_val: Option<&str> = None;
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(v) = a.strip_prefix("--profile=") {
            cli_val = Some(v);
        } else if a == "--profile" {
            let next = args
                .get(i + 1)
                .ok_or_else(|| anyhow::anyhow!("--profile requires a value (full|slm)"))?;
            cli_val = Some(next.as_str());
            i += 1;
        }
        i += 1;
    }

    if let Some(raw) = cli_val {
        return McpProfile::parse(raw);
    }
    if let Ok(env_raw) = std::env::var("CEREBRO_MCP_PROFILE") {
        let trimmed = env_raw.trim();
        if !trimmed.is_empty() {
            return McpProfile::parse(trimmed);
        }
    }
    Ok(McpProfile::Full)
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr) // MCP uses stdout for JSON-RPC; logs go to stderr
        .init();

    let raw_args: Vec<String> = std::env::args().collect();
    let profile = resolve_mcp_profile_from_args_and_env(&raw_args)?;
    let config = cerebro::config::Config::from_env()?;
    let brain = Arc::new(CerebroCortex::new(config).await?);

    info!(profile = ?profile, "cerebro-mcp starting");

    let mut transport = StdioTransport::new();
    let mut initialized = false;

    loop {
        let msg = match transport.read().await {
            Err(e) => {
                tracing::error!("transport IO error: {e}");
                break;
            }
            Ok(Frame::Eof) => {
                if !initialized {
                    info!("cerebro-mcp: stdin closed before initialize");
                }
                break;
            }
            Ok(Frame::ParseError(e)) => {
                tracing::warn!("dropping malformed JSON-RPC frame: {e}");
                transport.write(&dispatch::parse_error()).await?;
                continue;
            }
            Ok(Frame::Oversized { bytes }) => {
                tracing::warn!("dropping oversized JSON-RPC frame ({bytes} bytes > cap)");
                transport.write(&dispatch::parse_error()).await?;
                continue;
            }
            Ok(Frame::Value(v)) => v,
        };

        if let Some(resp) =
            dispatch::handle_frame_with_profile(&mut initialized, msg, Arc::clone(&brain), profile)
                .await
        {
            transport.write(&resp).await?;
        }
    }

    info!("cerebro-mcp exiting");
    Ok(())
}
