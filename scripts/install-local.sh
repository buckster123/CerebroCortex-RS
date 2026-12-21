#!/usr/bin/env bash
# scripts/install-local.sh — Build and atomically sync local CerebroCortex-RS binaries
#
# Usage:
#   ./scripts/install-local.sh --check              # Show SHA-256 alignment across target/, ~/.local/bin, /usr/local/bin
#   ./scripts/install-local.sh [--with-ui]          # Build --release & atomically sync ~/.local/bin/
#   ./scripts/install-local.sh --system [--with-ui] # Also sync /usr/local/bin/ via sudo & restart cerebro-api.service
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECK_ONLY=0
WITH_UI=0
INSTALL_SYSTEM=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)   CHECK_ONLY=1; shift ;;
        --with-ui) WITH_UI=1; shift ;;
        --system)  INSTALL_SYSTEM=1; shift ;;
        -h|--help)
            sed -n '2,8p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown option: $1 (try --help)" >&2
            exit 2
            ;;
    esac
done

BINS=("cerebro-mcp" "cerebro-api" "cerebro")
if [[ "${WITH_UI}" -eq 1 ]]; then
    BINS+=("cerebro-ui")
fi

print_alignment() {
    echo "=== CerebroCortex-RS Binary SHA-256 Alignment ==="
    for bin in "cerebro-mcp" "cerebro-api" "cerebro" "cerebro-ui"; do
        local any=0
        for dir in "${REPO_ROOT}/target/release" "${HOME}/.local/bin" "/usr/local/bin"; do
            local p="${dir}/${bin}"
            if [[ -f "${p}" ]]; then
                if [[ "${any}" -eq 0 ]]; then
                    echo "[${bin}]"
                    any=1
                fi
                printf "  %s  %s\n" "$(sha256sum "${p}" | awk '{print substr($1,1,16)}')" "${p}"
            fi
        done
    done
}

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    print_alignment
    exit 0
fi

PKGS=(-p cerebro-mcp -p cerebro-api -p cerebro-cli)
if [[ "${WITH_UI}" -eq 1 ]]; then
    PKGS+=(-p ui-slint)
fi

echo "Building release binaries (${BINS[*]})..."
cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release --locked "${PKGS[@]}"

mkdir -p "${HOME}/.local/bin"
for bin in "${BINS[@]}"; do
    src="${REPO_ROOT}/target/release/${bin}"
    dst="${HOME}/.local/bin/${bin}"
    tmp="${dst}.new.$$"
    install -m 0755 "${src}" "${tmp}"
    mv -f "${tmp}" "${dst}"
done
echo "Synced ${BINS[*]} -> ${HOME}/.local/bin/"

if [[ "${INSTALL_SYSTEM}" -eq 1 ]]; then
    echo "Syncing ${BINS[*]} -> /usr/local/bin/ (sudo)..."
    for bin in "${BINS[@]}"; do
        src="${REPO_ROOT}/target/release/${bin}"
        dst="/usr/local/bin/${bin}"
        tmp="${dst}.new.$$"
        sudo install -m 0755 "${src}" "${tmp}"
        sudo mv -f "${tmp}" "${dst}"
    done
    if systemctl is-active --quiet cerebro-api.service; then
        echo "Restarting cerebro-api.service..."
        sudo systemctl restart cerebro-api.service
        systemctl is-active --quiet cerebro-api.service
        echo "cerebro-api.service is active."
    fi
fi

print_alignment
