#!/usr/bin/env bash
# ─── AWARESPAN Production Node Installer ─────────────────────────────────────
# Project: AWARESPAN
# Tagline: Awareness Without Boundaries.
# Official problem statement: An AI-Powered Safety Device.
# Contact: awarespan@bchbenjamin.in
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CURRENT_USER="${SUDO_USER:-$(whoami)}"
CURRENT_HOME=$(getent passwd "${CURRENT_USER}" | cut -d: -f6)

echo "============================================================"
echo " AWARESPAN Edge Node Installation System"
echo " Awareness Without Boundaries."
echo "============================================================"
echo "Target User:     ${CURRENT_USER}"
echo "User Home:       ${CURRENT_HOME}"
echo "Repository Root: ${REPO_ROOT}"

# 1. Check OS and Architecture
OS_NAME=$(uname -s)
ARCH=$(uname -m)
echo "Platform:        ${OS_NAME} ${ARCH}"

if [[ "${OS_NAME}" != "Linux" ]]; then
    echo "WARNING: AWARESPAN production nodes are designed for Linux (Debian / Raspberry Pi OS)."
fi

# 2. System Packages (Debian/Ubuntu/Raspberry Pi OS)
if command -v apt-get >/dev/null 2>&1; then
    echo "Checking system package prerequisites..."
    sudo apt-get update -qq || true
    sudo apt-get install -y -qq python3-venv python3-pip git curl libopenblas-dev libgl1 libglib2.0-0 >/dev/null || true
fi

# 3. Setup Persistent Directories
echo "Setting up persistent system directories..."
sudo mkdir -p /var/lib/awarespan /var/log/awarespan /var/lock/awarespan
sudo chown -R "${CURRENT_USER}:${CURRENT_USER}" /var/lib/awarespan /var/log/awarespan /var/lock/awarespan
mkdir -p "${REPO_ROOT}/state" "${REPO_ROOT}/logs" "${REPO_ROOT}/shared/models"

# 4-5. Reuse the CPython 3.11 environment created by the unified setup wizard.
VENV_PATH="${REPO_ROOT}/.venv"
PYTHON_EXEC="${VENV_PATH}/bin/python"
if [[ ! -x "${PYTHON_EXEC}" ]]; then
    echo "Missing prepared Python environment: ${PYTHON_EXEC}" >&2
    echo "Run ./scripts/setup.sh before installing systemd services." >&2
    exit 2
fi
PYTHON_MINOR="$("${PYTHON_EXEC}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "${PYTHON_MINOR}" != "3.11" && "${PYTHON_MINOR}" != "3.12" ]]; then
    echo "AWARESPAN requires CPython 3.11 or 3.12; found ${PYTHON_MINOR}. Re-run ./scripts/setup.sh." >&2
    exit 2
fi
echo "Using the prepared Python environment: ${PYTHON_EXEC} (CPython ${PYTHON_MINOR})"

# 6. Use the one repository-root configuration shared by all AWARESPAN components.
ENV_TARGET="${AWARESPAN_ENV_FILE:-${REPO_ROOT}/.env}"
if [[ ! -f "${ENV_TARGET}" && "${ENV_TARGET}" == "${REPO_ROOT}/.env" ]]; then
    for legacy_env in \
        "${CURRENT_HOME}/.config/awarespan/node.env" \
        "${CURRENT_HOME}/.awarespan/node.env" \
        "/etc/awarespan/node.env" \
        "/var/lib/awarespan/node.env" \
        "${CURRENT_HOME}/edge-ai/.env"; do
        if [[ -f "${legacy_env}" ]]; then
            cp "${legacy_env}" "${ENV_TARGET}"
            echo "Migrated existing operator configuration into ${ENV_TARGET}."
            break
        fi
    done
fi
if [[ ! -f "${ENV_TARGET}" && -f "${REPO_ROOT}/.env.example" ]]; then
    cp "${REPO_ROOT}/.env.example" "${ENV_TARGET}"
    echo "Created initial configuration from ${REPO_ROOT}/.env.example."
fi
if [[ -f "${ENV_TARGET}" ]]; then
    chmod 600 "${ENV_TARGET}"
    "${PYTHON_EXEC}" "${REPO_ROOT}/scripts/merge_env.py" "${ENV_TARGET}"
else
    echo "Missing ${ENV_TARGET}; run scripts/setup.sh first." >&2
    exit 2
fi

# Ensure the node-hosted volunteer portal is available to the gateway.
if [[ ! -s "${REPO_ROOT}/static/volunteer/index.html" ]]; then
    echo "Building the node-hosted volunteer portal..."
    "${REPO_ROOT}/scripts/build-volunteer-portal.sh"
fi

# 7. Configure and Deploy Systemd Services
if command -v systemctl >/dev/null 2>&1 && [[ -d "/run/systemd/system" ]]; then
    echo "Configuring systemd service definitions..."
    SYSTEMD_DIR="${REPO_ROOT}/deployment/systemd"

    # Temporary rendering directory
    TMP_SYSTEMD=$(mktemp -d)
    ENV_TARGET_ESCAPED="$(printf '%s' "${ENV_TARGET}" | sed 's/[\\&|]/\\&/g')"
    for service_file in "${SYSTEMD_DIR}"/*.service "${SYSTEMD_DIR}"/*.timer; do
        if [[ -f "${service_file}" ]]; then
            base_name=$(basename "${service_file}")
            sed \
                -e "s|%USER%|${CURRENT_USER}|g" \
                -e "s|%WORKDIR%|${REPO_ROOT}|g" \
                -e "s|%PYTHON%|${PYTHON_EXEC}|g" \
                -e "s|%ENV_FILE%|${ENV_TARGET_ESCAPED}|g" \
                "${service_file}" > "${TMP_SYSTEMD}/${base_name}"
            
            echo "Installing ${base_name} to /etc/systemd/system/..."
            sudo cp "${TMP_SYSTEMD}/${base_name}" "/etc/systemd/system/${base_name}"
        fi
    done
    rm -rf "${TMP_SYSTEMD}"

    # Sudoers configuration for unprivileged service restarts by auto-updater
    echo "Installing updater sudoers policy..."
    SYSTEMCTL_BIN="$(command -v systemctl)"
    sudo mkdir -p /etc/sudoers.d
    sudo bash -c "echo '${CURRENT_USER} ALL=(ALL) NOPASSWD: ${SYSTEMCTL_BIN} restart awarespan-node.service, ${SYSTEMCTL_BIN} restart awarespan-power-monitor.service, ${SYSTEMCTL_BIN} restart awarespan-updater.service, ${SYSTEMCTL_BIN} daemon-reload' > /etc/sudoers.d/awarespan"
    sudo chmod 0440 /etc/sudoers.d/awarespan

    if command -v getenforce >/dev/null 2>&1 && [[ "$(getenforce 2>/dev/null || true)" == "Enforcing" ]]; then
        echo "NOTE: SELinux is Enforcing (e.g. Fedora). If systemd units fail to execute from ${REPO_ROOT},"
        echo "      run the workstation profile with ./scripts/setup.sh --profile linux or relabel with:"
        echo "      sudo chcon -R -t bin_t \"${VENV_PATH}/bin\""
    fi

    echo "Reloading systemd daemon..."
    sudo systemctl daemon-reload

    echo "Enabling and starting AWARESPAN services..."
    sudo systemctl enable --now awarespan-updater.timer
    sudo systemctl enable --now awarespan-power-monitor.service
    sudo systemctl enable --now awarespan-node.service

    echo "Training and the optional Telegram bot are not installed or started on production nodes."
    echo "All systemd units read the shared configuration file: ${ENV_TARGET}"
fi

# 8. Set execute permissions on scripts
chmod +x "${REPO_ROOT}/scripts"/*.sh

echo "============================================================"
echo " Installation completed successfully!"
echo "============================================================"
"${REPO_ROOT}/scripts/status.sh" || true
