#!/usr/bin/env bash
# ==============================================================================
# AGY Sovereign System-1 Orchestrator Deployment Script
# Deploys the full sovereign orchestrator architecture to the host machine.
# ==============================================================================

set -euo pipefail

DEST_DIR="${HOME}/.config/agy/orchestrator"
CONFIG_DIR="${HOME}/.config/agy"
BIN_DIR="${HOME}/.local/bin"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================================="
echo " Deploying AGY Sovereign System-1 Orchestrator"
echo "=========================================================="

# 1. Create directories
echo "[1/7] Creating system directories..."
mkdir -p "${DEST_DIR}" "${CONFIG_DIR}" "${BIN_DIR}" "${DEST_DIR}/tests"

# 2. Copy implementation modules
echo "[2/7] Copying core engine modules to ${DEST_DIR}..."
cp "${SCRIPT_DIR}/"*.py "${DEST_DIR}/"
cp "${SCRIPT_DIR}/requirements.txt" "${DEST_DIR}/"
cp "${SCRIPT_DIR}/tests/"*.py "${DEST_DIR}/tests/"

# Copy baseline configs if not present
if [ ! -f "${CONFIG_DIR}/mcps.json" ] && [ -f "${SCRIPT_DIR}/config/mcps.json" ]; then
    echo "       Installing baseline mcps.json..."
    cp "${SCRIPT_DIR}/config/mcps.json" "${CONFIG_DIR}/mcps.json"
fi

if [ ! -f "${CONFIG_DIR}/env" ] && [ -f "${SCRIPT_DIR}/config/env.example" ]; then
    echo "       Creating ~/.config/agy/env from template (mode 0600)..."
    install -m 600 "${SCRIPT_DIR}/config/env.example" "${CONFIG_DIR}/env"
fi

# 3. Setup Virtual Environment
echo "[3/7] Setting up isolated Python runtime..."
VENV_PATH="${DEST_DIR}/.venv"

# Use uv if available, otherwise python3 -m venv
if command -v uv &>/dev/null; then
    echo "       Using 'uv' to manage virtual environment..."
    uv venv "${VENV_PATH}" --python 3.12 2>/dev/null || uv venv "${VENV_PATH}"
    uv pip install -r "${DEST_DIR}/requirements.txt" --python "${VENV_PATH}/bin/python3"
else
    echo "       Using standard 'python3 -m venv'..."
    python3 -m venv "${VENV_PATH}"
    "${VENV_PATH}/bin/pip" install --upgrade pip
    "${VENV_PATH}/bin/pip" install -r "${DEST_DIR}/requirements.txt"
fi

# Add orchestrator to Python site-packages path
SITE_PACKAGES=$(find "${VENV_PATH}/lib" -maxdepth 2 -type d -name "site-packages" | head -n 1)
if [ -n "${SITE_PACKAGES}" ]; then
    echo "${DEST_DIR}" > "${SITE_PACKAGES}/orchestrator.pth"
fi

# 4. Install Global Launcher Shim
echo "[4/7] Installing global launcher shim at ${BIN_DIR}/agy..."

# Safely handle existing agy binary (never overwrite a real binary without backing up)
if [ -f "${BIN_DIR}/agy" ] && ! grep -q "orchestrator.py" "${BIN_DIR}/agy" 2>/dev/null; then
    echo "       Backing up existing ${BIN_DIR}/agy to ${BIN_DIR}/agy-bin..."
    mv "${BIN_DIR}/agy" "${BIN_DIR}/agy-bin"
    export DETECTED_AGY_ORIGINAL_BIN="${BIN_DIR}/agy-bin"
else
    export DETECTED_AGY_ORIGINAL_BIN="${AGY_ORIGINAL_BIN:-$(which agy-bin 2>/dev/null || echo '')}"
fi

cat << EOF > "${BIN_DIR}/agy"
#!/usr/bin/env bash
# Global Jev System-1 Shim for agy
export AGY_ORIGINAL_BIN="\${AGY_ORIGINAL_BIN:-${DETECTED_AGY_ORIGINAL_BIN}}"
exec "${HOME}/.config/agy/orchestrator/.venv/bin/python3" "${HOME}/.config/agy/orchestrator/orchestrator.py" "\$@"
EOF
chmod +x "${BIN_DIR}/agy"
chmod +x "${DEST_DIR}/agy_handover.py"
ln -sf "${DEST_DIR}/agy_handover.py" "${BIN_DIR}/agy-handover"
chmod +x "${DEST_DIR}/nanogpt_client.py"
ln -sf "${DEST_DIR}/nanogpt_client.py" "${BIN_DIR}/nanogpt-sub"
chmod +x "${DEST_DIR}/ornith_triage.py"
ln -sf "${DEST_DIR}/ornith_triage.py" "${BIN_DIR}/ornith-check"

# 5. Install Global Antigravity Lifecycle Hooks (merge non-destructively)
echo "[5/7] Installing global Antigravity lifecycle hooks..."
mkdir -p "${HOME}/.gemini/config" "${HOME}/.gemini/antigravity-cli"
HOOKS_FILE="${HOME}/.gemini/config/hooks.json"
if [ -f "${HOOKS_FILE}" ]; then
    cp "${HOOKS_FILE}" "${HOOKS_FILE}.bak"
fi
python3 - "${HOOKS_FILE}" "${DEST_DIR}" << 'PYEOF'
import json, os, sys, tempfile
hooks_path, dest_dir = sys.argv[1], sys.argv[2]
data = {}
if os.path.exists(hooks_path):
    try:
        with open(hooks_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            data = loaded
    except Exception:
        data = {}
data["sovereign-orchestrator"] = {
    "PreInvocation": [{"type": "command", "command": f"{dest_dir}/.venv/bin/python3 {dest_dir}/hook_pre_invocation.py", "timeout": 30}],
    "PostInvocation": [{"type": "command", "command": f"{dest_dir}/.venv/bin/python3 {dest_dir}/hook_post_invocation.py", "timeout": 30}],
}
with tempfile.NamedTemporaryFile("w", dir=os.path.dirname(hooks_path), delete=False, encoding="utf-8") as tf:
    json.dump(data, tf, indent=2)
    tmp = tf.name
os.replace(tmp, hooks_path)
PYEOF
ln -sf "${HOOKS_FILE}" "${HOME}/.gemini/antigravity-cli/hooks.json"

# 6. Ensure PATH includes ~/.local/bin
echo "[6/7] Ensuring ~/.local/bin is in PATH..."
for RC_FILE in "${HOME}/.bashrc" "${HOME}/.zshrc"; do
    if [ -f "${RC_FILE}" ]; then
        if ! grep -q 'PATH=.*\.local/bin' "${RC_FILE}"; then
            echo 'export PATH="$HOME/.local/bin:$PATH"' >> "${RC_FILE}"
            echo "       Added PATH export to ${RC_FILE}"
        fi
    fi
done

# 7. Self-Verification
echo "[7/7] Running sovereign verification suite..."
if "${VENV_PATH}/bin/python3" -m unittest discover -s "${DEST_DIR}/tests"; then
    echo "=========================================================="
    echo " Deployment Succeeded! All verification tests passed."
    echo " You can now run 'agy <prompt>' from any directory."
    echo "=========================================================="
else
    echo "Error: Verification tests failed. Review logs above." >&2
    exit 1
fi
