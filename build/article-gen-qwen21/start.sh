#!/bin/bash
set -euo pipefail

while IFS= read -r -d '' line; do
    export "$line" || true
done < /proc/1/environ

# SSH is key-only. Nothing is baked in; the key arrives at runtime.
if [ -n "${SSH_PUBLIC_KEY:-}" ]; then
    mkdir -p /root/.ssh
    chmod 700 /root/.ssh
    printf '%s\n' "$SSH_PUBLIC_KEY" >> /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
fi

/usr/sbin/sshd
echo "--- SSH started (key-only) ---"

if [ "${1:-}" = "verify" ]; then
    echo "--- Verifying baked Qwen Image 2.1 Turbo weights ---"
    python3 /usr/local/bin/verify_qwen21_weights.py
    echo "--- Baked image verification passed ---"
    exit 0
fi

cd /workspace/ComfyUI
echo "--- Starting ComfyUI (offline) ---"
exec python3 -u main.py --listen 0.0.0.0 --port 8188
