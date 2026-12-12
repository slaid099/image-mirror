#!/bin/bash
set -euo pipefail

/usr/sbin/sshd
echo "--- SSH started ---"

while IFS= read -r -d '' line; do
    export "$line" || true
done < /proc/1/environ

if [ "${1:-}" = "verify" ]; then
    echo "--- Verifying baked Qwen Image 2.1 Turbo weights ---"
    python3 /usr/local/bin/verify_qwen21_weights.py
    echo "--- Baked image verification passed ---"
    exit 0
fi

cd /workspace/ComfyUI
echo "--- Starting ComfyUI (offline) ---"
exec python3 -u main.py --listen 0.0.0.0 --port 8188
