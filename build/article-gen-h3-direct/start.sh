#!/bin/bash
set -euo pipefail

# Forward environment variables from PID 1 (Vast.ai and docker run -e).
while IFS= read -r -d '' line; do
    # shellcheck disable=SC2163 # the line itself is a KEY=value assignment
    export "$line" || true
done < /proc/1/environ

# `verify` checks the baked part streams without joining them and without a GPU.
if [ "${1:-}" = "verify" ]; then
    echo "--- Verifying baked MiniMax H3 Direct INT8 weights ---"
    python3 /usr/local/bin/verify_h3_weights.py --allow-parts
    echo "--- Baked image verification passed ---"
    exit 0
fi

# SSH is key-only. Nothing is baked in; the key arrives at runtime.
if [ -n "${SSH_PUBLIC_KEY:-}" ]; then
    mkdir -p /root/.ssh
    chmod 700 /root/.ssh
    printf '%s\n' "$SSH_PUBLIC_KEY" >> /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
fi

/usr/sbin/sshd
echo "--- SSH started (key-only) ---"

# One-time local join of the split DiT and text encoder. The helper verifies the
# joined bytes, removes the parts and never downloads anything.
echo "--- Joining and verifying baked MiniMax H3 Direct INT8 weights ---"
python3 /usr/local/bin/verify_h3_weights.py --join-parts

cd /workspace/ComfyUI
echo "--- Starting ComfyUI (offline) ---"
exec python3 -u main.py --listen 0.0.0.0 --port 8188 2>&1
