#!/bin/bash
set -euo pipefail

/usr/sbin/sshd
echo "--- SSH started ---"

while IFS= read -r -d '' line; do
    export "$line" || true
done < /proc/1/environ

join_model() {
    local target="$1"
    local expected="$2"
    if [ -f "$target" ]; then
        return
    fi
    if ! compgen -G "${target}.part??" > /dev/null; then
        echo "Missing model parts for $target" >&2
        exit 1
    fi
    echo "--- Joining $target ---"
    cat "${target}".part?? > "$target"
    local actual
    actual="$(stat -c%s "$target")"
    if [ "$actual" -ne "$expected" ]; then
        echo "Size mismatch for $target: $actual != $expected" >&2
        exit 1
    fi
}

if [ "${1:-}" = "verify" ]; then
    echo "--- Verifying baked model parts as a stream ---"
    python3 /usr/local/bin/verify_h3_weights.py --allow-parts
    echo "--- Baked image verification passed ---"
    exit 0
fi

join_model \
    /workspace/ComfyUI/models/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
    20979314802
join_model \
    /workspace/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
    27141342152

echo "--- Verifying baked model weights ---"
python3 /usr/local/bin/verify_h3_weights.py
rm -f /workspace/ComfyUI/models/diffusion_models/*.part?? \
    /workspace/ComfyUI/models/text_encoders/*.part??

cd /workspace/ComfyUI
echo "--- Starting ComfyUI (offline) ---"
exec python3 -u main.py --listen 0.0.0.0 --port 8188 2>&1