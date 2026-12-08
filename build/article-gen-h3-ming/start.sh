#!/bin/bash
set -e

# 1. SSH (needed for Vast.ai debugging).
/usr/sbin/sshd
echo "--- SSH Started ---"

# 2. Forward environment variables from PID 1 (Vast.ai).
echo "--- Uploading variables from /proc/1/environ ---"
for line in $(cat /proc/1/environ | tr '\0' '\n' | grep -v "LS_COLORS"); do
    export "$line" || true
done

# 3. Join model parts locally. This uses no network and leaves each layer <10 GB.
join_model() {
    local target="$1"
    local expected="$2"
    if [ -f "$target" ]; then
        return
    fi
    echo "--- Joining $target ---"
    cat "$target".part?? > "$target"
    local actual
    actual="$(stat -c%s "$target")"
    if [ "$actual" -ne "$expected" ]; then
        echo "Size mismatch for $target: $actual != $expected" >&2
        exit 1
    fi
    rm -f "$target".part??
}

join_model /workspace/ComfyUI/models/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors 20979314802
join_model /workspace/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors 27141342152
join_model /workspace/ComfyUI/models/text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors 19507670525

cd /workspace/ComfyUI

echo "--- Starting ComfyUI ---"
exec python3 -u main.py --listen 0.0.0.0 --port 8188 2>&1