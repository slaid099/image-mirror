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

# Join the split DiT and text encoder (GHCR layer limit) before ComfyUI starts.
for model in \
    diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
    text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors; do
    base="/workspace/ComfyUI/models/$model"
    if [ -f "$base.part00" ]; then
        echo "--- Joining $model ---"
        cat "$base".part?? > "$base.tmp"
        mv "$base.tmp" "$base"
        rm -f "$base".part??
    fi
done

cd /workspace/ComfyUI
echo "--- Starting ComfyUI (offline) ---"
exec python3 -u main.py --listen 0.0.0.0 --port 8188 2>&1
