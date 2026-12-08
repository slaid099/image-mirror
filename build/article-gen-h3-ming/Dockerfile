FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

# 1. System dependencies and SSH.
RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-server git curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 2. uv (repository convention).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# 3. SSH root:root.
RUN mkdir -p /var/run/sshd && \
    echo 'root:root' | chpasswd && \
    sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config && \
    sed -i 's/UsePAM yes/UsePAM no/' /etc/ssh/sshd_config

# 4. ComfyUI v0.47.4: H3 requires >=0.45.0, Ming 0.2 requires a recent build.
WORKDIR /workspace/ComfyUI
RUN git clone --depth 1 --branch v0.47.4 https://github.com/comfyanonymous/ComfyUI.git . \
    && sed -i '/^torch$/d;/^torchvision$/d;/^torchaudio$/d' requirements.txt \
    && uv pip install --system --break-system-packages -r requirements.txt

# 5. Official ComfyUI model files, pinned to immutable repository revisions.
# Files over 8 GiB are split into separate layers (GHCR layer limit) and joined
# by start.sh at container startup. Prompt expander/enhancer weights are absent.
WORKDIR /workspace/ComfyUI/models
RUN mkdir -p diffusion_models text_encoders vae

# MiniMax H3: DiT, 20,979,314,802 bytes in three parts.
RUN curl -fL --range 0-8589934591 \
    -o diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors.part00 \
    "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/a70325ac34ca5c0c83df578bb5e02237460c1d8d/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors" \
    && test "$(stat -c%s diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors.part00)" -eq 8589934592
RUN curl -fL --range 8589934592-17179869183 \
    -o diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors.part01 \
    "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/a70325ac34ca5c0c83df578bb5e02237460c1d8d/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors" \
    && test "$(stat -c%s diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors.part01)" -eq 8589934592
RUN curl -fL --range 17179869184-20979314801 \
    -o diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors.part02 \
    "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/a70325ac34ca5c0c83df578bb5e02237460c1d8d/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors" \
    && test "$(stat -c%s diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors.part02)" -eq 3799445618

# MiniMax H3: Qwen3-VL text encoder, 27,141,342,152 bytes in four parts.
RUN curl -fL --range 0-8589934591 \
    -o text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part00 \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
    && test "$(stat -c%s text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part00)" -eq 8589934592
RUN curl -fL --range 8589934592-17179869183 \
    -o text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part01 \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
    && test "$(stat -c%s text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part01)" -eq 8589934592
RUN curl -fL --range 17179869184-25769803775 \
    -o text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part02 \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
    && test "$(stat -c%s text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part02)" -eq 8589934592
RUN curl -fL --range 25769803776-27141342151 \
    -o text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part03 \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
    && test "$(stat -c%s text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part03)" -eq 1371538376

RUN curl -fL -o vae/minimax_h3_image_vae_fp16.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/a70325ac34ca5c0c83df578bb5e02237460c1d8d/vae/minimax_h3_image_vae_fp16.safetensors" \
    && test "$(stat -c%s vae/minimax_h3_image_vae_fp16.safetensors)" -eq 1168505312

# Ming Image 0.2 Design: diffusion model.
RUN curl -fL -o diffusion_models/ming_image_0.2_design_int8_convrot.safetensors \
    "https://huggingface.co/Comfy-Org/Ming-Image/resolve/6d403d8d73dcad7de33d60c856ceeb1e6a90e591/diffusion_models/ming_image_0.2_design_int8_convrot.safetensors" \
    && test "$(stat -c%s diffusion_models/ming_image_0.2_design_int8_convrot.safetensors)" -eq 6175239953

# Ming Image 0.2 Design: text encoder, 19,507,670,525 bytes in three parts.
RUN curl -fL --range 0-8589934591 \
    -o text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors.part00 \
    "https://huggingface.co/Comfy-Org/Ming-Image/resolve/6d403d8d73dcad7de33d60c856ceeb1e6a90e591/text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors" \
    && test "$(stat -c%s text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors.part00)" -eq 8589934592
RUN curl -fL --range 8589934592-17179869183 \
    -o text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors.part01 \
    "https://huggingface.co/Comfy-Org/Ming-Image/resolve/6d403d8d73dcad7de33d60c856ceeb1e6a90e591/text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors" \
    && test "$(stat -c%s text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors.part01)" -eq 8589934592
RUN curl -fL --range 17179869184-19507670524 \
    -o text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors.part02 \
    "https://huggingface.co/Comfy-Org/Ming-Image/resolve/6d403d8d73dcad7de33d60c856ceeb1e6a90e591/text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors" \
    && test "$(stat -c%s text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors.part02)" -eq 2327801341

RUN curl -fL -o vae/ming_image_vae_bf16.safetensors \
    "https://huggingface.co/Comfy-Org/Ming-Image/resolve/6d403d8d73dcad7de33d60c856ceeb1e6a90e591/vae/ming_image_vae_bf16.safetensors" \
    && test "$(stat -c%s vae/ming_image_vae_bf16.safetensors)" -eq 253816696

# 6. Startup: join model parts locally, then start SSH and ComfyUI.
WORKDIR /workspace/ComfyUI
COPY build/article-gen-h3-ming/start.sh /start.sh
RUN chmod +x /start.sh

EXPOSE 22 8188
ENTRYPOINT ["/bin/bash", "/start.sh"]