FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1

# 1. System dependencies and SSH.
RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-server git curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 2. uv (repository convention).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# 3. SSH is key-only. No password is baked into the image: the public key is
# supplied at runtime through SSH_PUBLIC_KEY or a mounted authorized_keys file.
RUN mkdir -p /var/run/sshd /root/.ssh && \
    chmod 700 /root/.ssh && \
    touch /root/.ssh/authorized_keys && \
    chmod 600 /root/.ssh/authorized_keys && \
    sed -i -E 's/^#?PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config && \
    sed -i -E 's/^#?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config && \
    sed -i -E 's/^#?PubkeyAuthentication.*/PubkeyAuthentication yes/' /etc/ssh/sshd_config && \
    sed -i -E 's/^#?KbdInteractiveAuthentication.*/KbdInteractiveAuthentication no/' /etc/ssh/sshd_config && \
    sed -i 's/^UsePAM yes/UsePAM no/' /etc/ssh/sshd_config

# 4. ComfyUI v0.47.4 at the pinned commit. Torch stays 2.9.1+cu128 from the
# base image: only the torch lines are removed from requirements. The pinned
# requirements install comfy-kitchen==0.2.42 and comfy-aimdo==0.6.0; reinstalling
# them explicitly keeps the pair fixed if the file ever drifts.
ARG COMFYUI_COMMIT=d7ccaa84794dd08136aaa27cb9ca005f64444fa9
WORKDIR /workspace/ComfyUI
RUN git clone https://github.com/comfyanonymous/ComfyUI.git . \
    && git checkout "$COMFYUI_COMMIT" \
    && sed -i '/^torch$/d;/^torchvision$/d;/^torchaudio$/d' requirements.txt \
    && uv pip install --system --break-system-packages -r requirements.txt \
    && uv pip install --system --break-system-packages \
        "comfy-kitchen==0.2.42" "comfy-aimdo==0.6.0" "av>=17.1.0" \
    && python3 -c "import torch; assert torch.__version__.startswith('2.9.1+cu128'), torch.__version__"

# 5. Model directories.
RUN mkdir -p /workspace/ComfyUI/models/diffusion_models \
        /workspace/ComfyUI/models/text_encoders \
        /workspace/ComfyUI/models/vae

# 6. Exactly three weights, one layer per file, all below the GHCR layer limit.
# The revision is pinned so the bytes match the verified sizes and digests.
WORKDIR /workspace/ComfyUI/models
ARG QWEN_IMAGE_REVISION=aacf31a6d48e707f352ecba714cee0680da3479b

RUN curl -fL --retry 5 --retry-all-errors \
    -o diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors \
    "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/${QWEN_IMAGE_REVISION}/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"

RUN curl -fL --retry 5 --retry-all-errors \
    -o text_encoders/qwen3vl_8b_int8_convrot.safetensors \
    "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/${QWEN_IMAGE_REVISION}/text_encoders/qwen3vl_8b_int8_convrot.safetensors"

RUN curl -fL --retry 5 --retry-all-errors \
    -o vae/qwen_image_2.1_vae_bf16.safetensors \
    "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/${QWEN_IMAGE_REVISION}/vae/qwen_image_2.1_vae_bf16.safetensors"

# 7. Runtime assets and the weight gate. A bad download never becomes a
# publishable image.
COPY build/article-gen-qwen21/start.sh /start.sh
COPY build/article-gen-qwen21/verify_weights.py /usr/local/bin/verify_qwen21_weights.py
COPY build/article-gen-qwen21/image_qwen21_turbo_t2i.json \
    /workspace/ComfyUI/user/default/workflows/image_qwen21_turbo_t2i.json

RUN chmod +x /start.sh \
    && python3 /usr/local/bin/verify_qwen21_weights.py

WORKDIR /workspace/ComfyUI
EXPOSE 22 8188
ENTRYPOINT ["/bin/bash", "/start.sh"]
