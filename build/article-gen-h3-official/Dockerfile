FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-server git curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN mkdir -p /var/run/sshd \
    && echo 'root:root' | chpasswd \
    && sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config \
    && sed -i 's/UsePAM yes/UsePAM no/' /etc/ssh/sshd_config

ARG COMFYUI_COMMIT=d7ccaa84794dd08136aaa27cb9ca005f64444fa9
WORKDIR /workspace/ComfyUI
RUN git clone https://github.com/comfyanonymous/ComfyUI.git . \
    && git checkout "$COMFYUI_COMMIT" \
    && sed -i '/^torch$/d;/^torchvision$/d;/^torchaudio$/d' requirements.txt \
    && uv pip install --system --break-system-packages -r requirements.txt

COPY build/article-gen-h3-official/start.sh /start.sh
COPY build/article-gen-h3-official/verify_weights.py /usr/local/bin/verify_h3_weights.py
COPY build/article-gen-h3-official/image_minimax_h3_image_t2i.json \
    /workspace/ComfyUI/user/default/workflows/image_minimax_h3_image_t2i.json
COPY build/article-gen-h3-official/prompts.json /workspace/h3-official-prompts.json

RUN chmod +x /start.sh \
    && mkdir -p /workspace/ComfyUI/models/diffusion_models \
        /workspace/ComfyUI/models/text_encoders \
        /workspace/ComfyUI/models/vae

EXPOSE 22 8188
ENTRYPOINT ["/bin/bash", "/start.sh"]