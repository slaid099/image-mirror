# The two published profiles share this runtime. ``full`` bakes T2V, I2V and
# R2V; ``lite`` bakes only T2V and I2V. The selected name is validated, then
# written to /opt/h3/profile and to the image label below, so boot, preflight,
# verify and the registry helpers never have to guess from the environment.
FROM alpine:3.21 AS h3-workflows
ARG H3_PROFILE=full
COPY build/video-gen-2-minimax-h3/workflows/api/ /opt/h3/workflows/
COPY build/video-gen-2-minimax-h3/workflows/api-r2v/ /opt/h3/workflows-r2v/
RUN case "$H3_PROFILE" in \
        full) cp /opt/h3/workflows-r2v/*.json /opt/h3/workflows/ ;; \
        lite) ;; \
        *) echo "unknown H3_PROFILE=$H3_PROFILE" >&2; exit 1 ;; \
    esac \
    && rm -rf /opt/h3/workflows-r2v \
    && test "$(find /opt/h3/workflows -name '*.json' | wc -l)" -eq \
        "$([ "$H3_PROFILE" = full ] && echo 9 || echo 6)"

FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime
ARG H3_PROFILE=full

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    H3_WORKFLOWS=/opt/h3/workflows

# 1. System dependencies and SSH.
RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-server git curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 2. uv (repository convention), pinned to the release and its immutable
# multi-platform index digest (resolved from the read-only GHCR manifest).
COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /uvx /usr/local/bin/

# 3. SSH is key-only. No password and no key are baked into the image: the
# public key arrives at runtime through SSH_PUBLIC_KEY.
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
# requirements install comfy-kitchen==0.2.42, comfy-aimdo==0.6.0 and
# av>=17.1.0; installing them explicitly keeps the triple fixed if the file
# ever drifts. Runtime imports the native MiniMax H3 video nodes.
ARG COMFYUI_COMMIT=d7ccaa84794dd08136aaa27cb9ca005f64444fa9
WORKDIR /workspace/ComfyUI
RUN git clone https://github.com/comfyanonymous/ComfyUI.git . \
    && git checkout "$COMFYUI_COMMIT" \
    && sed -i '/^torch$/d;/^torchvision$/d;/^torchaudio$/d' requirements.txt \
    && uv pip install --system --break-system-packages -r requirements.txt \
    && uv pip install --system --break-system-packages \
        "comfy-kitchen==0.2.42" "comfy-aimdo==0.6.0" "av>=17.1.0" \
    && /opt/conda/bin/python3 -c "import torch; assert torch.__version__.startswith('2.9.1+cu128'), torch.__version__"

# 5. Model directories only: the weights arrive as separate OCI layers appended
# by merge_minimax_h3.py. ComfyUI's sample input image and output placeholder
# are removed so the image bakes no media.
RUN mkdir -p /workspace/ComfyUI/models/diffusion_models \
        /workspace/ComfyUI/models/text_encoders \
        /workspace/ComfyUI/models/vae \
        /workspace/ComfyUI/models/loras \
        /workspace/ComfyUI/input \
        /workspace/ComfyUI/output \
        /opt/h3/workflows \
        /var/log/h3 \
    && rm -rf /workspace/ComfyUI/input/* /workspace/ComfyUI/output/*

# 6. Boot path and runtime assets: the explicit onstart/boot script, the
# preflight and schema checks, the weight gate, the static image checker, the
# profile contract, the profile's API-format workflows and their node contract.
# No prompts, no seeds, no scenes, no reference images.
COPY build/video-gen-2-minimax-h3/start.sh /start.sh
COPY build/video-gen-2-minimax-h3/boot.sh /opt/h3/boot.sh
COPY build/video-gen-2-minimax-h3/preflight.py build/video-gen-2-minimax-h3/h3_profile.py /opt/h3/
COPY build/video-gen-2-minimax-h3/validate_workflows.py /opt/h3/validate_workflows.py
COPY build/video-gen-2-minimax-h3/verify_weights.py /opt/h3/verify_weights.py
COPY build/video-gen-2-minimax-h3/verify_image.py /opt/h3/verify_image.py
COPY --from=h3-workflows /opt/h3/workflows/ /opt/h3/workflows/
COPY build/video-gen-2-minimax-h3/WORKFLOWS.md /opt/h3/WORKFLOWS.md

LABEL dev.slaid098.minimax-h3.profile="$H3_PROFILE"

RUN case "$H3_PROFILE" in full|lite) ;; \
        *) echo "unknown H3_PROFILE=$H3_PROFILE" >&2; exit 1 ;; \
    esac \
    && printf '%s\n' "$H3_PROFILE" > /opt/h3/profile \
    && chmod +x /start.sh /opt/h3/boot.sh \
    && /opt/conda/bin/python3 -c "import glob, json; [json.load(open(path)) for path in glob.glob('/opt/h3/workflows/*.json')]" \
    && /opt/conda/bin/python3 /opt/h3/verify_image.py \
        --profile "$H3_PROFILE" --require-marker \
        --skip-runtime --skip-weights --skip-workspace \
    && bash -n /start.sh && bash -n /opt/h3/boot.sh

WORKDIR /workspace/ComfyUI
EXPOSE 22 8188
ENTRYPOINT ["/bin/bash", "/start.sh"]
