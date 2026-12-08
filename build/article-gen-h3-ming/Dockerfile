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

# 5. Model weights are supplied as separate OCI layer groups by the build
# workflow. The final h3ming tag combines this runtime with both groups.
COPY build/article-gen-h3-ming/start.sh /start.sh
RUN chmod +x /start.sh

EXPOSE 22 8188
ENTRYPOINT ["/bin/bash", "/start.sh"]