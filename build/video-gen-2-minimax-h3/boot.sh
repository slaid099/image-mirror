#!/bin/bash
# MiniMax H3 universal boot path.
#
# Modes:
#   boot (default)  entrypoint: join weights, SSH (optional), ComfyUI, preflight
#   onstart         Vast.ai onstart command: same, but ComfyUI is detached and
#                   the command returns once 8188 answers and preflight passed
#   preflight       check the live ComfyUI schema and the baked model set
#   verify          offline verification of the baked parts and composition
#
# The explicit `onstart` mode exists because a Vast template may replace the
# image entrypoint with its own /.launch script. The instance's onstart field
# can always run `bash /opt/h3/boot.sh onstart`, whatever the entrypoint is.
set -uo pipefail

PYTHON=/opt/conda/bin/python3
H3_HOME=/opt/h3
COMFYUI=/workspace/ComfyUI
PORT=8188
LOG_DIR=/var/log/h3
LOG="$LOG_DIR/comfyui.log"

log() {
    printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

forward_env() {
    # Vast.ai and docker run -e pass variables through PID 1.
    if [ -r /proc/1/environ ]; then
        while IFS= read -r -d '' line; do
            # shellcheck disable=SC2163 # the line itself is KEY=value
            export "$line" || true
        done < /proc/1/environ
    fi
}

comfy_ready() {
    "$PYTHON" -c 'import sys, urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:8188/", timeout=5) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)' >/dev/null 2>&1
}

prepare_ssh() {
    mkdir -p /run/sshd /root/.ssh
    chmod 700 /root/.ssh
    touch /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    if [ -n "${SSH_PUBLIC_KEY:-}" ]; then
        printf '%s\n' "$SSH_PUBLIC_KEY" >> /root/.ssh/authorized_keys
    fi
    ssh-keygen -A >/dev/null 2>&1 || log "warning: ssh-keygen -A failed"
    if /usr/sbin/sshd; then
        log "SSH started (key-only)"
    else
        log "warning: sshd failed to start; continuing without SSH"
    fi
}

join_weights() {
    log "joining and verifying baked MiniMax H3 weights"
    if ! "$PYTHON" "$H3_HOME/verify_weights.py" --join-parts; then
        log "fatal: the baked weight join failed; ComfyUI is not started"
        return 1
    fi
    return 0
}

start_comfy() {
    mkdir -p "$LOG_DIR" "$COMFYUI/output"
    cd "$COMFYUI" || return 1
    "$PYTHON" -u main.py --listen 0.0.0.0 --port 8188 >>"$LOG" 2>&1 &
    COMFY_PID=$!
    log "ComfyUI started as pid $COMFY_PID, log $LOG"
    return 0
}

start_comfy_detached() {
    mkdir -p "$LOG_DIR" "$COMFYUI/output"
    cd "$COMFYUI" || return 1
    setsid "$PYTHON" -u main.py --listen 0.0.0.0 --port 8188 \
        >>"$LOG" 2>&1 </dev/null &
    COMFY_PID=$!
    disown || true
    log "ComfyUI detached as pid $COMFY_PID, log $LOG"
    return 0
}

wait_ready() {
    for _ in $(seq 1 180); do
        if comfy_ready; then
            log "ComfyUI answers on 8188"
            return 0
        fi
        if [ -n "${COMFY_PID:-}" ] && ! kill -0 "$COMFY_PID" 2>/dev/null; then
            log "fatal: ComfyUI exited before answering; see $LOG"
            tail -n 40 "$LOG" || true
            return 1
        fi
        sleep 2
    done
    log "fatal: ComfyUI did not answer on 8188 in time; see $LOG"
    tail -n 40 "$LOG" || true
    return 1
}

run_preflight() {
    if "$PYTHON" "$H3_HOME/preflight.py"; then
        log "preflight passed"
        return 0
    fi
    log "warning: preflight failed; inspect the log above"
    return 1
}

boot_prepare() {
    forward_env
    prepare_ssh
    join_weights
}

case "${1:-boot}" in
    verify)
        log "verifying baked MiniMax H3 video weights"
        "$PYTHON" "$H3_HOME/verify_weights.py" --allow-parts || exit 1
        "$PYTHON" "$H3_HOME/verify_image.py" || exit 1
        log "baked image verification passed"
        exit 0
        ;;
    preflight)
        forward_env
        exec "$PYTHON" "$H3_HOME/preflight.py"
        ;;
    onstart)
        boot_prepare || exit 1
        if comfy_ready; then
            log "ComfyUI already answers on 8188"
            run_preflight
            exit $?
        fi
        start_comfy_detached || exit 1
        wait_ready || exit 1
        run_preflight || exit 1
        log "onstart finished; ComfyUI keeps running in the background"
        exit 0
        ;;
    boot | *)
        boot_prepare || exit 1
        start_comfy || exit 1
        trap 'kill "$COMFY_PID" 2>/dev/null || true' TERM INT
        wait_ready || exit 1
        run_preflight || exit 1
        wait "$COMFY_PID"
        exit $?
        ;;
esac
