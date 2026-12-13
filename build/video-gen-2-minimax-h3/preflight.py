#!/usr/bin/env python3
"""Check the live ComfyUI schema and the baked MiniMax H3 model set.

``boot.sh`` runs this after ComfyUI answers on 8188 and CI runs it against the
CPU instance. It fails closed when a native node, a model file or the audio
branch of the workflows is missing. Nothing is generated and no GPU is needed.

``--skip-models`` drops only the loader-option check. CI mounts the streamed
weight parts read-only, which ComfyUI cannot list as models until the boot path
joins them; those bytes are verified separately by ``verify_weights.py``.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")

MODEL_CHECKS = (
    ("UNETLoader", "unet_name",
     "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    ("UNETLoader", "unet_name",
     "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
    ("CLIPLoader", "clip_name",
     "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
    ("VAELoader", "vae_name",
     "minimax_h3_video_vae_int8_convrot.safetensors"),
    ("VAELoader", "vae_name",
     "minimax_h3_audio_vae_fp32.safetensors"),
    ("LoraLoaderModelOnly", "lora_name",
     "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),
    ("LoraLoaderModelOnly", "lora_name",
     "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"),
    ("LoraLoaderModelOnly", "lora_name",
     "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"),
    ("LoraLoaderModelOnly", "lora_name",
     "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"),
)

NODE_CHECKS = (
    "UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly",
    "MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo", "BasicGuider",
    "KSamplerSelect", "BasicScheduler", "RandomNoise", "SamplerCustomAdvanced",
    "VAEDecode", "VAEDecodeAudio", "CreateVideo", "SaveVideo",
)


def _inputs(node_info):
    """Return the required and optional inputs of one node schema."""
    payload = node_info.get("input", {})
    return {
        **payload.get("required", {}),
        **payload.get("optional", {}),
    }


def _options(spec):
    """Return the combo options of one input spec, or an empty list."""
    if not isinstance(spec, list) or not spec:
        return []
    if isinstance(spec[0], list):
        return [option for option in spec[0] if isinstance(option, str)]
    options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    values = options.get("options")
    return [value for value in values or [] if isinstance(value, str)]


def check_models(info):
    """Return every pinned model that a loader does not offer."""
    errors = []
    for node, field, filename in MODEL_CHECKS:
        if node not in info:
            errors.append(f"{node}: node is not registered")
            continue
        inputs = _inputs(info[node])
        if field not in inputs:
            errors.append(f"{node}: input {field} is missing")
            continue
        if filename not in _options(inputs[field]):
            errors.append(f"{node}: {filename} is not selectable")
    return errors


def check_schema(info):
    """Return every missing native node or audio/format contract."""
    errors = []
    for node in NODE_CHECKS:
        if node not in info:
            errors.append(f"{node}: node is not registered")
    if "CLIPLoader" in info:
        types = _options(_inputs(info["CLIPLoader"]).get("type", []))
        if "minimax" not in types:
            errors.append("CLIPLoader: the minimax encoder type is missing")
    if "MiniMaxH3ImageToVideo" in info:
        inputs = _inputs(info["MiniMaxH3ImageToVideo"])
        for field in ("prompt", "first_frame", "last_frame"):
            if field not in inputs:
                errors.append(f"MiniMaxH3ImageToVideo: input {field} is missing")
    if "MiniMaxH3ReferenceToVideo" in info:
        inputs = _inputs(info["MiniMaxH3ReferenceToVideo"])
        if "prompt" not in inputs:
            errors.append("MiniMaxH3ReferenceToVideo: input prompt is missing")
        if "ref_images" not in inputs and "ref_images" not in json.dumps(inputs):
            errors.append("MiniMaxH3ReferenceToVideo: ref_images is missing")
        if "ref_image_size" not in inputs:
            errors.append("MiniMaxH3ReferenceToVideo: ref_image_size is missing")
    if "SaveVideo" in info:
        inputs = _inputs(info["SaveVideo"])
        format_spec = inputs.get("format")
        if format_spec is None:
            errors.append("SaveVideo: the format input is missing")
        else:
            rendered = json.dumps(format_spec)
            if "auto" not in rendered:
                errors.append("SaveVideo: the auto format is missing")
            if "codec" not in rendered:
                errors.append("SaveVideo: the nested codec input is missing")
    if "CreateVideo" in info:
        inputs = _inputs(info["CreateVideo"])
        if "audio" not in inputs:
            errors.append("CreateVideo: the audio input is missing")
    if "VAEDecodeAudio" in info and "VAELoader" in info:
        if "vae" not in _inputs(info["VAEDecodeAudio"]):
            errors.append("VAEDecodeAudio: the vae input is missing")
    return errors


def main():
    """Fetch the live schema, run both checks and fail closed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=COMFY_URL)
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="skip the loader-option check (weight parts are not joined yet)",
    )
    args = parser.parse_args()
    base_url = args.url.rstrip("/")
    try:
        stats = json.loads(
            urllib.request.urlopen(f"{base_url}/system_stats", timeout=30).read()
        )
    except (OSError, urllib.error.HTTPError) as exc:
        print(f"FAIL system_stats: {exc}", flush=True)
        return 1
    system = stats.get("system", {})
    print(
        f"ComfyUI {system.get('comfyui_version', '?')} on "
        f"{system.get('os', '?')}, python {system.get('python_version', '?')}",
        flush=True,
    )
    info = {}
    for node in NODE_CHECKS:
        try:
            payload = json.loads(urllib.request.urlopen(
                f"{base_url}/object_info/{node}", timeout=60
            ).read())
        except (OSError, urllib.error.HTTPError) as exc:
            print(f"FAIL object_info/{node}: {exc}", flush=True)
            return 1
        info.update(payload)
    errors = check_schema(info)
    if not args.skip_models:
        errors = errors + check_models(info)
    if errors:
        for error in errors:
            print(f"FAIL {error}", flush=True)
        return 1
    print("All MiniMax H3 nodes and model files are available.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
