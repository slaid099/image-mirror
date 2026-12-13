#!/usr/bin/env python3
"""Check the live ComfyUI schema and the baked MiniMax H3 model set.

``boot.sh`` runs this after ComfyUI answers on 8188 and CI runs it against the
CPU instance. It fails closed when a native node, a model file or the audio
branch of the selected profile is missing. Nothing is generated and no GPU is
needed.

The model and node sets come from ``h3_profile.py``. Lite does not require the
R2V config or its native reference class, because it bakes neither the three
ref2va parts nor the two ref2v LoRAs; the shared ComfyUI runtime may still
register ``MiniMaxH3ReferenceToVideo`` and that is not an error.

``--skip-models`` drops only the loader-option check. CI mounts the streamed
weight parts read-only, which ComfyUI cannot list as models until the boot path
joins them; those bytes are verified separately by ``verify_weights.py``.
"""

import argparse
import json
import os
import urllib.error
import urllib.request

import h3_profile

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")

MODEL_INPUTS = {
    "diffusion_models": ("UNETLoader", "unet_name"),
    "text_encoders": ("CLIPLoader", "clip_name"),
    "vae": ("VAELoader", "vae_name"),
    "loras": ("LoraLoaderModelOnly", "lora_name"),
}

BASE_NODE_CHECKS = (
    "UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly",
    "MiniMaxH3ImageToVideo", "BasicGuider", "KSamplerSelect", "BasicScheduler",
    "RandomNoise", "SamplerCustomAdvanced", "VAEDecode", "VAEDecodeAudio",
    "CreateVideo", "SaveVideo",
)


def model_checks(contract=None):
    """Return the loader/field/filename checks of the selected profile."""
    contract = contract or h3_profile.profile()
    checks = []
    for relative in contract.weights:
        directory, filename = relative.split("/", 1)
        node, field = MODEL_INPUTS[directory]
        checks.append((node, field, filename))
    return tuple(checks)


def node_checks(contract=None):
    """Return the native nodes the selected profile's workflows need."""
    contract = contract or h3_profile.profile()
    nodes = list(BASE_NODE_CHECKS)
    if "r2v" in {rules["mode"] for rules in _profile_rules(contract)}:
        nodes.append("MiniMaxH3ReferenceToVideo")
    return tuple(nodes)


def _profile_rules(contract):
    """Yield the workflow rules of one profile."""
    return (
        h3_profile.WORKFLOW_RULES[name] for name in contract.workflows
    )


# Backward-compatible full defaults.
MODEL_CHECKS = model_checks()
NODE_CHECKS = node_checks()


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


def check_models(info, contract=None, checks=None):
    """Return every pinned model that a loader does not offer."""
    contract = contract or h3_profile.profile()
    checks = model_checks(contract) if checks is None else checks
    errors = []
    for node, field, filename in checks:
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


def check_schema(info, contract=None, nodes=None):
    """Return every missing native node or audio/format contract."""
    contract = contract or h3_profile.profile()
    nodes = node_checks(contract) if nodes is None else nodes
    errors = []
    for node in nodes:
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
    if (
        "MiniMaxH3ReferenceToVideo" in info
        and contract.name == "full"
    ):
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
        "--profile", default=None,
        help="image profile to preflight (default: baked marker, then full)",
    )
    parser.add_argument(
        "--profile-marker", default=str(h3_profile.PROFILE_MARKER),
        help="baked profile marker written by the runtime Dockerfile",
    )
    parser.add_argument(
        "--require-marker",
        action="store_true",
        help="fail when the baked profile marker is missing (boot path)",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="skip the loader-option check (weight parts are not joined yet)",
    )
    args = parser.parse_args()
    try:
        contract = h3_profile.resolve_profile(
            args.profile,
            marker_path=args.profile_marker,
            require_marker=True if args.require_marker else None,
        )
    except h3_profile.ProfileError as exc:
        print(f"FAIL {exc}", flush=True)
        return 1
    print(f"profile: {contract.name}", flush=True)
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
    nodes = node_checks(contract)
    info = {}
    for node in nodes:
        try:
            payload = json.loads(urllib.request.urlopen(
                f"{base_url}/object_info/{node}", timeout=60
            ).read())
        except (OSError, urllib.error.HTTPError) as exc:
            print(f"FAIL object_info/{node}: {exc}", flush=True)
            return 1
        info.update(payload)
    errors = check_schema(info, contract, nodes)
    if not args.skip_models:
        errors = errors + check_models(info, contract)
    if errors:
        for error in errors:
            print(f"FAIL {error}", flush=True)
        return 1
    print(
        f"All MiniMax H3 {contract.name} nodes and model files are available.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
