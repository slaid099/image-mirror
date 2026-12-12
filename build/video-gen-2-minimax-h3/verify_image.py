#!/usr/bin/env python3
"""Static, offline checks for the MiniMax H3 video runtime image.

This runs inside the built image (``/start.sh verify``) and can also be pointed
at a checkout with ``--skip-runtime``. It validates the three workflows, the
five model files, the offline runtime and the absence of baked prompts, seeds,
scenes and input images. It never starts ComfyUI and never touches a GPU.
"""

import argparse
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

import verify_weights

WEIGHT_FILES = {
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors.part00":
        8_589_934_592,
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors.part01":
        8_589_934_592,
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors.part02":
        3_790_510_432,
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors.part00":
        8_589_934_592,
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors.part01":
        8_589_934_592,
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors.part02":
        3_790_510_432,
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part00":
        8_589_934_592,
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part01":
        8_589_934_592,
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part02":
        8_589_934_592,
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors.part03":
        1_371_538_376,
    "vae/minimax_h3_video_vae_int8_convrot.safetensors": 2_811_065_184,
    "vae/minimax_h3_audio_vae_fp32.safetensors": 605_254_808,
}
TOTAL_WEIGHT_BYTES = 72_498_421_376

FL2VA = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
REF2VA = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"

BASE_NODES = {
    "UNETLoader", "CLIPLoader", "VAELoader", "BasicGuider", "KSamplerSelect",
    "BasicScheduler", "RandomNoise", "SamplerCustomAdvanced", "VAEDecode",
    "VAEDecodeAudio", "CreateVideo", "SaveVideo",
}
ALLOWED_NODES = BASE_NODES | {
    "MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo", "LoadImage",
}

WORKFLOWS = {
    "video_minimax_h3_t2v.json": {
        "required": BASE_NODES | {"MiniMaxH3ImageToVideo"},
        "forbidden": {"MiniMaxH3ReferenceToVideo", "LoadImage"},
        "unet": FL2VA,
        "prefix": "video/MiniMax_H3_T2V",
        "frames": "none",
        "reference": False,
    },
    "video_minimax_h3_i2v.json": {
        "required": BASE_NODES | {"MiniMaxH3ImageToVideo", "LoadImage"},
        "forbidden": {"MiniMaxH3ReferenceToVideo"},
        "unet": FL2VA,
        "prefix": "video/MiniMax_H3_I2V",
        "frames": "both",
        "reference": False,
    },
    "video_minimax_h3_r2v.json": {
        "required": BASE_NODES | {"MiniMaxH3ReferenceToVideo", "LoadImage"},
        "forbidden": {"MiniMaxH3ImageToVideo"},
        "unet": REF2VA,
        "prefix": "video/MiniMax_H3_R2V",
        "frames": "none",
        "reference": True,
    },
}

WEIGHT_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf"}
FORBIDDEN_TEXT = (
    "lora", "turbo", "hyper", "scene", "prompt enhancer", "civitai",
)


def _nodes_of_type(document, node_type):
    """Return every node of one class from a UI workflow document."""
    return [node for node in document["nodes"] if node["type"] == node_type]


def _input_slot(node, name):
    """Return one named input slot or None."""
    for slot in node.get("inputs", []):
        if slot.get("name") == name:
            return slot
    return None


def check_graph(document, name):
    """Validate node ids, links and slot wiring of one UI workflow."""
    errors = []
    nodes = {node["id"]: node for node in document.get("nodes", [])}
    if not nodes:
        return [f"{name}: no nodes"]
    if document.get("last_node_id") != max(nodes):
        errors.append(f"{name}: last_node_id does not match the nodes")
    link_ids = set()
    for entry in document.get("links", []):
        if len(entry) != 6:
            errors.append(f"{name}: malformed link {entry}")
            continue
        link_id, origin, origin_slot, target, target_slot, link_type = entry
        if link_id in link_ids:
            errors.append(f"{name}: duplicate link {link_id}")
        link_ids.add(link_id)
        if origin not in nodes or target not in nodes:
            errors.append(f"{name}: link {link_id} references a missing node")
            continue
        origin_node = nodes[origin]
        target_node = nodes[target]
        if origin_slot >= len(origin_node["outputs"]):
            errors.append(f"{name}: link {link_id} has a bad origin slot")
        elif link_id not in origin_node["outputs"][origin_slot].get("links", []):
            errors.append(
                f"{name}: link {link_id} is missing from the origin output"
            )
        if target_slot >= len(target_node["inputs"]):
            errors.append(f"{name}: link {link_id} has a bad target slot")
            continue
        target_slot_entry = target_node["inputs"][target_slot]
        if target_slot_entry.get("link") != link_id:
            errors.append(
                f"{name}: link {link_id} does not match the target input"
            )
        if target_slot_entry.get("type") != link_type:
            errors.append(
                f"{name}: link {link_id} type {link_type} does not match "
                f"{target_slot_entry.get('type')}"
            )
    for node in nodes.values():
        for slot in node.get("inputs", []):
            link_id = slot.get("link")
            if link_id is not None and link_id not in link_ids:
                errors.append(
                    f"{name}: node {node['id']} input {slot.get('name')} "
                    f"references missing link {link_id}"
                )
        for slot in node.get("outputs", []):
            for link_id in slot.get("links", []):
                if link_id not in link_ids:
                    errors.append(
                        f"{name}: node {node['id']} output {slot.get('name')} "
                        f"references missing link {link_id}"
                    )
    if link_ids and document.get("last_link_id") != max(link_ids):
        errors.append(f"{name}: last_link_id does not match the links")
    return errors


def check_workflow_document(document, name, rules):
    """Check the content contract of one T2V/I2V/R2V document."""
    errors = []
    errors.extend(check_graph(document, name))
    types = [node["type"] for node in document["nodes"]]
    type_set = set(types)
    unknown = type_set - ALLOWED_NODES
    if unknown:
        errors.append(f"{name}: unexpected node classes {sorted(unknown)}")
    missing = rules["required"] - type_set
    if missing:
        errors.append(f"{name}: missing node classes {sorted(missing)}")
    forbidden = rules["forbidden"] & type_set
    if forbidden:
        errors.append(f"{name}: forbidden node classes {sorted(forbidden)}")

    unets = _nodes_of_type(document, "UNETLoader")
    if len(unets) != 1 or unets[0]["widgets_values"][0] != rules["unet"]:
        errors.append(f"{name}: UNETLoader does not load {rules['unet']}")
    clips = _nodes_of_type(document, "CLIPLoader")
    if (
        len(clips) != 1
        or clips[0]["widgets_values"][:2] != [TEXT_ENCODER, "minimax"]
    ):
        errors.append(f"{name}: CLIPLoader does not load the minimax encoder")
    vaes = {
        node["widgets_values"][0]
        for node in _nodes_of_type(document, "VAELoader")
    }
    if vaes != {VIDEO_VAE, AUDIO_VAE}:
        errors.append(f"{name}: VAELoader files are {sorted(vaes)}")

    for node_type in ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"):
        for node in _nodes_of_type(document, node_type):
            if node["widgets_values"][0] != "":
                errors.append(f"{name}: {node_type} bakes a prompt")
    for node in _nodes_of_type(document, "LoadImage"):
        if node["widgets_values"] != ["", "image"]:
            errors.append(f"{name}: LoadImage bakes an input image")
    for node in _nodes_of_type(document, "RandomNoise"):
        if node["widgets_values"] != [0, "randomize"]:
            errors.append(f"{name}: RandomNoise bakes a fixed seed")

    decoders = _nodes_of_type(document, "VAEDecode")
    audio_decoders = _nodes_of_type(document, "VAEDecodeAudio")
    creators = _nodes_of_type(document, "CreateVideo")
    savers = _nodes_of_type(document, "SaveVideo")
    if len(decoders) != 1 or len(audio_decoders) != 1:
        errors.append(f"{name}: expected one video and one audio decoder")
    if len(creators) != 1 or len(savers) != 1:
        errors.append(f"{name}: expected one CreateVideo and one SaveVideo")
    if creators:
        images_slot = _input_slot(creators[0], "images")
        audio_slot = _input_slot(creators[0], "audio")
        if images_slot is None or images_slot.get("link") is None:
            errors.append(f"{name}: CreateVideo has no image stream")
        if audio_slot is None or audio_slot.get("link") is None:
            errors.append(f"{name}: audio is not wired into CreateVideo")
        if creators[0]["widgets_values"][0] != 24:
            errors.append(f"{name}: CreateVideo must run at 24 fps")
    if savers and savers[0]["widgets_values"][0] != rules["prefix"]:
        errors.append(f"{name}: SaveVideo prefix is unexpected")

    if rules["frames"] == "none":
        for node in _nodes_of_type(document, "MiniMaxH3ImageToVideo"):
            for frame in ("first_frame", "last_frame"):
                slot = _input_slot(node, frame)
                if slot is not None and slot.get("link") is not None:
                    errors.append(f"{name}: T2V links {frame}")
    if rules["frames"] == "both":
        for node in _nodes_of_type(document, "MiniMaxH3ImageToVideo"):
            for frame in ("first_frame", "last_frame"):
                slot = _input_slot(node, frame)
                if slot is None or slot.get("link") is None:
                    errors.append(f"{name}: I2V does not link {frame}")
    if rules["reference"]:
        for node in _nodes_of_type(document, "MiniMaxH3ReferenceToVideo"):
            slot = _input_slot(node, "ref_images.ref_image_0")
            if slot is None or slot.get("link") is None:
                errors.append(f"{name}: R2V has no reference image slot")
            if node["widgets_values"][-1] not in ("match", "max"):
                errors.append(f"{name}: R2V ref_image_size is invalid")

    raw = json.dumps(document).lower()
    for needle in FORBIDDEN_TEXT:
        if needle in raw:
            errors.append(f"{name}: document contains {needle!r}")
    return errors


def check_workflows(workflows_dir):
    """Check the three workflow files and return the collected errors."""
    errors = []
    if not workflows_dir.is_dir():
        return [f"missing workflows directory {workflows_dir}"]
    found = {path.name for path in workflows_dir.glob("*.json")}
    if found != set(WORKFLOWS):
        errors.append(f"workflow files are {sorted(found)}")
    for name, rules in WORKFLOWS.items():
        path = workflows_dir / name
        if not path.is_file():
            errors.append(f"missing workflow {name}")
            continue
        try:
            document = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            errors.append(f"{name}: invalid JSON: {exc}")
            continue
        errors.extend(check_workflow_document(document, name, rules))
    return errors


def _is_weight_file(path):
    """Match full weights and their .partNN segments only."""
    name = path.name.lower()
    if name.startswith("put_"):
        return False
    if path.suffix.lower() in WEIGHT_SUFFIXES:
        return True
    if ".part" not in name:
        return False
    return Path(name.split(".part", 1)[0]).suffix.lower() in WEIGHT_SUFFIXES


def check_weight_layout(models_dir, expected=WEIGHT_FILES):
    """Check that exactly the pinned part files are baked, at exact sizes."""
    if not models_dir.is_dir():
        return [f"missing models directory {models_dir}"]
    found = {
        str(path.relative_to(models_dir)): path.stat().st_size
        for path in models_dir.rglob("*")
        if path.is_file() and _is_weight_file(path)
    }
    errors = []
    if found != expected:
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        if missing:
            errors.append(f"missing weight files: {missing}")
        if extra:
            errors.append(f"unexpected weight files: {extra}")
        for name in sorted(set(found) & set(expected)):
            if found[name] != expected[name]:
                errors.append(
                    f"size: {name}: {found[name]} != {expected[name]}"
                )
    total = sum(found.values())
    if total != TOTAL_WEIGHT_BYTES:
        errors.append(f"weight bytes: {total} != {TOTAL_WEIGHT_BYTES}")
    for relative, (_size, _sha, part_sizes) in verify_weights.EXPECTED.items():
        path = models_dir / relative
        parts, problems = verify_weights.split_parts(path)
        errors.extend(problems)
        if part_sizes is None:
            if not path.is_file():
                errors.append(f"missing full file {relative}")
            elif parts:
                errors.append(f"{relative} is split but must be a full file")
            continue
        if path.is_file():
            errors.append(f"{relative} is baked joined instead of as parts")
        elif not parts:
            errors.append(f"missing parts for {relative}")
    return errors


def check_workspace(workspace, comfyui=None):
    """Check for baked prompts, scenes, seeds or input images."""
    errors = []
    comfyui = comfyui or workspace / "ComfyUI"
    for relative in ("input", "output"):
        directory = comfyui / relative
        if not directory.is_dir():
            errors.append(f"missing {directory}")
        else:
            files = [path for path in directory.rglob("*") if path.is_file()]
            if files:
                errors.append(f"baked {relative} files: {files}")
    workflows = comfyui / "user" / "default" / "workflows"
    errors.extend(check_workflows(workflows))
    if workflows.is_dir():
        extra = [
            path for path in (comfyui / "user").rglob("*")
            if path.is_file() and path.parent != workflows
        ]
        if extra:
            errors.append(f"unexpected user files: {extra}")
    if workspace.is_dir():
        root_files = [path for path in workspace.iterdir() if path.is_file()]
        if root_files:
            errors.append(f"unexpected workspace files: {root_files}")
    for directory in (
        workspace, comfyui / "user", comfyui / "models",
        comfyui / "input", comfyui / "output",
    ):
        if not directory.is_dir():
            continue
        for name in (
            "prompts.json", "seeds.json", "scenes.json", "references.json",
        ):
            if (directory / name).exists():
                errors.append(f"baked {name} in {directory}")
    user_dir = comfyui / "user"
    if user_dir.is_dir():
        for path in user_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm",
            }:
                errors.append(f"baked media in user: {path}")
    return errors


def _package_version(name):
    """Return an installed distribution version or fail clearly."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"missing package {name}") from exc


def check_runtime(comfyui, workspace):
    """Check the pinned runtime, offline environment and SSH posture."""
    errors = []
    for key in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "DO_NOT_TRACK",
        "PYTHONUNBUFFERED",
        "UV_SYSTEM_PYTHON",
    ):
        if os.environ.get(key) != "1":
            errors.append(f"{key}={os.environ.get(key)!r}, expected '1'")
    expected_versions = {
        "comfy-kitchen": "0.2.42",
        "comfy-aimdo": "0.6.0",
    }
    for package, expected in expected_versions.items():
        try:
            actual = _package_version(package)
        except RuntimeError as exc:
            errors.append(str(exc))
            continue
        if actual != expected:
            errors.append(f"{package} is {actual}, expected {expected}")
    try:
        import torch
    except ImportError as exc:
        errors.append(f"cannot import torch: {exc}")
    else:
        if not torch.__version__.startswith("2.9.1+cu128"):
            errors.append(f"torch is {torch.__version__}, expected 2.9.1+cu128")
    try:
        av_version = _package_version("av")
        parts = tuple(int(part) for part in av_version.split(".")[:3])
        if parts < (17, 1, 0):
            errors.append(f"av is {av_version}, expected >=17.1.0")
    except (RuntimeError, ValueError) as exc:
        errors.append(f"av check failed: {exc}")
    try:
        commit = subprocess.run(
            ["git", "-C", str(comfyui), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        errors.append(f"cannot read the ComfyUI commit: {exc}")
    else:
        if commit != "d7ccaa84794dd08136aaa27cb9ca005f64444fa9":
            errors.append(f"ComfyUI commit is {commit}")

    start_script = Path("/start.sh")
    if not start_script.is_file():
        errors.append("missing /start.sh")
    else:
        text = start_script.read_text()
        lower = text.lower()
        for needle in ("pip install", "uv pip", "curl ", "wget ",
                       "huggingface.co", "civitai"):
            if needle in lower:
                errors.append(f"/start.sh contains {needle!r}")
        for needle in ("verify_weights.py --allow-parts",
                       "verify_weights.py --join-parts"):
            if needle not in text:
                errors.append(f"/start.sh misses {needle!r}")
        if "main.py --listen" not in text:
            errors.append("/start.sh does not start ComfyUI")
    if not Path("/usr/local/bin/verify_weights.py").is_file():
        errors.append("missing /usr/local/bin/verify_weights.py")

    sshd_config = Path("/etc/ssh/sshd_config")
    if sshd_config.is_file():
        text = sshd_config.read_text().lower()
        for line in (
            "permitrootlogin prohibit-password",
            "passwordauthentication no",
            "pubkeyauthentication yes",
            "kbdinteractiveauthentication no",
        ):
            if line not in text:
                errors.append(f"sshd_config misses {line!r}")
        authorized_keys = Path("/root/.ssh/authorized_keys")
        if not authorized_keys.is_file():
            errors.append("missing /root/.ssh/authorized_keys")
        else:
            if oct(authorized_keys.stat().st_mode & 0o777) != "0o600":
                errors.append("authorized_keys is not mode 0600")
            if authorized_keys.stat().st_size != 0:
                errors.append("an SSH key is baked into the image")
    for relative in ("diffusion_models", "text_encoders", "vae"):
        if not (comfyui / "models" / relative).is_dir():
            errors.append(f"missing models/{relative}")
    return errors


def main():
    """Run every offline check and fail closed on the first bad result."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace", type=Path,
        default=Path(os.environ.get("WORKSPACE", "/workspace")),
    )
    parser.add_argument(
        "--comfyui", type=Path,
        default=Path(os.environ.get("COMFYUI_PATH", "/workspace/ComfyUI")),
    )
    parser.add_argument(
        "--skip-weights", action="store_true",
        help="skip the baked weight layout (runtime-only image)",
    )
    parser.add_argument(
        "--skip-runtime", action="store_true",
        help="skip installed versions and SSH checks (local repository check)",
    )
    args = parser.parse_args()
    errors = []
    errors.extend(check_workspace(args.workspace, args.comfyui))
    if not args.skip_weights:
        errors.extend(check_weight_layout(args.comfyui / "models"))
    if not args.skip_runtime:
        errors.extend(check_runtime(args.comfyui, args.workspace))
    if errors:
        for error in errors:
            print(f"FAIL {error}", flush=True)
        return 1
    print("MiniMax H3 image composition verified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
