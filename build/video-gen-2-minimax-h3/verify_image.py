#!/usr/bin/env python3
"""Static, offline checks for the MiniMax H3 video runtime image.

This runs inside the built image (``/start.sh verify``) and can also be pointed
at a checkout with ``--skip-runtime``. It validates the selected profile's
API-format workflows and weight layout, the boot path and the absence of baked
prompts, seeds, scenes and input images. The profile comes from ``--profile``,
the baked ``/opt/h3/profile`` marker and, when supplied, the image label; a
contradiction fails closed. It never starts ComfyUI and never touches a GPU.
"""

import argparse
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

import h3_profile
import verify_weights

# A repository checkout keeps the six common presets and the three R2V
# presets in separate source directories. The Dockerfile copies the selected
# set into one /opt/h3/workflows directory inside the image.
BUILD_DIR = Path(__file__).resolve().parent
REPO_WORKFLOW_SOURCES = {
    "full": (
        BUILD_DIR / "workflows" / "api",
        BUILD_DIR / "workflows" / "api-r2v",
    ),
    "lite": (BUILD_DIR / "workflows" / "api",),
}

FL2VA = h3_profile.FL2VA
REF2VA = h3_profile.REF2VA
TEXT_ENCODER = h3_profile.TEXT_ENCODER
VIDEO_VAE = h3_profile.VIDEO_VAE
AUDIO_VAE = h3_profile.AUDIO_VAE
LORA_FL2V_8 = h3_profile.LORA_FL2V_8
LORA_FL2V_4 = h3_profile.LORA_FL2V_4
LORA_REF2V_8 = h3_profile.LORA_REF2V_8
LORA_REF2V_4 = h3_profile.LORA_REF2V_4

# The complete rule set; the selected profile decides which files must exist.
WORKFLOWS = h3_profile.WORKFLOW_RULES
# Backward-compatible aliases for the full layout.
WEIGHT_FILES = h3_profile.PROFILES["full"].weight_files

BASE_NODES = {
    "UNETLoader", "CLIPLoader", "VAELoader", "BasicGuider", "KSamplerSelect",
    "BasicScheduler", "RandomNoise", "SamplerCustomAdvanced", "VAEDecode",
    "VAEDecodeAudio", "CreateVideo", "SaveVideo",
}
ALLOWED_NODES = BASE_NODES | {
    "MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo", "LoadImage",
    "LoraLoaderModelOnly",
}

# SaveVideo's ``format`` is a dynamic combo. In an API prompt the selected
# option and its nested option are flat keys; ComfyUI rebuilds the value that
# ``SaveVideo.execute`` receives: {"format": "auto", "codec": {"codec": "auto"}}.
SAVE_FORMAT_ROOT = "auto"
SAVE_FORMAT_CODEC = "auto"
SAVE_FORMAT_EFFECTIVE = {"format": "auto", "codec": {"codec": "auto"}}
WEIGHT_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf"}
FORBIDDEN_TEXT = ("civitai", "scene", "prompt enhancer", "hyper")


def _nodes_of_type(document, node_type):
    """Return every node of one class from an API workflow document."""
    return [
        node for node in document.values() if node["class_type"] == node_type
    ]


def _link(value):
    """Return [node id, slot] for a link value, or None for a literal.

    The return type is a list so it compares equal to a link written in the
    API format, ``["12", 0]``; a tuple would never match and would produce a
    false mismatch for every wired input.
    """
    if (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    ):
        return [value[0], value[1]]
    return None


def _single(document, node_type, name, errors):
    """Return the single node of a class or record a count error."""
    nodes = _nodes_of_type(document, node_type)
    if len(nodes) != 1:
        errors.append(f"{name}: expected one {node_type}, found {len(nodes)}")
        return None
    return nodes[0]


def _check_link(document, value, name, label, errors, node_type=None):
    """Check one input link and optionally the class it points at."""
    link = _link(value)
    if link is None:
        errors.append(f"{name}: {label} is not a node link")
        return None
    target_id, _slot = link
    if target_id not in document:
        errors.append(f"{name}: {label} references missing node {target_id}")
        return None
    target = document[target_id]
    if node_type is not None and target["class_type"] != node_type:
        errors.append(
            f"{name}: {label} points at {target['class_type']}, "
            f"expected {node_type}"
        )
    return target_id


def check_graph(document, name):
    """Validate an API graph: links, classes and reachability of SaveVideo."""
    errors = []
    if not isinstance(document, dict) or not document:
        return [f"{name}: no nodes"]
    if "nodes" in document:
        errors.append(f"{name}: is a UI document, expected API format")
        return errors
    for node_id, node in document.items():
        if not isinstance(node, dict) or "class_type" not in node:
            errors.append(f"{name}: node {node_id} has no class_type")
            continue
        if node["class_type"] not in ALLOWED_NODES:
            errors.append(
                f"{name}: node {node_id} uses {node['class_type']}"
            )
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            errors.append(f"{name}: node {node_id} has no inputs")
            continue
        for key, value in inputs.items():
            link = _link(value)
            if link is None:
                continue
            target_id, slot = link
            if target_id not in document:
                errors.append(
                    f"{name}: {node_id}.{key} references missing node "
                    f"{target_id}"
                )
            elif slot < 0:
                errors.append(f"{name}: {node_id}.{key} has a bad slot")
    savers = _nodes_of_type(document, "SaveVideo")
    if len(savers) != 1:
        errors.append(f"{name}: expected one SaveVideo, found {len(savers)}")
        return errors
    reachable = set()
    pending = [node_id for node_id, node in document.items()
               if node is savers[0]]
    while pending:
        node_id = pending.pop()
        if node_id in reachable:
            continue
        reachable.add(node_id)
        for value in document[node_id].get("inputs", {}).values():
            link = _link(value)
            if link is not None and link[0] in document:
                pending.append(link[0])
    stray = sorted(set(document) - reachable)
    if stray:
        errors.append(f"{name}: nodes not feeding SaveVideo: {stray}")
    return errors


def check_workflow_document(document, name, rules):
    """Check the content contract of one T2V/I2V/R2V API document."""
    errors = list(check_graph(document, name))
    if any("is a UI document" in error for error in errors):
        return errors
    mode = rules["mode"]
    reference = mode == "r2v"
    expected_unet = REF2VA if reference else FL2VA
    h3_type = (
        "MiniMaxH3ReferenceToVideo" if reference else "MiniMaxH3ImageToVideo"
    )

    unet = _single(document, "UNETLoader", name, errors)
    if unet is not None:
        if unet["inputs"].get("unet_name") != expected_unet:
            errors.append(f"{name}: UNETLoader does not load {expected_unet}")
        if unet["inputs"].get("weight_dtype", "default") != "default":
            errors.append(f"{name}: UNETLoader weight_dtype is not default")
    unet_id = next(
        (node_id for node_id, node in document.items()
         if node is unet), None
    )

    clip = _single(document, "CLIPLoader", name, errors)
    if clip is not None:
        inputs = clip["inputs"]
        if inputs.get("clip_name") != TEXT_ENCODER:
            errors.append(f"{name}: CLIPLoader does not load {TEXT_ENCODER}")
        if inputs.get("type") != "minimax":
            errors.append(f"{name}: CLIPLoader type is not minimax")
        if inputs.get("device", "default") != "default":
            errors.append(f"{name}: CLIPLoader device is not default")
    clip_id = next(
        (node_id for node_id, node in document.items()
         if node is clip), None
    )

    vae_files = sorted(
        node["inputs"].get("vae_name")
        for node in _nodes_of_type(document, "VAELoader")
    )
    if vae_files != sorted([VIDEO_VAE, AUDIO_VAE]):
        errors.append(f"{name}: VAELoader files are {vae_files}")
    video_vae_id = next(
        (
            node_id for node_id, node in document.items()
            if node["class_type"] == "VAELoader"
            and node["inputs"].get("vae_name") == VIDEO_VAE
        ),
        None,
    )
    audio_vae_id = next(
        (
            node_id for node_id, node in document.items()
            if node["class_type"] == "VAELoader"
            and node["inputs"].get("vae_name") == AUDIO_VAE
        ),
        None,
    )

    h3 = _single(document, h3_type, name, errors)
    if h3 is not None:
        inputs = h3["inputs"]
        if inputs.get("prompt") != "":
            errors.append(f"{name}: {h3_type} bakes a prompt")
        for field in ("width", "height", "length"):
            if inputs.get(field) != rules[field]:
                errors.append(
                    f"{name}: {field} {inputs.get(field)!r} != "
                    f"{rules[field]}"
                )
        _check_link(document, inputs.get("clip"), name, "clip", errors,
                    "CLIPLoader")
        _check_link(document, inputs.get("vae"), name, "vae", errors,
                    "VAELoader")
        if reference:
            _check_link(
                document, inputs.get("audio_vae"), name, "audio_vae", errors,
                "VAELoader",
            )
            if inputs.get("ref_image_size") not in ("match", "max"):
                errors.append(f"{name}: R2V ref_image_size is invalid")
            _check_link(
                document, inputs.get("ref_images.ref_image_0"), name,
                "ref_images.ref_image_0", errors, "LoadImage",
            )
        elif mode == "i2v":
            for frame in ("first_frame", "last_frame"):
                _check_link(
                    document, inputs.get(frame), name, frame, errors,
                    "LoadImage",
                )
            first = _link(inputs.get("first_frame"))
            last = _link(inputs.get("last_frame"))
            if first and last and first[0] == last[0]:
                errors.append(f"{name}: first and last frame share an image")
    h3_id = next(
        (node_id for node_id, node in document.items()
         if node is h3), None
    )

    images = sorted(
        node_id for node_id, node in document.items()
        if node["class_type"] == "LoadImage"
    )
    if mode == "t2v" and images:
        errors.append(f"{name}: T2V bakes input images {images}")
    if mode == "i2v" and len(images) != 2:
        errors.append(f"{name}: I2V expects two LoadImage nodes")
    if reference and len(images) != 1:
        errors.append(f"{name}: R2V expects one reference image node")
    for node_id in images:
        if document[node_id]["inputs"].get("image") != "":
            errors.append(f"{name}: LoadImage {node_id} bakes an image")

    loras = _nodes_of_type(document, "LoraLoaderModelOnly")
    if rules["lora"] is None:
        if loras:
            errors.append(f"{name}: base preset must not load a LoRA")
        model_id = unet_id
    else:
        lora = _single(document, "LoraLoaderModelOnly", name, errors)
        if lora is not None:
            inputs = lora["inputs"]
            if inputs.get("lora_name") != rules["lora"]:
                errors.append(
                    f"{name}: LoRA {inputs.get('lora_name')!r} != "
                    f"{rules['lora']!r}"
                )
            strength = inputs.get("strength_model")
            if isinstance(strength, bool) or strength not in (1, 1.0):
                errors.append(f"{name}: LoRA strength is {strength!r}")
            _check_link(document, inputs.get("model"), name, "lora model",
                        errors, "UNETLoader")
        model_id = next(
            (node_id for node_id, node in document.items()
             if node is lora), None
        )

    guider = _single(document, "BasicGuider", name, errors)
    if guider is not None:
        _check_link(document, guider["inputs"].get("model"), name,
                    "guider model", errors)
        if _link(guider["inputs"].get("model")) != [model_id, 0]:
            errors.append(f"{name}: guider does not use the pinned model")
        _check_link(document, guider["inputs"].get("conditioning"), name,
                    "guider conditioning", errors)
        if _link(guider["inputs"].get("conditioning")) != [h3_id, 0]:
            errors.append(f"{name}: guider is not wired to the H3 node")
    guider_id = next(
        (node_id for node_id, node in document.items()
         if node is guider), None
    )

    scheduler = _single(document, "BasicScheduler", name, errors)
    if scheduler is not None:
        inputs = scheduler["inputs"]
        if _link(inputs.get("model")) != [model_id, 0]:
            errors.append(f"{name}: scheduler does not use the same model")
        if inputs.get("scheduler") != "simple":
            errors.append(f"{name}: scheduler is not simple")
        if inputs.get("steps") != rules["steps"]:
            errors.append(
                f"{name}: steps {inputs.get('steps')!r} != {rules['steps']}"
            )
        if inputs.get("denoise") not in (1, 1.0):
            errors.append(f"{name}: denoise is not 1.0")
    scheduler_id = next(
        (node_id for node_id, node in document.items()
         if node is scheduler), None
    )

    sampler_select = _single(document, "KSamplerSelect", name, errors)
    if sampler_select is not None:
        if sampler_select["inputs"].get("sampler_name") != "res_multistep":
            errors.append(f"{name}: sampler is not res_multistep")
    sampler_select_id = next(
        (node_id for node_id, node in document.items()
         if node is sampler_select), None
    )

    noise = _single(document, "RandomNoise", name, errors)
    if noise is not None:
        seed = noise["inputs"].get("noise_seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            errors.append(f"{name}: noise_seed is not an integer")
        elif seed != 0:
            errors.append(f"{name}: RandomNoise bakes a fixed seed")
        for node_id, node in document.items():
            if node is not noise and "noise_seed" in node["inputs"]:
                errors.append(f"{name}: node {node_id} bakes a second seed")
    noise_id = next(
        (node_id for node_id, node in document.items()
         if node is noise), None
    )

    sampler = _single(document, "SamplerCustomAdvanced", name, errors)
    if sampler is not None:
        inputs = sampler["inputs"]
        expected = {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [sampler_select_id, 0],
            "sigmas": [scheduler_id, 0],
            "latent_image": [h3_id, 1],
        }
        for key, link in expected.items():
            if _link(inputs.get(key)) != link:
                errors.append(f"{name}: sampler input {key} is not pinned")
    sampler_id = next(
        (node_id for node_id, node in document.items()
         if node is sampler), None
    )

    decode = _single(document, "VAEDecode", name, errors)
    if decode is not None:
        if _link(decode["inputs"].get("samples")) != [sampler_id, 0]:
            errors.append(f"{name}: VAEDecode is not wired to the sampler")
        if _link(decode["inputs"].get("vae")) != [video_vae_id, 0]:
            errors.append(f"{name}: VAEDecode does not use the video VAE")
    decode_id = next(
        (node_id for node_id, node in document.items()
         if node is decode), None
    )

    audio_decode = _single(document, "VAEDecodeAudio", name, errors)
    if audio_decode is not None:
        if _link(audio_decode["inputs"].get("samples")) != [sampler_id, 0]:
            errors.append(f"{name}: VAEDecodeAudio is not wired to the sampler")
        if _link(audio_decode["inputs"].get("vae")) != [audio_vae_id, 0]:
            errors.append(f"{name}: VAEDecodeAudio does not use the audio VAE")
    audio_decode_id = next(
        (node_id for node_id, node in document.items()
         if node is audio_decode), None
    )

    creator = _single(document, "CreateVideo", name, errors)
    if creator is not None:
        inputs = creator["inputs"]
        if _link(inputs.get("images")) != [decode_id, 0]:
            errors.append(f"{name}: CreateVideo has no image stream")
        if _link(inputs.get("audio")) != [audio_decode_id, 0]:
            errors.append(f"{name}: audio is not wired into CreateVideo")
        fps = inputs.get("fps")
        if isinstance(fps, bool) or fps not in (24, 24.0):
            errors.append(f"{name}: CreateVideo must run at 24 fps")
        if "bit_depth" in inputs and inputs["bit_depth"] not in (8, 10, "auto"):
            errors.append(f"{name}: CreateVideo bit_depth is invalid")
    creator_id = next(
        (node_id for node_id, node in document.items()
         if node is creator), None
    )

    saver = _single(document, "SaveVideo", name, errors)
    if saver is not None:
        inputs = saver["inputs"]
        if _link(inputs.get("video")) != [creator_id, 0]:
            errors.append(f"{name}: SaveVideo is not wired to CreateVideo")
        if inputs.get("filename_prefix") != rules["prefix"]:
            errors.append(
                f"{name}: SaveVideo prefix {inputs.get('filename_prefix')!r} "
                f"!= {rules['prefix']!r}"
            )
        if inputs.get("format") != SAVE_FORMAT_ROOT:
            errors.append(
                f"{name}: SaveVideo format is {inputs.get('format')!r}, "
                f"expected {SAVE_FORMAT_ROOT!r} "
                f"(effective {SAVE_FORMAT_EFFECTIVE!r})"
            )
        if inputs.get("format.codec") != SAVE_FORMAT_CODEC:
            errors.append(
                f"{name}: SaveVideo format.codec is "
                f"{inputs.get('format.codec')!r}, expected "
                f"{SAVE_FORMAT_CODEC!r}"
            )
        if isinstance(inputs.get("format"), (dict, list)):
            errors.append(
                f"{name}: SaveVideo format must be the flat dynamic option key"
            )
        if "codec" in inputs:
            errors.append(f"{name}: SaveVideo sets a top-level codec input")

    if rules["steps"] == 4 and not reference:
        if min(rules["width"], rules["height"]) != 768:
            errors.append(f"{name}: the FL2V 4-step preset must be 768p")

    raw = json.dumps(document).lower()
    for needle in FORBIDDEN_TEXT:
        if needle in raw:
            errors.append(f"{name}: document contains {needle!r}")
    return errors


def check_workflow_sources(workflows_dirs, contract=None):
    """Check exactly the selected profile's API workflow files.

    A profile can keep its workflows in more than one source directory: the
    six common T2V/I2V presets live in ``workflows/api`` and the three R2V
    presets in ``workflows/api-r2v``. The selected profile still has to own
    the exact file set, so a directory with extra R2V files fails a Lite
    check and a missing R2V directory fails a Full check.
    """
    contract = contract or h3_profile.profile()
    errors = []
    sources = [Path(directory) for directory in workflows_dirs]
    found = {}
    for directory in sources:
        if not directory.is_dir():
            errors.append(f"missing workflows directory {directory}")
            continue
        for path in directory.glob("*.json"):
            found[path.name] = path
    expected = set(contract.workflows)
    if set(found) != expected:
        missing = sorted(expected - set(found))
        extra = sorted(set(found) - expected)
        if missing:
            errors.append(f"missing workflow files: {missing}")
        if extra:
            errors.append(f"unexpected workflow files: {extra}")
    for name in contract.workflows:
        path = found.get(name)
        if path is None:
            errors.append(f"missing workflow {name}")
            continue
        try:
            document = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            errors.append(f"{name}: invalid JSON: {exc}")
            continue
        errors.extend(check_workflow_document(document, name, WORKFLOWS[name]))
    return errors


def check_workflows(workflows_dir, contract=None):
    """Check exactly the selected profile's API workflow files in one directory."""
    return check_workflow_sources([workflows_dir], contract)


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


def check_weight_layout(models_dir, contract=None, expected=None, weights=None):
    """Check that exactly the selected profile's part files are baked.

    ``expected`` is the file-name/size map and ``weights`` the model contract
    used for the full-versus-parts shape. Both default to the profile, while
    tests may pass tiny stand-ins.
    """
    contract = contract or h3_profile.profile()
    expected = dict(contract.weight_files if expected is None else expected)
    weights = contract.weights if weights is None else weights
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
    expected_total = sum(expected.values())
    if total != expected_total:
        errors.append(f"weight bytes: {total} != {expected_total}")
    for relative, (_size, _sha, part_sizes) in weights.items():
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


def check_workspace(workspace, comfyui=None, workflows_dir=None, contract=None):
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
    user_dir = comfyui / "user"
    if user_dir.is_dir():
        user_files = [path for path in user_dir.rglob("*") if path.is_file()]
        if user_files:
            errors.append(f"unexpected user files: {user_files}")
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
    if workflows_dir is not None:
        errors.extend(check_workflows(workflows_dir, contract))
    return errors


def _package_version(name):
    """Return an installed distribution version or fail clearly."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"missing package {name}") from exc


BOOT_REQUIRED = (
    "verify_weights.py",
    "--allow-parts",
    "--join-parts",
    "--profile",
    "--require-marker",
    "/opt/h3/profile",
    "/opt/conda/bin/python3",
    "ssh-keygen -A",
    "sshd",
    "preflight.py",
    "main.py --listen 0.0.0.0 --port 8188",
    "onstart",
    "verify)",
    "preflight)",
)
SCRIPT_FORBIDDEN = (
    "pip install", "uv pip", "curl ", "wget ", "huggingface.co", "civitai",
)


def check_script_contract(text, forbidden=SCRIPT_FORBIDDEN,
                          required=BOOT_REQUIRED):
    """Check a boot script's offline and boot-path contract."""
    errors = []
    lower = text.lower()
    for needle in forbidden:
        if needle in lower:
            errors.append(f"boot script contains {needle!r}")
    for needle in required:
        if needle not in text:
            errors.append(f"boot script misses {needle!r}")
    sshd_lines = [
        line for line in text.splitlines()
        if "sshd" in line and not line.lstrip().startswith("#")
    ]
    guarded = [
        line for line in sshd_lines
        if "||" in line or "if " in line or "set +e" in line
    ]
    if sshd_lines and not guarded:
        errors.append("boot script lets a failing sshd stop the container")
    return errors


WORKFLOWS_DOC_MARKERS = ("noise_seed", "filename_prefix", "prompt")


def check_docs(docs_path):
    """Check that the workflow node contract is documented in the image."""
    if not docs_path.is_file():
        return [f"missing {docs_path}"]
    text = docs_path.read_text()
    return [
        f"{docs_path} does not document {marker!r}"
        for marker in WORKFLOWS_DOC_MARKERS
        if marker not in text
    ]


def check_profile_marker(root, contract):
    """Prove the baked marker names the selected profile."""
    marker = root / "opt/h3/profile"
    if not marker.is_file():
        return [f"missing profile marker {marker}"]
    try:
        baked = h3_profile.read_marker(marker)
    except h3_profile.ProfileError as exc:
        return [str(exc)]
    if baked != contract.name:
        return [
            f"profile marker {marker} says {baked!r}, expected "
            f"{contract.name!r}"
        ]
    return []


def check_runtime(comfyui, workspace, root=Path("/"), contract=None):
    """Check the pinned runtime, offline environment, marker and boot path."""
    contract = contract or h3_profile.profile()
    errors = list(check_profile_marker(root, contract))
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

    python = root / "opt/conda/bin/python3"
    if not python.is_file() or not os.access(python, os.X_OK):
        errors.append(f"missing executable {python}")
    boot_script = root / "opt/h3/boot.sh"
    if not boot_script.is_file():
        errors.append(f"missing {boot_script}")
    else:
        errors.extend(check_script_contract(boot_script.read_text()))
    start_script = root / "start.sh"
    if not start_script.is_file():
        errors.append("missing /start.sh")
    else:
        text = start_script.read_text()
        if "/opt/h3/boot.sh" not in text:
            errors.append("/start.sh does not exec /opt/h3/boot.sh")
        for needle in ("pip install", "curl ", "wget "):
            if needle in text.lower():
                errors.append(f"/start.sh contains {needle!r}")
    for helper in (
        "opt/h3/preflight.py", "opt/h3/validate_workflows.py",
        "opt/h3/verify_weights.py", "opt/h3/verify_image.py",
        "opt/h3/h3_profile.py",
    ):
        if not (root / helper).is_file():
            errors.append(f"missing /{helper}")
    errors.extend(check_docs(root / "opt/h3/WORKFLOWS.md"))
    workflows_dir = root / "opt/h3/workflows"
    if not workflows_dir.is_dir():
        errors.append(f"missing {workflows_dir}")
    else:
        errors.extend(check_workflows(workflows_dir, contract))

    sshd_config = root / "etc/ssh/sshd_config"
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
    authorized_keys = root / "root/.ssh/authorized_keys"
    if not authorized_keys.is_file():
        errors.append("missing /root/.ssh/authorized_keys")
    else:
        if oct(authorized_keys.stat().st_mode & 0o777) != "0o600":
            errors.append("authorized_keys is not mode 0600")
        if authorized_keys.stat().st_size != 0:
            errors.append("an SSH key is baked into the image")
    for relative in ("diffusion_models", "text_encoders", "vae", "loras"):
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
        "--workflows", type=Path, default=None,
        help="workflow source directory (default: H3_WORKFLOWS, or the "
             "repository split sources with --skip-runtime)",
    )
    parser.add_argument(
        "--profile", default=None,
        help="image profile to verify (default: baked marker, then full)",
    )
    parser.add_argument(
        "--profile-marker", type=Path, default=h3_profile.PROFILE_MARKER,
        help="baked profile marker written by the runtime Dockerfile",
    )
    parser.add_argument(
        "--label-profile", default=None,
        help="profile read from the image label; a mismatch fails closed",
    )
    parser.add_argument(
        "--require-marker", action="store_true",
        help="fail when the baked profile marker is missing (boot path)",
    )
    parser.add_argument(
        "--skip-weights", action="store_true",
        help="skip the baked weight layout (runtime-only image)",
    )
    parser.add_argument(
        "--skip-runtime", action="store_true",
        help="skip installed versions and boot checks (local repository check)",
    )
    parser.add_argument(
        "--skip-workspace", action="store_true",
        help="skip the workspace layout (local workflow schema check)",
    )
    args = parser.parse_args()
    try:
        contract = h3_profile.resolve_profile(
            args.profile,
            marker_path=args.profile_marker,
            require_marker=True if args.require_marker else None,
        )
        if args.label_profile:
            contract = h3_profile.require_matching_label(
                args.label_profile, contract
            )
    except h3_profile.ProfileError as exc:
        print(f"FAIL {exc}", flush=True)
        return 1
    print(f"profile: {contract.name}", flush=True)
    baked_workflows = Path(
        os.environ.get("H3_WORKFLOWS", "/opt/h3/workflows")
    )
    if args.workflows is not None:
        sources = [args.workflows]
    elif args.skip_runtime and not baked_workflows.is_dir():
        sources = list(REPO_WORKFLOW_SOURCES[contract.name])
    else:
        sources = [baked_workflows]
    errors = []
    if not args.skip_workspace:
        errors.extend(check_workspace(
            args.workspace, args.comfyui, None, contract
        ))
        errors.extend(check_workflow_sources(sources, contract))
    elif any(source.is_dir() for source in sources):
        errors.extend(check_workflow_sources(sources, contract))
    if not args.skip_weights:
        errors.extend(check_weight_layout(args.comfyui / "models", contract))
    if not args.skip_runtime:
        errors.extend(check_runtime(
            args.comfyui, args.workspace, contract=contract
        ))
    if errors:
        for error in errors:
            print(f"FAIL {error}", flush=True)
        return 1
    print(
        f"MiniMax H3 {contract.name} image composition verified.", flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
