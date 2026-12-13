#!/usr/bin/env python3
"""Validate the nine API workflows against the live ComfyUI object schema.

Static checks in ``verify_image.py`` prove the graph shape and the pinned file
names. This helper proves the documents match the node schemas that the image
actually registered: every class exists, every literal input is a declared
input, every filename is a selectable option and the SaveVideo dynamic combo
carries the expected value. Nothing is queued and no GPU is needed.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
DEFAULT_WORKFLOWS = Path(
    os.environ.get("H3_WORKFLOWS", "/opt/h3/workflows")
)
SAVE_FORMAT_ROOT = "auto"
SAVE_FORMAT_CODEC = "auto"


def fetch_object_info(base_url=COMFY_URL):
    """Return the complete object_info document."""
    return json.loads(
        urllib.request.urlopen(f"{base_url}/object_info", timeout=120).read()
    )


def _schema_inputs(info, node_class):
    """Return required and optional inputs of one class, flattened."""
    payload = info[node_class].get("input", {})
    return {
        **payload.get("required", {}),
        **payload.get("optional", {}),
    }


def _options(spec):
    """Return the string combo options of one input spec."""
    if not isinstance(spec, list) or not spec:
        return []
    if isinstance(spec[0], list):
        return [option for option in spec[0] if isinstance(option, str)]
    if len(spec) > 1 and isinstance(spec[1], dict):
        values = spec[1].get("options")
        return [value for value in values or [] if isinstance(value, str)]
    return []


def validate_document(document, info, name):
    """Return the schema mismatches of one workflow document."""
    errors = []
    if not isinstance(document, dict) or not document:
        return [f"{name}: no nodes"]
    for node_id, node in document.items():
        node_class = node.get("class_type")
        if node_class not in info:
            errors.append(f"{name}: node {node_id} class {node_class} is absent")
            continue
        schema = _schema_inputs(info, node_class)
        for key, value in node.get("inputs", {}).items():
            base = key.split(".", 1)[0]
            if key not in schema and base not in schema:
                errors.append(
                    f"{name}: {node_class}.{key} is not a declared input"
                )
                continue
            if isinstance(value, list):
                target_id = value[0]
                if target_id not in document:
                    errors.append(
                        f"{name}: {node_id}.{key} references missing node "
                        f"{target_id}"
                    )
                continue
            spec = schema.get(key, schema.get(base, []))
            options = _options(spec)
            if isinstance(value, str) and options and value not in options:
                errors.append(
                    f"{name}: {node_id}.{key} value {value!r} is not an option"
                )
    savers = [
        node for node in document.values()
        if node.get("class_type") == "SaveVideo"
    ]
    if len(savers) != 1:
        errors.append(f"{name}: expected one SaveVideo")
    else:
        inputs = savers[0].get("inputs", {})
        fmt = inputs.get("format")
        codec = inputs.get("format.codec")
        if fmt != SAVE_FORMAT_ROOT or codec != SAVE_FORMAT_CODEC:
            errors.append(
                f"{name}: SaveVideo format is {fmt!r}/{codec!r}, expected "
                f"{SAVE_FORMAT_ROOT!r}/{SAVE_FORMAT_CODEC!r}"
            )
        if "codec" in inputs:
            errors.append(f"{name}: SaveVideo sets a top-level codec input")
    return errors


def validate_directory(workflows_dir, info=None, base_url=COMFY_URL):
    """Validate every workflow file in a directory."""
    if info is None:
        info = fetch_object_info(base_url)
    errors = []
    paths = sorted(workflows_dir.glob("*.json"))
    if not paths:
        errors.append(f"{workflows_dir}: no workflows")
    for path in paths:
        try:
            document = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}: invalid JSON: {exc}")
            continue
        errors.extend(validate_document(document, info, path.name))
    return errors


def main():
    """Validate the image workflows and fail closed on any mismatch."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflows", type=Path, default=DEFAULT_WORKFLOWS)
    parser.add_argument("--url", default=COMFY_URL)
    args = parser.parse_args()
    try:
        errors = validate_directory(args.workflows, base_url=args.url)
    except (OSError, urllib.error.HTTPError) as exc:
        print(f"FAIL object_info: {exc}", flush=True)
        return 1
    if errors:
        for error in errors:
            print(f"FAIL {error}", flush=True)
        return 1
    count = len(list(args.workflows.glob("*.json")))
    print(f"{count} API workflows match the live node schema.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
