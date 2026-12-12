#!/usr/bin/env python3
"""Verify the exact baked Qwen Image 2.1 Turbo model files."""

import argparse
import hashlib
import os
from pathlib import Path

EXPECTED = {
    "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors": (
        7_256_787_829,
        "8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c",
    ),
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors": (
        9_350_798_360,
        "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
    ),
    "vae/qwen_image_2.1_vae_bf16.safetensors": (
        675_509_688,
        "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
    ),
}

CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_models(models_dir: Path) -> list[str]:
    """Check every required model's size and digest and return error messages."""
    errors = []
    for relative, (expected_size, expected_sha) in EXPECTED.items():
        path = models_dir / relative
        if not path.is_file():
            errors.append(f"missing: {relative}")
            print(f"FAIL missing {relative}", flush=True)
            continue
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            errors.append(f"size: {relative}: {actual_size} != {expected_size}")
            print(f"FAIL size {relative}", flush=True)
            continue
        print(f"Hashing {relative} ({actual_size} bytes)...", flush=True)
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            errors.append(f"sha256: {relative}: {actual_sha} != {expected_sha}")
            print(f"FAIL sha256 {relative}", flush=True)
            continue
        print(f"OK {relative}", flush=True)
    return errors


def main() -> int:
    """Parse arguments and fail closed when any baked weight is invalid."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(
            os.environ.get("COMFYUI_MODELS_DIR", "/workspace/ComfyUI/models")
        ),
    )
    args = parser.parse_args()
    errors = verify_models(args.models_dir)
    if errors:
        for error in errors:
            print(error, flush=True)
        return 1
    print("All Qwen Image 2.1 Turbo model weights verified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
