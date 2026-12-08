#!/usr/bin/env python3
"""Verify the exact baked MiniMax H3 model files before ComfyUI starts."""

import argparse
import hashlib
import os
from pathlib import Path

EXPECTED = {
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors": (
        20_979_314_802,
        "83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622",
    ),
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors": (
        27_141_342_152,
        "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
    ),
    "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors": (
        7_343_591_088,
        "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c",
    ),
    "vae/minimax_h3_image_vae_fp16.safetensors": (
        1_168_505_312,
        "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af",
    ),
}


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_parts(parts: list[Path]) -> str:
    """Hash the exact byte stream produced by concatenating split parts."""
    digest = hashlib.sha256()
    for path in parts:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def model_parts(path: Path) -> list[Path]:
    """Return a model's split parts in shell concatenation order."""
    return sorted(path.parent.glob(f"{path.name}.part??"))


def verify_models(models_dir: Path, allow_parts: bool = False) -> list[str]:
    """Check every required model's size and digest and return error messages."""
    errors = []
    for relative, (expected_size, expected_sha) in EXPECTED.items():
        path = models_dir / relative
        parts = model_parts(path)
        if path.is_file():
            actual_size = path.stat().st_size
            source = path
        elif allow_parts and parts:
            actual_size = sum(part.stat().st_size for part in parts)
            source = parts
        else:
            errors.append(f"missing: {relative}")
            print(f"FAIL missing {relative}", flush=True)
            continue
        if actual_size != expected_size:
            errors.append(
                f"size: {relative}: {actual_size} != {expected_size}"
            )
            print(f"FAIL size {relative}", flush=True)
            continue
        print(f"Hashing {relative} ({actual_size} bytes)...", flush=True)
        actual_sha = (
            sha256_file(source) if isinstance(source, Path)
            else sha256_parts(source)
        )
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
    parser.add_argument(
        "--allow-parts",
        action="store_true",
        help="verify split parts as a stream without joining them on disk",
    )
    args = parser.parse_args()
    errors = verify_models(args.models_dir, allow_parts=args.allow_parts)
    if errors:
        for error in errors:
            print(error, flush=True)
        return 1
    print("All H3 model weights verified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())