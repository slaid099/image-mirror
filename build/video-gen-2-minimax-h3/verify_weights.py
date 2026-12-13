#!/usr/bin/env python3
"""Verify or join the pinned MiniMax H3 video weights without a GPU.

The image never downloads weights. GHCR carries the two video DiTs and the text
encoder as ``.part00``, ``.part01`` ... segments below the 8 GiB layer limit, and
the two VAEs and the four turbo LoRAs as full files. ``verify`` hashes the
segments as a stream and never allocates a copy; a normal start joins the
segments once, verifies the joined bytes and removes the segments. Any foreign,
missing or out-of-order segment fails closed.
"""

import argparse
import hashlib
import os
import re
import shutil
from pathlib import Path

CHUNK_SIZE = 8 * 1024 * 1024
PART_INDEX = re.compile(r"\d{2}")

# relative path -> (size in bytes, sha256, expected part sizes or None)
#
# All non-LoRA files come from Comfy-Org/MiniMax-H3 at the pinned revision
# 4b53a35191437de05370da548e59aeabe2a5a09a. The ref2v 8-step LoRA only exists in
# lightx2v/Minimax-h3-Turbo at the pinned revision
# 30f485ed874aa44c8183348ad361c5eabad318da. Every digest below was read from
# the LFS pointer at that revision, not from a mutable main branch.
#
# The text encoder stays int8: NVFP4 needs Blackwell (sm_100) and A100 is
# Ampere, so the nvfp4 weights from the unbuilt fat spec cannot run there.
EXPECTED = {
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors": (
        20_970_379_616,
        "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
        (8_589_934_592, 8_589_934_592, 3_790_510_432),
    ),
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors": (
        20_970_379_616,
        "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
        (8_589_934_592, 8_589_934_592, 3_790_510_432),
    ),
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors": (
        27_141_342_152,
        "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
        (8_589_934_592, 8_589_934_592, 8_589_934_592, 1_371_538_376),
    ),
    "vae/minimax_h3_video_vae_int8_convrot.safetensors": (
        2_811_065_184,
        "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
        None,
    ),
    "vae/minimax_h3_audio_vae_fp32.safetensors": (
        605_254_808,
        "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
        None,
    ),
    "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors": (
        1_956_193_000,
        "2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e",
        None,
    ),
    "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors": (
        1_956_192_992,
        "c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc",
        None,
    ),
    "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors": (
        1_956_193_000,
        "5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c",
        None,
    ),
    "loras/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors": (
        1_956_193_000,
        "6a56f41ab4229c9dd845b9501bbd475ee57e112d846cf2e819d534a1ae928c5a",
        None,
    ),
}


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_parts(parts: list[Path]) -> str:
    """Hash the exact byte stream produced by concatenating split parts."""
    digest = hashlib.sha256()
    for path in parts:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
                digest.update(chunk)
    return digest.hexdigest()


def split_parts(path: Path) -> tuple[list[Path], list[str]]:
    """Return the ordered part files and any part-like name that is invalid.

    Only ``<name>.partNN`` with exactly two digits is accepted, the indexes
    must start at 00 and have no gaps. Everything else is reported instead of
    being silently skipped or concatenated out of order.
    """
    prefix = path.name + ".part"
    indexed: list[tuple[int, Path]] = []
    problems: list[str] = []
    if not path.parent.is_dir():
        return [], problems
    for candidate in path.parent.iterdir():
        if not candidate.name.startswith(prefix):
            continue
        suffix = candidate.name[len(prefix):]
        if candidate.is_file() and PART_INDEX.fullmatch(suffix):
            indexed.append((int(suffix), candidate))
        else:
            problems.append(f"unexpected part-like entry {candidate}")
    indexed.sort()
    indexes = [index for index, _candidate in indexed]
    if indexes != list(range(len(indexes))):
        problems.append(f"parts of {path.name} are not contiguous from part00")
    return [candidate for _index, candidate in indexed], problems


def check_parts(
    parts: list[Path], expected_sizes: tuple[int, ...], relative: str,
) -> list[str]:
    """Check the part count and every individual part size."""
    if len(parts) != len(expected_sizes):
        return [
            f"parts: {relative}: {len(parts)} parts, "
            f"expected {len(expected_sizes)}"
        ]
    errors = []
    for part, expected_size in zip(parts, expected_sizes):
        actual_size = part.stat().st_size
        if actual_size != expected_size:
            errors.append(
                f"part size: {part.name}: {actual_size} != {expected_size}"
            )
    return errors


def check_file(
    path: Path, relative: str, expected_size: int, expected_sha: str,
) -> list[str]:
    """Check one full file and return the list of mismatch messages."""
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        print(f"FAIL size {relative}", flush=True)
        return [f"size: {relative}: {actual_size} != {expected_size}"]
    print(f"Hashing {relative} ({actual_size} bytes)...", flush=True)
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha:
        print(f"FAIL sha256 {relative}", flush=True)
        return [f"sha256: {relative}: {actual_sha} != {expected_sha}"]
    print(f"OK {relative}", flush=True)
    return []


def verify_model(
    path: Path,
    relative: str,
    expected_size: int,
    expected_sha: str,
    expected_part_sizes: tuple[int, ...] | None,
    allow_parts: bool,
) -> list[str]:
    """Verify one model from its full file or, when allowed, its part stream."""
    parts, problems = split_parts(path)
    if problems:
        for problem in problems:
            print(f"FAIL {problem}", flush=True)
        return problems
    if path.is_file():
        return check_file(path, relative, expected_size, expected_sha)
    if allow_parts and parts:
        if expected_part_sizes is None:
            print(f"FAIL {relative} must be a full file", flush=True)
            return [f"split: {relative} must be a full file"]
        part_errors = check_parts(parts, expected_part_sizes, relative)
        if part_errors:
            for error in part_errors:
                print(f"FAIL {error}", flush=True)
            return part_errors
        actual_size = sum(part.stat().st_size for part in parts)
        if actual_size != expected_size:
            print(f"FAIL size {relative}", flush=True)
            return [f"size: {relative}: {actual_size} != {expected_size}"]
        print(
            f"Hashing {relative} from {len(parts)} parts "
            f"({actual_size} bytes)...",
            flush=True,
        )
        actual_sha = sha256_parts(parts)
        if actual_sha != expected_sha:
            print(f"FAIL sha256 {relative}", flush=True)
            return [f"sha256: {relative}: {actual_sha} != {expected_sha}"]
        print(f"OK {relative}", flush=True)
        return []
    print(f"FAIL missing {relative}", flush=True)
    return [f"missing: {relative}"]


def verify_models(
    models_dir: Path, allow_parts: bool = False, expected=EXPECTED,
) -> list[str]:
    """Check every required model and return the collected error messages."""
    errors: list[str] = []
    for relative, (expected_size, expected_sha, part_sizes) in expected.items():
        errors.extend(verify_model(
            models_dir / relative, relative, expected_size, expected_sha,
            part_sizes, allow_parts,
        ))
    return errors


def join_models(models_dir: Path, expected=EXPECTED) -> list[str]:
    """Join split weights once, verify every byte and drop the parts.

    A complete file is verified as is and never rebuilt. The DiTs and the text
    encoder are handled one at a time so the disk holds at most one joined copy
    on top of the remaining parts.
    """
    errors: list[str] = []
    for relative, (expected_size, expected_sha, part_sizes) in expected.items():
        path = models_dir / relative
        parts, problems = split_parts(path)
        if problems:
            for problem in problems:
                print(f"FAIL {problem}", flush=True)
            errors.extend(problems)
            continue
        if path.is_file():
            file_errors = check_file(path, relative, expected_size, expected_sha)
            if not file_errors:
                if parts:
                    print(
                        f"Removing {len(parts)} left-over parts of {relative}",
                        flush=True,
                    )
                    for part in parts:
                        part.unlink()
                continue
            if part_sizes is None or not parts:
                errors.extend(file_errors)
                continue
            print(
                f"Rebuilding {relative}: the full file failed verification",
                flush=True,
            )
            path.unlink()
        if not parts:
            print(f"FAIL missing {relative}", flush=True)
            errors.append(f"missing: {relative}")
            continue
        if part_sizes is None:
            print(f"FAIL {relative} must not be split", flush=True)
            errors.append(f"split: {relative} must be a full file")
            continue
        part_errors = check_parts(parts, part_sizes, relative)
        if part_errors:
            for error in part_errors:
                print(f"FAIL {error}", flush=True)
            errors.extend(part_errors)
            continue
        free = shutil.disk_usage(path.parent).free
        if free < expected_size:
            print(f"FAIL disk space for {relative}", flush=True)
            errors.append(
                f"disk: {relative}: need {expected_size} bytes, {free} free"
            )
            continue
        print(
            f"Joining {relative} from {len(parts)} parts "
            f"({expected_size} bytes)...",
            flush=True,
        )
        try:
            with path.open("wb") as target:
                for part in parts:
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, target, CHUNK_SIZE)
                target.flush()
                os.fsync(target.fileno())
        except OSError as exc:
            path.unlink(missing_ok=True)
            print(f"FAIL join {relative}", flush=True)
            errors.append(f"join: {relative}: {exc}")
            continue
        file_errors = check_file(path, relative, expected_size, expected_sha)
        if file_errors:
            errors.extend(file_errors)
            path.unlink(missing_ok=True)
            continue
        for part in parts:
            part.unlink()
        print(f"Joined and verified {relative}", flush=True)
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--allow-parts",
        action="store_true",
        help="verify split parts as a stream without joining them on disk",
    )
    mode.add_argument(
        "--join-parts",
        action="store_true",
        help="join split parts once, verify the result and remove the parts",
    )
    args = parser.parse_args()
    if args.join_parts:
        errors = join_models(args.models_dir)
    else:
        errors = verify_models(args.models_dir, allow_parts=args.allow_parts)
    if errors:
        for error in errors:
            print(error, flush=True)
        return 1
    if args.join_parts:
        print("All MiniMax H3 video weights joined and verified.", flush=True)
    else:
        print("All MiniMax H3 video weights verified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
