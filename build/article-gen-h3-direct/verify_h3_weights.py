#!/usr/bin/env python3
"""Verify or join the exact MiniMax H3 Direct INT8 weights before ComfyUI starts.

The image never downloads weights. The GHCR weight layers carry the DiT and the
text encoder as ``.part00``, ``.part01``, ... segments and the VAE as one full
file. ``verify`` hashes the segments as a stream and never allocates a copy; a
normal start joins the segments once, verifies the joined bytes and removes the
segments. Any foreign, missing or out-of-order segment fails closed.
"""

import argparse
import hashlib
import os
import re
import shutil
from pathlib import Path

CHUNK_SIZE = 8 * 1024 * 1024

EXPECTED = {
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors": (
        20_979_314_802,
        "83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622",
    ),
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors": (
        27_141_342_152,
        "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
    ),
    "vae/minimax_h3_image_vae_fp16.safetensors": (
        1_168_505_312,
        "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af",
    ),
}

SPLIT_MODELS = {
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
}

PART_INDEX = re.compile(r"\d{2}")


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


def split_parts(path: Path):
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


def check_file(path: Path, relative: str, expected_size: int, expected_sha: str):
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
    path: Path, relative: str, expected_size: int, expected_sha: str,
    allow_parts: bool,
):
    """Verify one model from its full file or, when allowed, its part stream."""
    parts, problems = split_parts(path)
    if problems:
        for problem in problems:
            print(f"FAIL {problem}", flush=True)
        return problems
    if path.is_file():
        return check_file(path, relative, expected_size, expected_sha)
    if allow_parts and parts:
        if relative not in SPLIT_MODELS:
            print(f"FAIL {relative} must be a full file", flush=True)
            return [f"split: {relative} must be a full file"]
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


def verify_models(models_dir: Path, allow_parts: bool = False) -> list[str]:
    """Check every required model and return the collected error messages."""
    errors: list[str] = []
    for relative, (expected_size, expected_sha) in EXPECTED.items():
        errors.extend(verify_model(
            models_dir / relative, relative, expected_size, expected_sha,
            allow_parts,
        ))
    return errors


def join_models(models_dir: Path) -> list[str]:
    """Join split weights once, verify every byte and drop the parts.

    A complete file is verified as is and never rebuilt. The DiT and the text
    encoder are handled one at a time so the disk holds at most one joined copy
    on top of the remaining parts.
    """
    errors: list[str] = []
    for relative, (expected_size, expected_sha) in EXPECTED.items():
        path = models_dir / relative
        parts, problems = split_parts(path)
        if problems:
            for problem in problems:
                print(f"FAIL {problem}", flush=True)
            errors.extend(problems)
            continue
        if path.is_file():
            file_errors = check_file(
                path, relative, expected_size, expected_sha
            )
            errors.extend(file_errors)
            if not file_errors and parts:
                print(
                    f"Removing {len(parts)} left-over parts of {relative}",
                    flush=True,
                )
                for part in parts:
                    part.unlink()
            continue
        if not parts:
            print(f"FAIL missing {relative}", flush=True)
            errors.append(f"missing: {relative}")
            continue
        if relative not in SPLIT_MODELS:
            print(f"FAIL {relative} must not be split", flush=True)
            errors.append(f"split: {relative} must be a full file")
            continue
        parts_size = sum(part.stat().st_size for part in parts)
        if parts_size != expected_size:
            print(f"FAIL size {relative}", flush=True)
            errors.append(
                f"size: {relative}: parts total {parts_size} != {expected_size}"
            )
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
            f"({parts_size} bytes)...",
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
        print("All H3 Direct INT8 model weights joined and verified.", flush=True)
    else:
        print("All H3 Direct INT8 model weights verified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
