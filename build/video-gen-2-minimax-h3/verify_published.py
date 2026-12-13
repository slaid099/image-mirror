#!/usr/bin/env python3
"""Stream and verify the published MiniMax H3 weight layers without a full pull.

The final image is far larger than a standard runner can pull (Full alone
carries 80,323,193,368 raw weight bytes). This helper reads only the registry
manifest and its last weight layers (Full: twelve, Lite: nine), decompresses
each layer as a stream, writes the exact weight files to a workspace directory
and verifies:

* the compressed layer digest and byte count from the manifest descriptor;
* the uncompressed layer digest from the config's ``diff_ids``;
* every raw file's pinned size and, for split models, the pinned SHA-256 of
  the joined byte stream.

Only one compressed layer is in flight at a time and no compressed blob is
stored on disk. The extracted directory is what the runtime image mounts at
``/workspace/ComfyUI/models`` for the offline checks.

The profile comes from ``--profile`` (default ``full``) and is reconciled with
the ``dev.slaid098.minimax-h3.profile`` label of the published config. An image
of the other profile fails on the label, and a pre-label Full image that is
requested as Lite fails on its layer count, so a cross-profile verification can
never pass by accident.
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import h3_profile
import merge_minimax_h3 as merge_mod
import verify_weights

CHUNK_SIZE = 8 * 1024 * 1024
# Backward-compatible Full aliases; every function uses the selected profile.
EXPECTED_TOTAL_LAYERS = h3_profile.PROFILES["full"].total_layers
EXPECTED_WEIGHT_LAYERS = h3_profile.PROFILES["full"].weight_layers
MODEL_PREFIX = "workspace/ComfyUI/models/"


class VerificationError(RuntimeError):
    """A published weight layer or manifest violated the pinned contract."""


@dataclass(frozen=True)
class ExpectedFile:
    """One raw file that a weight layer must contain exactly once."""

    name: str
    model: str
    size: int
    part_index: int | None


@dataclass(frozen=True)
class Published:
    """The read-only final manifest view used for streaming."""

    digest: str
    layers: list
    diff_ids: list
    total_layers: int


class _HashingReader:
    """Hash and count exactly the bytes read from a stream."""

    def __init__(self, fileobj):
        self.fileobj = fileobj
        self.hasher = hashlib.sha256()
        self.count = 0

    def read(self, size=-1):
        """Read at most ``size`` bytes and hash them."""
        data = self.fileobj.read(size)
        if data:
            self.hasher.update(data)
            self.count += len(data)
        return data

    def hexdigest(self):
        """Return the digest of every byte read so far."""
        return self.hasher.hexdigest()


def expected_files(expected=None):
    """Return every raw layer file in the order the merge appends it."""
    files = {}
    contract = verify_weights.EXPECTED if expected is None else expected
    for model, (size, _sha, part_sizes) in contract.items():
        if part_sizes is None:
            files[model] = ExpectedFile(model, model, size, None)
            continue
        for index, part_size in enumerate(part_sizes):
            name = f"{model}.part{index:02d}"
            files[name] = ExpectedFile(name, model, part_size, index)
    return files


def required_bytes(expected=None):
    """Return the exact extracted size of every weight file."""
    return sum(entry.size for entry in expected_files(expected).values())


def profile_contract(profile=None):
    """Return the selected profile contract, defaulting to full."""
    if isinstance(profile, h3_profile.Profile):
        return profile
    return h3_profile.resolve_profile(profile, require_marker=False)


def check_disk_space(directory, expected=None):
    """Fail before streaming when the workspace cannot hold the weights."""
    needed = required_bytes(expected)
    free = shutil.disk_usage(directory).free
    if free < needed:
        raise VerificationError(
            f"{directory}: {free} bytes free, {needed} required for the weights"
        )
    return needed


class WeightSink:
    """Write streamed weight files once and verify the joined model hashes."""

    def __init__(self, directory, expected=None):
        self.directory = Path(directory)
        self.expected = dict(
            verify_weights.EXPECTED if expected is None else expected
        )
        self.files = expected_files(self.expected)
        self.seen = set()
        self.model_hashers = {
            model: hashlib.sha256() for model in self.expected
        }
        self.next_part = {
            model: 0
            for model, (_size, _sha, parts) in self.expected.items()
            if parts is not None
        }
        self.raw_bytes = 0

    def start(self, name, size):
        """Validate one tar member before its bytes are written."""
        entry = self.files.get(name)
        if entry is None:
            raise VerificationError(f"unexpected weight file {name}")
        if name in self.seen:
            raise VerificationError(f"duplicate weight file {name}")
        if size != entry.size:
            raise VerificationError(
                f"size: {name}: layer has {size}, pinned {entry.size}"
            )
        if entry.part_index is not None:
            expected = self.next_part[entry.model]
            if entry.part_index != expected:
                raise VerificationError(
                    f"part order: {name}: expected part{expected:02d}"
                )
        return entry

    def write(self, entry, source):
        """Stream one tar member to disk and hash the model byte stream."""
        target = self.directory / entry.name
        target.parent.mkdir(parents=True, exist_ok=True)
        hasher = self.model_hashers[entry.model]
        written = 0
        try:
            with target.open("xb") as handle:
                while written < entry.size:
                    chunk = source.read(
                        min(CHUNK_SIZE, entry.size - written)
                    )
                    if not chunk:
                        raise VerificationError(
                            f"truncated weight file {entry.name}"
                        )
                    handle.write(chunk)
                    hasher.update(chunk)
                    written += len(chunk)
                if source.read(1):
                    raise VerificationError(
                        f"oversized weight file {entry.name}"
                    )
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        self.seen.add(entry.name)
        self.raw_bytes += written
        if entry.part_index is not None:
            self.next_part[entry.model] += 1

    def finish(self):
        """Prove every file is present, exactly sized and correctly hashed."""
        missing = sorted(set(self.files) - self.seen)
        if missing:
            raise VerificationError(f"missing weight files: {missing}")
        for model, (_size, expected_sha, _parts) in self.expected.items():
            actual = self.model_hashers[model].hexdigest()
            if actual != expected_sha:
                raise VerificationError(
                    f"sha256: {model}: {actual} != {expected_sha}"
                )
        for entry in self.files.values():
            path = self.directory / entry.name
            if not path.is_file() or path.stat().st_size != entry.size:
                raise VerificationError(f"written file is wrong: {entry.name}")
        return {"files": len(self.files), "raw_bytes": self.raw_bytes}


def _weight_name(member_name, prefix=MODEL_PREFIX):
    """Map one root-relative layer path to a path below the models mount."""
    name = member_name.replace("\\", "/")
    while name.startswith("./"):
        name = name[2:]
    if name.startswith("/") or not name.startswith(prefix):
        raise VerificationError(f"unexpected layer path {member_name}")
    relative = name[len(prefix):]
    parts = Path(relative).parts
    if not relative or any(part in ("", ".", "..") for part in parts):
        raise VerificationError(f"unsafe layer path {member_name}")
    return relative


def verify_layer(stream, descriptor, diff_id, sink, label="weight layer"):
    """Stream one compressed OCI layer into the sink and verify its hashes."""
    merge_mod.check_layer_descriptor(descriptor, label)
    compressed = _HashingReader(stream)
    extracted = []
    try:
        with gzip.GzipFile(fileobj=compressed, mode="rb") as raw:
            uncompressed = _HashingReader(raw)
            archive = tarfile.open(fileobj=uncompressed, mode="r|")
            try:
                for member in archive:
                    if member.isdir():
                        # BuildKit records parent directories in the layer.
                        continue
                    if not member.isfile():
                        raise VerificationError(
                            f"{label}: unexpected non-file {member.name!r}"
                        )
                    name = _weight_name(member.name)
                    entry = sink.start(name, member.size)
                    source = archive.extractfile(member)
                    if source is None:
                        raise VerificationError(f"{label}: cannot read {name}")
                    sink.write(entry, source)
                    extracted.append(name)
            finally:
                archive.close()
            while uncompressed.read(CHUNK_SIZE):
                pass
        while compressed.read(CHUNK_SIZE):
            pass
    except (OSError, EOFError, tarfile.TarError, zlib.error) as exc:
        raise VerificationError(f"{label}: invalid layer stream: {exc}") from exc
    if compressed.count != descriptor["size"]:
        raise VerificationError(
            f"{label}: compressed size {compressed.count} != "
            f"{descriptor['size']}"
        )
    if "sha256:" + compressed.hexdigest() != descriptor["digest"]:
        raise VerificationError(f"{label}: compressed digest does not match")
    if "sha256:" + uncompressed.hexdigest() != diff_id:
        raise VerificationError(f"{label}: uncompressed diff_id does not match")
    if not extracted:
        raise VerificationError(f"{label}: no weight files")
    return extracted


def verify_weight_layers(
    layers, diff_ids, open_blob, directory, expected=None,
    weight_layers=None, profile=None,
):
    """Stream every weight layer and verify the whole published contract."""
    contract = profile_contract(profile)
    if weight_layers is None:
        weight_layers = contract.weight_layers
    pinned = sum(spec.layers for spec in merge_mod.group_specs(contract))
    if pinned != weight_layers:
        raise VerificationError(
            f"merge metadata defines {pinned} weight layers, "
            f"expected {weight_layers}"
        )
    if len(layers) != weight_layers or len(diff_ids) != weight_layers:
        raise VerificationError(
            f"expected {weight_layers} weight layers, got "
            f"{len(layers)} layers and {len(diff_ids)} diff_ids"
        )
    if expected is None:
        expected = contract.weights
    sink = WeightSink(directory, expected)
    for index, (descriptor, diff_id) in enumerate(zip(layers, diff_ids)):
        with open_blob(descriptor["digest"]) as stream:
            verify_layer(stream, descriptor, diff_id, sink, f"weight[{index}]")
    return sink.finish()


def load_published(
    registry, target_tag, expected_digest="", profile=None,
):
    """Resolve the published tag and enforce the selected profile's shape."""
    contract = profile_contract(profile)
    digest = merge_mod.tag_digest(registry, target_tag)
    if expected_digest:
        merge_mod.require_digest(expected_digest, "expected-final")
        if digest != expected_digest:
            raise VerificationError(
                f"{target_tag} is {digest}, expected {expected_digest}"
            )
    manifest = registry.manifest(digest)
    layers = manifest.get("layers")
    expected_layers = contract.total_layers
    if not isinstance(layers, list) or len(layers) != expected_layers:
        count = len(layers) if isinstance(layers, list) else "no"
        raise VerificationError(
            f"{target_tag}: {count} layers, expected {expected_layers} "
            f"for {contract.name}"
        )
    config = registry.config(manifest)
    labels = (config.get("config") or {}).get("Labels") or {}
    try:
        h3_profile.require_matching_label(
            labels.get(h3_profile.PROFILE_LABEL), contract
        )
    except h3_profile.ProfileError as exc:
        raise VerificationError(str(exc)) from exc
    diff_ids = config.get("rootfs", {}).get("diff_ids")
    if not isinstance(diff_ids, list) or len(diff_ids) != len(layers):
        raise VerificationError(
            f"{target_tag}: diff_ids do not match the {len(layers)} layers"
        )
    for index, layer in enumerate(layers):
        merge_mod.check_layer_descriptor(layer, f"final[{index}]")
    return Published(
        digest=digest,
        layers=layers[-contract.weight_layers:],
        diff_ids=diff_ids[-contract.weight_layers:],
        total_layers=len(layers),
    )


@contextmanager
def blob_stream(registry, digest):
    """Open one registry blob as a bounded read-only stream."""
    merge_mod.require_digest(digest, "blob")
    url = registry._url(f"/blobs/{digest}")
    response = None
    for refreshed in (False, True):
        request = urllib.request.Request(
            url, method="GET",
            headers={"Authorization": f"Bearer {registry.token}"},
        )
        try:
            response = merge_mod.merge.OPENER.open(request, timeout=600)
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and not refreshed:
                # GHCR tokens expire; a long stream must renew once and retry.
                exc.close()
                registry.token = registry._authenticate()
                continue
            detail = exc.read().decode("utf-8", "replace")[:500]
            exc.close()
            raise VerificationError(
                f"GET {url} -> {exc.code}: {detail}"
            ) from exc
    try:
        yield response
    finally:
        response.close()


def main():
    """Read the published manifest read-only and stream its weight layers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", default="slaid099/video-gen-2")
    parser.add_argument(
        "--profile", default=None,
        help="image profile to verify (default: full)",
    )
    parser.add_argument(
        "--target-tag", default=None,
        help="published tag (default: the profile's final tag)",
    )
    parser.add_argument("--expected-digest", default="")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        contract = h3_profile.resolve_profile(
            args.profile, require_marker=False
        )
        if args.target_tag is None:
            args.target_tag = contract.final_tag
        password = os.environ.get("GHCR_PAT")
        if not password:
            raise VerificationError(
                "GHCR_PAT is required for read-only registry access"
            )
        registry = merge_mod.merge.Registry(
            "ghcr.io", args.repository, "slaid099", password
        )
        published = load_published(
            registry, args.target_tag, args.expected_digest, contract
        )
        if args.weights_dir.exists() and any(args.weights_dir.iterdir()):
            raise VerificationError(
                f"{args.weights_dir} is not empty; refusing to mix weight sets"
            )
        args.weights_dir.mkdir(parents=True, exist_ok=True)
        needed = check_disk_space(
            args.weights_dir, expected=contract.weights
        )
        report = verify_weight_layers(
            published.layers,
            published.diff_ids,
            lambda digest: blob_stream(registry, digest),
            args.weights_dir,
            expected=contract.weights,
            profile=contract,
        )
    except (h3_profile.ProfileError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    summary = {
        **report,
        "repository": f"ghcr.io/{args.repository}",
        "profile": contract.name,
        "target_tag": args.target_tag,
        "target_digest": published.digest,
        "layers": published.total_layers,
        "weight_layers": len(published.layers),
        "required_bytes": needed,
        "verified": True,
    }
    text = json.dumps(summary, sort_keys=True)
    if args.report:
        args.report.write_text(text + "\n")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
