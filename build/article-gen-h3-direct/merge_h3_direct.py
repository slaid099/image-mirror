#!/usr/bin/env python3
"""Publish the H3 Direct INT8 image from its runtime and the H3 weight group.

The final manifest is always assembled from a digest reference to the shared
``h3ming-h3-weights`` package. The tag is only re-checked against that digest so
a moved mutable tag can never smuggle different layers into the final image.
"""

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

MERGE_MODULE = (
    Path(__file__).resolve().parents[1]
    / "article-gen-h3-ming"
    / "merge_manifests.py"
)
spec = importlib.util.spec_from_file_location("merge_manifests", MERGE_MODULE)
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)

DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
H3_WEIGHT_BYTES = 43_255_708_595


def _require_digest(digest: str) -> str:
    """Reject a missing or malformed digest before any registry work."""
    if not digest or not DIGEST_PATTERN.fullmatch(digest):
        raise RuntimeError(
            f"--h3-digest must be sha256:<64 lowercase hex>, got {digest!r}"
        )
    return digest


def _tag_digest(registry, tag: str) -> str:
    """Return the digest a tag currently resolves to, never its layers."""
    _status, headers, body = registry._request(
        "GET", f"/manifests/{tag}", headers={"Accept": merge.ACCEPT}
    )
    digest = headers.get("docker-content-digest")
    if digest:
        return digest
    return "sha256:" + hashlib.sha256(body).hexdigest()


def _weight_group(registry, args):
    """Resolve and validate the shared H3 weight group by digest."""
    digest = _require_digest(args.h3_digest)
    current = _tag_digest(registry, args.h3_tag)
    if current != digest:
        raise RuntimeError(
            f"{args.h3_tag} now points to {current}, expected {digest}"
        )
    image = registry.manifest(digest)
    config = registry.config(image)
    group = merge._weight_group(image, config, args.h3_layers, "h3")
    weight_bytes = sum(layer["size"] for layer in group[0])
    if weight_bytes != H3_WEIGHT_BYTES:
        raise RuntimeError(
            f"h3 weight layers are {weight_bytes} bytes, "
            f"expected {H3_WEIGHT_BYTES}"
        )
    return digest, group, weight_bytes


def merge_direct(registry, args) -> None:
    """Merge one runtime with the digest-pinned H3 weight group."""
    digest, group, weight_bytes = _weight_group(registry, args)
    if args.check_only:
        print(json.dumps({
            "registry": registry.host,
            "repository": registry.repository,
            "h3_tag": args.h3_tag,
            "h3_digest": digest,
            "weight_layers": len(group[0]),
            "weight_bytes": weight_bytes,
        }, sort_keys=True))
        return
    runtime = registry.manifest(args.runtime_tag)
    runtime_config = registry.config(runtime)
    layers, combined_config = merge._combined_config(
        runtime, runtime_config, [group]
    )
    for descriptor in layers:
        registry.require_blob(descriptor["digest"])
    config_bytes = json.dumps(
        combined_config, sort_keys=True, separators=(",", ":")
    ).encode()
    manifest = {
        "schemaVersion": 2,
        "mediaType": merge.OCI_MANIFEST,
        "config": {
            "mediaType": merge.OCI_CONFIG,
            "digest": registry.upload_blob(config_bytes),
            "size": len(config_bytes),
        },
        "layers": layers,
    }
    registry.put_manifest(args.target_tag, manifest)
    print(json.dumps({
        "registry": registry.host,
        "repository": registry.repository,
        "tag": args.target_tag,
        "h3_digest": digest,
        "layers": len(layers),
        "weight_layers": len(group[0]),
        "weight_bytes": weight_bytes,
    }, sort_keys=True))


def main() -> int:
    """Parse registry tags and publish the combined H3 Direct image."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", choices=["ghcr"], default="ghcr")
    parser.add_argument("--runtime-tag", default="h3-direct-int8-v1-runtime")
    parser.add_argument("--h3-tag", default="h3ming-h3-weights")
    parser.add_argument("--h3-digest", required=True)
    parser.add_argument("--target-tag", default="h3-direct-int8-v1")
    parser.add_argument("--h3-layers", type=int, default=8)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="resolve and validate the weight group without publishing",
    )
    args = parser.parse_args()
    _require_digest(args.h3_digest)
    for registry in merge._registries({args.registry}):
        merge_direct(registry, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
