#!/usr/bin/env python3
"""Publish the MiniMax H3 video image from one runtime and four weight groups.

The existing ``article-gen-h3-ming/merge_manifests.py`` helper hard-codes the
``slaid099/article-gen`` repository, so this script owns the GHCR repository
choice (``--repository slaid099/video-gen-2`` by default) and pins every part of
the merge to an explicit manifest digest. A tag that moved between resolution
and merge aborts before anything is published.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
from collections import namedtuple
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
TOTAL_WEIGHT_BYTES = 72_498_421_376

GroupSpec = namedtuple("GroupSpec", "key tag layers bytes")


def group_specs():
    """Return the four weight groups in final layer order."""
    return (
        GroupSpec("fl2va", "minimax-h3-fl2va", 3, 20_970_379_616),
        GroupSpec("ref2va", "minimax-h3-ref2va", 3, 20_970_379_616),
        GroupSpec("te", "minimax-h3-te", 4, 27_141_342_152),
        GroupSpec("vae", "minimax-h3-vae", 1, 3_416_319_992),
    )


def require_digest(digest, label):
    """Reject a missing or malformed digest before any registry work."""
    if not digest or not DIGEST_PATTERN.fullmatch(digest):
        raise RuntimeError(
            f"--{label}-digest must be sha256:<64 lowercase hex>, got {digest!r}"
        )
    return digest


def tag_digest(registry, tag):
    """Return the digest a tag currently resolves to, never its layers."""
    _status, headers, body = registry._request(
        "GET", f"/manifests/{tag}", headers={"Accept": merge.ACCEPT}
    )
    digest = headers.get("docker-content-digest")
    if digest:
        return digest
    return "sha256:" + hashlib.sha256(body).hexdigest()


def optional_tag_digest(registry, tag):
    """Return a tag digest or None when the tag does not exist."""
    try:
        return tag_digest(registry, tag)
    except RuntimeError as exc:
        if "-> 404:" in str(exc):
            return None
        raise


def pinned_image(registry, tag, digest, label):
    """Resolve one image by digest and prove the tag still points at it."""
    require_digest(digest, label)
    current = tag_digest(registry, tag)
    if current != digest:
        raise RuntimeError(
            f"{tag} now points to {current}, expected {digest}"
        )
    return registry.manifest(digest)


def weight_group(registry, spec, tag, digest):
    """Resolve one weight group and check its layer count and byte total."""
    image = pinned_image(registry, tag, digest, spec.key)
    config = registry.config(image)
    group = merge._weight_group(image, config, spec.layers, spec.key)
    actual = sum(layer["size"] for layer in group[0])
    if actual != spec.bytes:
        raise RuntimeError(
            f"{spec.key} weight layers are {actual} bytes, "
            f"expected {spec.bytes}"
        )
    return group


def combined(registry, args):
    """Build the final layer list and config from runtime plus weight groups."""
    runtime_digest = require_digest(args.runtime_digest, "runtime")
    runtime = pinned_image(
        registry, args.runtime_tag, runtime_digest, "runtime"
    )
    runtime_config = registry.config(runtime)
    groups = []
    for group in group_specs():
        groups.append(weight_group(
            registry, group, getattr(args, f"{group.key}_tag"),
            getattr(args, f"{group.key}_digest"),
        ))
    layers, config = merge._combined_config(runtime, runtime_config, groups)
    weight_bytes = sum(
        layer["size"] for group in groups for layer in group[0]
    )
    if weight_bytes != TOTAL_WEIGHT_BYTES:
        raise RuntimeError(
            f"weight layers are {weight_bytes} bytes, "
            f"expected {TOTAL_WEIGHT_BYTES}"
        )
    return {
        "runtime": runtime,
        "runtime_config": runtime_config,
        "groups": groups,
        "layers": layers,
        "config": config,
        "runtime_digest": runtime_digest,
        "weight_bytes": weight_bytes,
    }


def summary(registry, args, document):
    """Return the JSON summary printed for a check or a publication."""
    return {
        "registry": registry.host,
        "repository": registry.repository,
        "tag": args.target_tag,
        "runtime_digest": document["runtime_digest"],
        "groups": {
            group.key: getattr(args, f"{group.key}_digest")
            for group in group_specs()
        },
        "layers": len(document["layers"]),
        "weight_layers": sum(len(group[0]) for group in document["groups"]),
        "weight_bytes": document["weight_bytes"],
    }


def merge_minimax(registry, args):
    """Publish the final manifest or, with --check-only, validate the inputs."""
    if args.target_tag == "latest":
        raise RuntimeError("refusing to publish the latest tag")
    document = combined(registry, args)
    if args.check_only:
        print(json.dumps({
            **summary(registry, args, document), "published": False,
        }, sort_keys=True))
        return summary(registry, args, document)
    if optional_tag_digest(registry, args.target_tag) is not None:
        raise RuntimeError(
            f"{args.target_tag} already exists; refusing to overwrite it"
        )
    for descriptor in document["layers"]:
        registry.require_blob(descriptor["digest"])
    config_bytes = json.dumps(
        document["config"], sort_keys=True, separators=(",", ":")
    ).encode()
    manifest = {
        "schemaVersion": 2,
        "mediaType": merge.OCI_MANIFEST,
        "config": {
            "mediaType": merge.OCI_CONFIG,
            "digest": registry.upload_blob(config_bytes),
            "size": len(config_bytes),
        },
        "layers": document["layers"],
    }
    registry.put_manifest(args.target_tag, manifest)
    print(json.dumps({
        **summary(registry, args, document), "published": True,
    }, sort_keys=True))
    return summary(registry, args, document)


def verify_target(registry, args):
    """Verify that the published final manifest matches the pinned inputs."""
    document = combined(registry, args)
    digest = tag_digest(registry, args.target_tag)
    manifest = registry.manifest(digest)
    config = registry.config(manifest)
    if manifest.get("layers") != document["layers"]:
        raise RuntimeError(f"{args.target_tag} layers do not match the groups")
    if config != document["config"]:
        raise RuntimeError(
            f"{args.target_tag} config does not match the runtime config"
        )
    for descriptor in manifest["layers"]:
        registry.require_blob(descriptor["digest"])
    print(json.dumps({
        **summary(registry, args, document),
        "target_digest": digest,
        "verified": True,
    }, sort_keys=True))
    return digest


def main():
    """Parse registry tags and digests and run the requested mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repository", default="slaid099/video-gen-2",
        help="GHCR repository that receives the final manifest",
    )
    parser.add_argument("--runtime-tag", default="minimax-h3-runtime")
    parser.add_argument("--runtime-digest", required=True)
    parser.add_argument("--fl2va-tag", default="minimax-h3-fl2va")
    parser.add_argument("--fl2va-digest", required=True)
    parser.add_argument("--ref2va-tag", default="minimax-h3-ref2va")
    parser.add_argument("--ref2va-digest", required=True)
    parser.add_argument("--te-tag", default="minimax-h3-te")
    parser.add_argument("--te-digest", required=True)
    parser.add_argument("--vae-tag", default="minimax-h3-vae")
    parser.add_argument("--vae-digest", required=True)
    parser.add_argument("--target-tag", default="minimax-h3-v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only", action="store_true",
        help="validate the pinned groups without publishing",
    )
    mode.add_argument(
        "--verify-target", action="store_true",
        help="compare the published final manifest with the pinned groups",
    )
    args = parser.parse_args()
    password = os.environ.get("GHCR_PAT")
    if not password:
        raise SystemExit("GHCR_PAT is required for registry access")
    registry = merge.Registry(
        "ghcr.io", args.repository, "slaid099", password
    )
    if args.verify_target:
        verify_target(registry, args)
    else:
        merge_minimax(registry, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
