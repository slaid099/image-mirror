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
EXPECTED_TOTAL_LAYERS = 30
EXPECTED_WEIGHT_LAYERS = 11

GroupSpec = namedtuple("GroupSpec", "key tag layers")


def group_specs():
    """Return the four weight groups in final layer order.

    ``layers`` is the number of OCI layer descriptors per group. The merge
    cannot compare raw model bytes: a layer descriptor's ``size`` is the
    compressed registry blob size. Raw sizes and SHA-256 hashes are checked
    after extraction by ``verify_weights.py`` and ``verify_image.py``.
    """
    return (
        GroupSpec("fl2va", "minimax-h3-fl2va", 3),
        GroupSpec("ref2va", "minimax-h3-ref2va", 3),
        GroupSpec("te", "minimax-h3-te", 4),
        GroupSpec("vae", "minimax-h3-vae", 1),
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


def resolve_digests(registry, args):
    """Fill missing group digests from their current tags, read-only.

    Recovery verification runs after the build and must not depend on digests
    being passed again. The resolved values are still pinned: ``combined``
    re-reads every tag and aborts if it moved.
    """
    for group in group_specs():
        field = f"{group.key}_digest"
        if getattr(args, field) is None:
            setattr(args, field, tag_digest(
                registry, getattr(args, f"{group.key}_tag")
            ))
    if args.runtime_digest is None:
        args.runtime_digest = tag_digest(registry, args.runtime_tag)
    return args


def check_layer_descriptor(layer, label):
    """Validate one compressed OCI layer descriptor without reading its blob."""
    if not isinstance(layer, dict):
        raise RuntimeError(f"{label}: layer descriptor is not an object")
    digest = layer.get("digest")
    if not isinstance(digest, str) or not DIGEST_PATTERN.fullmatch(digest):
        raise RuntimeError(f"{label}: invalid layer digest {digest!r}")
    size = layer.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise RuntimeError(
            f"{label}: invalid compressed layer size {size!r}"
        )
    media_type = layer.get("mediaType")
    if not isinstance(media_type, str) or not media_type:
        raise RuntimeError(f"{label}: invalid layer mediaType {media_type!r}")


def weight_group(registry, spec, tag, digest):
    """Resolve one weight group and check its layer/diff_id descriptors.

    Only descriptor shape and count are checked here. The descriptor ``size``
    is the compressed registry blob size, so raw model bytes are deliberately
    left to the offline verifiers.
    """
    image = pinned_image(registry, tag, digest, spec.key)
    config = registry.config(image)
    group = merge._weight_group(image, config, spec.layers, spec.key)
    layers, diff_ids = group[0], group[1]
    if len(layers) != spec.layers or len(diff_ids) != spec.layers:
        raise RuntimeError(
            f"{spec.key}: selected {len(layers)} layers and "
            f"{len(diff_ids)} diff_ids, expected {spec.layers} of each"
        )
    for index, layer in enumerate(layers):
        check_layer_descriptor(layer, f"{spec.key}[{index}]")
    for index, diff_id in enumerate(diff_ids):
        if not isinstance(diff_id, str) or not DIGEST_PATTERN.fullmatch(diff_id):
            raise RuntimeError(
                f"{spec.key}[{index}]: invalid diff_id {diff_id!r}"
            )
    return group


def combined(registry, args):
    """Build the final layer list and config from runtime plus weight groups."""
    runtime_digest = require_digest(args.runtime_digest, "runtime")
    runtime = pinned_image(
        registry, args.runtime_tag, runtime_digest, "runtime"
    )
    runtime_config = registry.config(runtime)
    for index, layer in enumerate(runtime.get("layers", [])):
        check_layer_descriptor(layer, f"runtime[{index}]")
    groups = []
    for group in group_specs():
        groups.append(weight_group(
            registry, group, getattr(args, f"{group.key}_tag"),
            getattr(args, f"{group.key}_digest"),
        ))
    layers, config = merge._combined_config(runtime, runtime_config, groups)
    for index, layer in enumerate(layers):
        check_layer_descriptor(layer, f"final[{index}]")
    diff_ids = config["rootfs"]["diff_ids"]
    for index, diff_id in enumerate(diff_ids):
        if not isinstance(diff_id, str) or not DIGEST_PATTERN.fullmatch(diff_id):
            raise RuntimeError(f"final[{index}]: invalid diff_id {diff_id!r}")
    if len(layers) != len(diff_ids):
        raise RuntimeError(
            "final config diff_ids do not match the layer descriptors"
        )
    if len(layers) != len(merge._non_empty_history(config)):
        raise RuntimeError(
            "final config history does not match the layer descriptors"
        )
    return {
        "runtime": runtime,
        "runtime_config": runtime_config,
        "groups": groups,
        "layers": layers,
        "config": config,
        "runtime_digest": runtime_digest,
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


def _matching_target(registry, args):
    """Return the published manifest and its recomposition after shape checks."""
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
    return document, digest, manifest


def verify_target(registry, args):
    """Verify that the published final manifest matches the pinned inputs."""
    document, digest, manifest = _matching_target(registry, args)
    for descriptor in manifest["layers"]:
        registry.require_blob(descriptor["digest"])
    print(json.dumps({
        **summary(registry, args, document),
        "target_digest": digest,
        "verified": True,
    }, sort_keys=True))
    return digest


def verify_published(registry, args):
    """Verify an already-published final image without publishing anything.

    The group digests may be omitted (``resolve_digests`` fills them from the
    temporary tags) but every tag is still re-read and pinned. The final
    manifest must match the recomposed runtime plus weight groups, the exact
    expected target digest when one is given, and the 30/11 layer contract.
    """
    document, digest, manifest = _matching_target(registry, args)
    expected = getattr(args, "expected_target_digest", None)
    if expected:
        require_digest(expected, "expected-target")
        if digest != expected:
            raise RuntimeError(
                f"{args.target_tag} is {digest}, expected {expected}"
            )
    total_layers = len(manifest["layers"])
    weight_layers = sum(len(group[0]) for group in document["groups"])
    if total_layers != EXPECTED_TOTAL_LAYERS:
        raise RuntimeError(
            f"{args.target_tag} has {total_layers} layers, "
            f"expected {EXPECTED_TOTAL_LAYERS}"
        )
    if weight_layers != EXPECTED_WEIGHT_LAYERS:
        raise RuntimeError(
            f"{args.target_tag} has {weight_layers} weight layers, "
            f"expected {EXPECTED_WEIGHT_LAYERS}"
        )
    for descriptor in manifest["layers"]:
        registry.require_blob(descriptor["digest"])
    print(json.dumps({
        **summary(registry, args, document),
        "target_digest": digest,
        "expected_target_digest": expected or None,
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
    parser.add_argument("--runtime-digest", default=None)
    parser.add_argument("--fl2va-tag", default="minimax-h3-fl2va")
    parser.add_argument("--fl2va-digest", default=None)
    parser.add_argument("--ref2va-tag", default="minimax-h3-ref2va")
    parser.add_argument("--ref2va-digest", default=None)
    parser.add_argument("--te-tag", default="minimax-h3-te")
    parser.add_argument("--te-digest", default=None)
    parser.add_argument("--vae-tag", default="minimax-h3-vae")
    parser.add_argument("--vae-digest", default=None)
    parser.add_argument("--target-tag", default="minimax-h3-v1")
    parser.add_argument("--expected-target-digest", default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only", action="store_true",
        help="validate the pinned groups without publishing",
    )
    mode.add_argument(
        "--verify-target", action="store_true",
        help="compare the published final manifest with the pinned groups",
    )
    mode.add_argument(
        "--verify-published", action="store_true",
        help="verify the already-published final image read-only; missing "
             "group digests are resolved from the temporary tags",
    )
    args = parser.parse_args()
    password = os.environ.get("GHCR_PAT")
    if not password:
        raise SystemExit("GHCR_PAT is required for registry access")
    if not args.verify_published:
        missing = [
            f"--{field.replace('_', '-')}"
            for field in (
                "runtime_digest", "fl2va_digest", "ref2va_digest",
                "te_digest", "vae_digest",
            )
            if getattr(args, field) is None
        ]
        if missing:
            raise SystemExit(
                "missing required options: " + ", ".join(missing)
                + " (only --verify-published resolves them from tags)"
            )
    registry = merge.Registry(
        "ghcr.io", args.repository, "slaid099", password
    )
    if args.verify_published:
        resolve_digests(registry, args)
        verify_published(registry, args)
        return 0
    if args.verify_target:
        verify_target(registry, args)
    else:
        merge_minimax(registry, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
