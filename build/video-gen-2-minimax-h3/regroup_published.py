#!/usr/bin/env python3
"""Rebuild the selected profile's weight-group manifests from a published image.

A runtime-only rebuild changes no weight bytes: the weight layers of the
published image are still live in the registry, but the temporary group tags
were deleted after the previous promotion, so the merge has nothing to resolve
them from. This helper slices the last weight layers of the published manifest
back into the profile's groups (Full: fl2va 3, ref2va 3, te 4, vae 1, loras 1;
Lite: fl2va 3, te 4, vae 1, loras 1), uploads only the small group configs and
publishes the group manifests under the profile's temporary tags.

Layer blobs are never uploaded: each one is already referenced by the published
manifest, so ``require_blob`` only has to prove it is still there. The
recomposed image is then checked by the normal streamed verification, which
re-downloads and hashes every weight layer before the final tag moves.

The profile comes from ``--profile`` (default ``full``) and must agree with the
``dev.slaid098.minimax-h3.profile`` label of the source image. An image built
before the label existed carries no label and stays recoverable through the
``full`` default; a labelled image of the other profile fails closed, and so
does an image whose layer counts match neither profile.
"""

import argparse
import hashlib
import json
import os
import sys

import h3_profile
import merge_minimax_h3 as merge_mod
from merge_minimax_h3 import group_specs

merge = merge_mod.merge


def source_contract(config, profile=None):
    """Return the profile whose label the source image carries.

    ``profile`` is the requested name. A labelled image must match it; an
    unlabelled image is the backward-compatible Full case and is accepted only
    because the repository default is Full.
    """
    labels = (config.get("config") or {}).get("Labels") or {}
    if isinstance(profile, h3_profile.Profile):
        selection = profile
    else:
        selection = h3_profile.resolve_profile(profile, require_marker=False)
    return h3_profile.require_matching_label(
        labels.get(h3_profile.PROFILE_LABEL), selection
    )


def group_slices(manifest, config, profile=None):
    """Split the published weight layers into the profile's groups, in order."""
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        raise RuntimeError("source manifest has no layer list")
    selected = source_contract(config, profile)
    total = len(layers)
    if total != selected.total_layers:
        raise RuntimeError(
            f"source manifest has {total} layers, "
            f"expected {selected.total_layers} for {selected.name}"
        )
    rootfs = config.get("rootfs") or {}
    diff_ids = rootfs.get("diff_ids")
    history = merge._non_empty_history(config)
    if not isinstance(diff_ids, list) or len(diff_ids) != total:
        raise RuntimeError("source config diff_ids do not match its layers")
    if len(history) != total:
        raise RuntimeError("source config history does not match its layers")
    specs = group_specs(selected)
    weight_layers = sum(spec.layers for spec in specs)
    if weight_layers != selected.weight_layers:
        raise RuntimeError(
            f"group specs describe {weight_layers} weight layers, "
            f"expected {selected.weight_layers} for {selected.name}"
        )
    offset = total - weight_layers
    slices = []
    for spec in specs:
        end = offset + spec.layers
        slices.append((
            spec,
            layers[offset:end],
            diff_ids[offset:end],
            history[offset:end],
        ))
        offset = end
    return slices


def group_document(spec, layers, diff_ids, history):
    """Return one group manifest, its config bytes and its exact digest."""
    if not (len(layers) == len(diff_ids) == len(history) == spec.layers):
        raise RuntimeError(
            f"{spec.key}: {len(layers)} layers, {len(diff_ids)} diff_ids and "
            f"{len(history)} history entries, expected {spec.layers} of each"
        )
    for index, layer in enumerate(layers):
        merge_mod.check_layer_descriptor(layer, f"{spec.key}[{index}]")
    for index, diff_id in enumerate(diff_ids):
        if not merge_mod.DIGEST_PATTERN.fullmatch(diff_id):
            raise RuntimeError(f"{spec.key}[{index}]: invalid diff_id {diff_id}")
    config = {
        "architecture": "amd64",
        "os": "linux",
        "config": {},
        "rootfs": {"type": "layers", "diff_ids": list(diff_ids)},
        "history": list(history),
    }
    config_bytes = json.dumps(
        config, sort_keys=True, separators=(",", ":")
    ).encode()
    config_digest = "sha256:" + hashlib.sha256(config_bytes).hexdigest()
    manifest = {
        "schemaVersion": 2,
        "mediaType": merge.OCI_MANIFEST,
        "config": {
            "mediaType": merge.OCI_CONFIG,
            "digest": config_digest,
            "size": len(config_bytes),
        },
        "layers": list(layers),
    }
    body = json.dumps(
        manifest, sort_keys=True, separators=(",", ":")
    ).encode()
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    return manifest, config_bytes, digest


def publish_groups(registry, source_digest, check_only=False, profile=None):
    """Republish the selected profile's weight groups from one manifest."""
    merge_mod.require_digest(source_digest, "source")
    manifest = registry.manifest(source_digest)
    config = registry.config(manifest)
    selected = source_contract(config, profile)
    slices = group_slices(manifest, config, selected)
    groups = {}
    documents = []
    for spec, layers, diff_ids, history in slices:
        group_manifest, config_bytes, digest = group_document(
            spec, layers, diff_ids, history
        )
        groups[spec.key] = digest
        documents.append((spec, group_manifest, config_bytes, digest))
    if not check_only:
        for spec, group_manifest, config_bytes, digest in documents:
            tag = spec.tag
            if merge_mod.optional_tag_digest(registry, tag) is not None:
                raise RuntimeError(
                    f"{tag} already exists; refusing to overwrite a weight "
                    "group tag"
                )
            for descriptor in group_manifest["layers"]:
                registry.require_blob(descriptor["digest"])
            uploaded = registry.upload_blob(config_bytes)
            if uploaded != group_manifest["config"]["digest"]:
                raise RuntimeError(
                    f"{spec.key}: config blob digest {uploaded} does not "
                    "match the manifest"
                )
            registry.put_manifest(tag, group_manifest)
            published = merge_mod.tag_digest(registry, tag)
            if published != digest:
                raise RuntimeError(
                    f"{tag} resolved to {published} after the push, "
                    f"expected {digest}"
                )
    print(json.dumps({
        "source_digest": source_digest,
        "profile": selected.name,
        "groups": groups,
        "tags": {spec.key: spec.tag for spec in group_specs(selected)},
        "weight_layers": sum(spec.layers for spec in group_specs(selected)),
        "published": not check_only,
    }, sort_keys=True), flush=True)
    return groups


def main():
    """Resolve the source manifest and republish its weight groups."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", default="slaid099/video-gen-2")
    parser.add_argument(
        "--profile", default=None,
        help="image profile to regroup (default: full)",
    )
    parser.add_argument(
        "--source-tag", default=None,
        help="published image tag (default: the profile's final tag)",
    )
    parser.add_argument(
        "--source-digest", default=None,
        help="pin the source manifest; the tag must still point at it",
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="compute and print the group digests without publishing",
    )
    args = parser.parse_args()
    password = os.environ.get("GHCR_PAT")
    if not password:
        raise SystemExit("GHCR_PAT is required for registry access")
    try:
        selected = h3_profile.resolve_profile(
            args.profile, require_marker=False
        )
        if args.source_tag is None:
            args.source_tag = selected.final_tag
    except h3_profile.ProfileError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    registry = merge.Registry(
        "ghcr.io", args.repository, "slaid099", password
    )
    try:
        if args.source_digest is None:
            args.source_digest = merge_mod.tag_digest(
                registry, args.source_tag
            )
        merge_mod.require_digest(args.source_digest, "source")
        current = merge_mod.optional_tag_digest(registry, args.source_tag)
        if current is not None and current != args.source_digest:
            raise RuntimeError(
                f"{args.source_tag} now points to {current}, expected "
                f"{args.source_digest}"
            )
        publish_groups(
            registry, args.source_digest, args.check_only, selected
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
