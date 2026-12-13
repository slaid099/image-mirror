#!/usr/bin/env python3
"""Publish the MiniMax H3 video image from one runtime and five weight groups.

The existing ``article-gen-h3-ming/merge_manifests.py`` helper hard-codes the
``slaid099/article-gen`` repository, so this script owns the GHCR repository
choice (``--repository slaid099/video-gen-2`` by default) and pins every part of
the merge to an explicit manifest digest. A tag that moved between resolution
and merge aborts before anything is published.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import re
from collections import namedtuple
from pathlib import Path

import h3_profile

MERGE_MODULE = (
    Path(__file__).resolve().parents[1]
    / "article-gen-h3-ming"
    / "merge_manifests.py"
)
spec = importlib.util.spec_from_file_location("merge_manifests", MERGE_MODULE)
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)

DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
# Backward-compatible Full aliases; every function uses the selected profile.
EXPECTED_TOTAL_LAYERS = h3_profile.PROFILES["full"].total_layers
EXPECTED_WEIGHT_LAYERS = h3_profile.PROFILES["full"].weight_layers

GroupSpec = namedtuple("GroupSpec", "key tag layers")


def contract(args_or_name=None):
    """Return the profile contract from an args namespace or a name."""
    if isinstance(args_or_name, h3_profile.Profile):
        return args_or_name
    if isinstance(args_or_name, str) or args_or_name is None:
        name = args_or_name
    else:
        name = getattr(args_or_name, "profile", None)
    return h3_profile.resolve_profile(name, require_marker=False)


def group_specs(profile=None):
    """Return the selected profile's weight groups in final layer order.

    ``layers`` is the number of OCI layer descriptors per group. The merge
    cannot compare raw model bytes: a layer descriptor's ``size`` is the
    compressed registry blob size. Raw sizes and SHA-256 hashes are checked
    after extraction by ``verify_weights.py`` and ``verify_image.py``. Lite
    has no ref2va group, so its temporary tags and label set never mention it.
    """
    return contract(profile).groups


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


def pinned_image(registry, tag, digest, label, tags_optional=False):
    """Resolve one image by digest and prove the tag still points at it.

    ``tags_optional`` is used by a read-only re-verification after the
    temporary tags were deleted: the digest is content-addressed, so the
    manifest can still be read directly and immutable layer bytes are what the
    streamed check hashes.
    """
    require_digest(digest, label)
    try:
        current = tag_digest(registry, tag)
    except RuntimeError as exc:
        if tags_optional and "-> 404:" in str(exc):
            return registry.manifest(digest)
        raise
    if current != digest:
        raise RuntimeError(
            f"{tag} now points to {current}, expected {digest}"
        )
    return registry.manifest(digest)


def resolve_digests(registry, args):
    """Fill missing group digests from their current tags, read-only.

    Recovery verification runs after the build and must not depend on digests
    being passed again. The resolved values are still pinned: ``combined``
    re-reads every tag and aborts if it moved. This is the fallback for a
    manifest without provenance labels; new builds carry the digests in the
    image labels, so they stay verifiable after the temporary tags are gone.
    """
    for group in group_specs(args):
        field = f"{group.key}_digest"
        if getattr(args, field) is None:
            setattr(args, field, tag_digest(
                registry, getattr(args, f"{group.key}_tag")
            ))
    if args.runtime_digest is None:
        args.runtime_digest = tag_digest(registry, args.runtime_tag)
    return args


def group_labels(args):
    """Return the provenance labels that make a merged image verifiable."""
    selected = contract(args)
    labels = {
        h3_profile.PROFILE_LABEL: selected.name,
        "dev.slaid098.minimax-h3.runtime": args.runtime_digest,
    }
    for group in group_specs(args):
        labels[f"dev.slaid098.minimax-h3.{group.key}"] = getattr(
            args, f"{group.key}_digest"
        )
    return labels


def resolve_published_digests(registry, args):
    """Fill missing digests from the target's own labels, then from tags.

    After a successful promote the temporary tags are deleted, so a read-only
    re-verification cannot resolve them from the registry tags anymore. The
    merged config carries every group digest as a label, which keeps the image
    self-describing; tags stay as the fallback for older manifests.
    """
    if (
        args.runtime_digest
        and all(
            getattr(args, f"{group.key}_digest") for group in group_specs(args)
        )
    ):
        return args
    digest = tag_digest(registry, args.target_tag)
    config = registry.config(registry.manifest(digest))
    labels = (config.get("config") or {}).get("Labels") or {}
    selected = contract(args)
    h3_profile.require_matching_label(
        labels.get(h3_profile.PROFILE_LABEL), selected
    )
    found_in_labels = False
    if args.runtime_digest is None:
        args.runtime_digest = labels.get(
            "dev.slaid098.minimax-h3.runtime"
        )
        found_in_labels = args.runtime_digest is not None
    for group in group_specs(args):
        field = f"{group.key}_digest"
        if getattr(args, field) is None:
            value = labels.get(f"dev.slaid098.minimax-h3.{group.key}")
            setattr(args, field, value)
            found_in_labels = found_in_labels or value is not None
    if found_in_labels:
        args.tags_optional = True
    return resolve_digests(registry, args)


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


def weight_group(registry, spec, tag, digest, tags_optional=False):
    """Resolve one weight group and check its layer/diff_id descriptors.

    Only descriptor shape and count are checked here. The descriptor ``size``
    is the compressed registry blob size, so raw model bytes are deliberately
    left to the offline verifiers.
    """
    image = pinned_image(registry, tag, digest, spec.key, tags_optional)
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
    selected = contract(args)
    runtime_digest = require_digest(args.runtime_digest, "runtime")
    tags_optional = getattr(args, "tags_optional", False)
    runtime = pinned_image(
        registry, args.runtime_tag, runtime_digest, "runtime", tags_optional
    )
    runtime_config = registry.config(runtime)
    runtime_labels = (runtime_config.get("config") or {}).get("Labels") or {}
    h3_profile.require_matching_label(
        runtime_labels.get(h3_profile.PROFILE_LABEL), selected
    )
    for index, layer in enumerate(runtime.get("layers", [])):
        check_layer_descriptor(layer, f"runtime[{index}]")
    groups = []
    for group in group_specs(selected):
        groups.append(weight_group(
            registry, group, getattr(args, f"{group.key}_tag"),
            getattr(args, f"{group.key}_digest"), tags_optional,
        ))
    layers, config = merge._combined_config(runtime, runtime_config, groups)
    # Provenance labels keep the merged image self-describing: the temporary
    # group tags are deleted after promotion, and a read-only re-verification
    # still needs the exact digests to recompose and prove the manifest.
    labels = dict((config.get("config") or {}).get("Labels") or {})
    for key, value in group_labels(args).items():
        if (
            key != h3_profile.PROFILE_LABEL
            and (not isinstance(value, str)
                 or not DIGEST_PATTERN.fullmatch(value))
        ):
            raise RuntimeError(f"invalid provenance label {key}={value!r}")
        labels[key] = value
    config["config"] = {**(config.get("config") or {}), "Labels": labels}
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
        "profile": contract(args).name,
        "tag": args.target_tag,
        "runtime_digest": document["runtime_digest"],
        "groups": {
            group.key: getattr(args, f"{group.key}_digest")
            for group in group_specs(args)
        },
        "layers": len(document["layers"]),
        "weight_layers": sum(len(group[0]) for group in document["groups"]),
    }


def compose_manifest(document):
    """Return the final manifest, its config bytes and its exact digest.

    The digest is computed locally from the same serialisation that
    ``put_manifest`` sends, so a promoted tag can be proven to carry the bytes
    that were verified before the tag moved.
    """
    config_bytes = json.dumps(
        document["config"], sort_keys=True, separators=(",", ":")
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
        "layers": document["layers"],
    }
    body = json.dumps(
        manifest, sort_keys=True, separators=(",", ":")
    ).encode()
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    return manifest, config_bytes, digest


def merge_minimax(registry, args):
    """Publish the final manifest or, with --check-only, validate the inputs."""
    selected = contract(args)
    if args.target_tag == "latest":
        raise RuntimeError("refusing to publish the latest tag")
    replace_tag = getattr(args, "replace_tag", False)
    if replace_tag and args.target_tag != selected.candidate_tag:
        raise RuntimeError(
            f"--replace-tag is only allowed for {selected.candidate_tag}"
        )
    foreign = h3_profile.final_tag_owner(args.target_tag)
    if foreign is not None and foreign != selected.name:
        raise RuntimeError(
            f"refusing to publish the {foreign} final tag {args.target_tag} "
            f"from the {selected.name} profile"
        )
    document = combined(registry, args)
    if args.check_only:
        print(json.dumps({
            **summary(registry, args, document), "published": False,
        }, sort_keys=True))
        return summary(registry, args, document)
    if (
        optional_tag_digest(registry, args.target_tag) is not None
        and not replace_tag
    ):
        raise RuntimeError(
            f"{args.target_tag} already exists; refusing to overwrite it"
        )
    manifest, config_bytes, digest = compose_manifest(document)
    for descriptor in document["layers"]:
        registry.require_blob(descriptor["digest"])
    registry.upload_blob(config_bytes)
    registry.put_manifest(args.target_tag, manifest)
    published = tag_digest(registry, args.target_tag)
    if published != digest:
        raise RuntimeError(
            f"{args.target_tag} resolved to {published} after the push, "
            f"expected {digest}"
        )
    print(json.dumps({
        **summary(registry, args, document),
        "target_digest": digest,
        "published": True,
    }, sort_keys=True))
    return summary(registry, args, document)


def promote(registry, args):
    """Move the final tag onto the manifest that the offline verify passed.

    The candidate tag is deleted before this runs, so the final version owns
    exactly one tag. Nothing is recomposed by hand: the manifest is rebuilt
    from the pinned group digests and its digest must equal the digest that was
    verified, otherwise the tag never moves.
    """
    expected = require_digest(args.expected_target_digest, "expected-target")
    selected = contract(args)
    if args.target_tag == "latest":
        raise RuntimeError("refusing to publish the latest tag")
    if args.target_tag != selected.final_tag:
        raise RuntimeError(
            f"refusing to promote {args.target_tag}; the {selected.name} "
            f"profile publishes {selected.final_tag}"
        )
    document = combined(registry, args)
    manifest, config_bytes, digest = compose_manifest(document)
    if digest != expected:
        raise RuntimeError(
            f"the recomposed manifest is {digest}, expected the verified "
            f"{expected}; refusing to move {args.target_tag}"
        )
    previous = optional_tag_digest(registry, args.target_tag)
    if previous == expected:
        print(json.dumps({
            **summary(registry, args, document),
            "target_digest": digest,
            "previous_digest": previous,
            "promoted": True,
            "already_present": True,
        }, sort_keys=True))
        return digest
    for descriptor in document["layers"]:
        registry.require_blob(descriptor["digest"])
    config_digest = registry.upload_blob(config_bytes)
    if config_digest != manifest["config"]["digest"]:
        raise RuntimeError(
            f"config blob digest {config_digest} does not match the manifest"
        )
    registry.put_manifest(args.target_tag, manifest)
    published = tag_digest(registry, args.target_tag)
    if published != expected:
        raise RuntimeError(
            f"{args.target_tag} resolved to {published} after promotion, "
            f"expected {expected}"
        )
    print(json.dumps({
        **summary(registry, args, document),
        "target_digest": digest,
        "previous_digest": previous,
        "promoted": True,
        "already_present": False,
    }, sort_keys=True))
    return digest


def _expected_config(document, labels, selected):
    """Return the recomposed config, tolerating a pre-label Full target.

    ``combined()`` stamps the profile label into every recomposition. The
    already-published Full image predates that label and
    ``require_matching_label`` accepts it as legacy Full, so the whole-config
    comparison must not demand a label that image can never carry. Every
    labelled target and every Lite target is compared exactly.
    """
    expected = document["config"]
    if (
        selected.name == "full"
        and labels.get(h3_profile.PROFILE_LABEL) is None
    ):
        expected = copy.deepcopy(expected)
        config = expected.get("config") or {}
        config_labels = config.get("Labels")
        if isinstance(config_labels, dict):
            config_labels.pop(h3_profile.PROFILE_LABEL, None)
    return expected


def _matching_target(registry, args):
    """Return the published manifest and its recomposition after shape checks."""
    selected = contract(args)
    document = combined(registry, args)
    digest = tag_digest(registry, args.target_tag)
    manifest = registry.manifest(digest)
    config = registry.config(manifest)
    labels = (config.get("config") or {}).get("Labels") or {}
    actual_label = labels.get(h3_profile.PROFILE_LABEL)
    h3_profile.require_matching_label(actual_label, selected)
    if actual_label is None and selected.name != "full":
        raise RuntimeError(
            f"{args.target_tag} has no {h3_profile.PROFILE_LABEL} label; "
            "only the pre-label full image may omit it"
        )
    if manifest.get("layers") != document["layers"]:
        raise RuntimeError(f"{args.target_tag} layers do not match the groups")
    if config != _expected_config(document, labels, selected):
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

    The group digests may be omitted (``resolve_published_digests`` fills them
    from the image labels, or from the temporary tags for an older manifest)
    but every group is still re-read and pinned. The final manifest must match
    the recomposed runtime plus weight groups, the exact expected target digest
    when one is given, and the 33/12 layer contract.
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
    selected = contract(args)
    if total_layers != selected.total_layers:
        raise RuntimeError(
            f"{args.target_tag} has {total_layers} layers, "
            f"expected {selected.total_layers} for {selected.name}"
        )
    if weight_layers != selected.weight_layers:
        raise RuntimeError(
            f"{args.target_tag} has {weight_layers} weight layers, "
            f"expected {selected.weight_layers} for {selected.name}"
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
    parser.add_argument(
        "--profile", default=None,
        help="image profile to merge or verify (default: full)",
    )
    parser.add_argument("--runtime-tag", default=None)
    parser.add_argument("--runtime-digest", default=None)
    parser.add_argument("--fl2va-tag", default=None)
    parser.add_argument("--fl2va-digest", default=None)
    parser.add_argument("--ref2va-tag", default=None)
    parser.add_argument("--ref2va-digest", default=None)
    parser.add_argument("--te-tag", default=None)
    parser.add_argument("--te-digest", default=None)
    parser.add_argument("--vae-tag", default=None)
    parser.add_argument("--vae-digest", default=None)
    parser.add_argument("--loras-tag", default=None)
    parser.add_argument("--loras-digest", default=None)
    parser.add_argument("--target-tag", default=None)
    parser.add_argument("--expected-target-digest", default=None)
    parser.add_argument(
        "--replace-tag", action="store_true",
        help="replace the candidate tag even when GHCR still resolves it as a "
             "ghost of the live final manifest; the caller proves through the "
             "package versions API that no version carries it",
    )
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
             "group digests are resolved from the image labels, then from "
             "the temporary tags",
    )
    mode.add_argument(
        "--promote", action="store_true",
        help="move the final tag onto the verified manifest; the recomposed "
             "digest must equal --expected-target-digest",
    )
    args = parser.parse_args()
    try:
        selected = contract(args)
    except h3_profile.ProfileError as exc:
        raise SystemExit(str(exc))
    # The selected profile owns every tag default. Full keeps the names of the
    # published image; Lite gets its own namespace so the two profiles can
    # never overwrite each other's final or temporary tags.
    if args.runtime_tag is None:
        args.runtime_tag = selected.runtime_tag
    for group in selected.groups:
        field = f"{group.key}_tag"
        if getattr(args, field) is None:
            setattr(args, field, group.tag)
    if args.target_tag is None:
        args.target_tag = selected.final_tag
    password = os.environ.get("GHCR_PAT")
    if not password:
        raise SystemExit("GHCR_PAT is required for registry access")
    if not args.verify_published:
        fields = ["runtime_digest"]
        fields.extend(f"{group.key}_digest" for group in selected.groups)
        missing = [
            f"--{field.replace('_', '-')}"
            for field in fields
            if getattr(args, field) is None
        ]
        if missing:
            raise SystemExit(
                "missing required options: " + ", ".join(missing)
                + " (only --verify-published resolves them from the image "
                  "labels or the temporary tags)"
            )
    registry = merge.Registry(
        "ghcr.io", args.repository, "slaid099", password
    )
    if args.verify_published:
        resolve_published_digests(registry, args)
        verify_published(registry, args)
        return 0
    if args.verify_target:
        verify_target(registry, args)
    elif args.promote:
        promote(registry, args)
    else:
        merge_minimax(registry, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
