#!/usr/bin/env python3
"""Publish the H3-only OCI image from runtime, H3, and Prompt Enhancer layers."""

import argparse
import importlib.util
import json
from pathlib import Path

MERGE_MODULE = (
    Path(__file__).resolve().parents[1]
    / "article-gen-h3-ming"
    / "merge_manifests.py"
)
spec = importlib.util.spec_from_file_location("merge_manifests", MERGE_MODULE)
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)


def merge_official(registry, args) -> None:
    """Merge one runtime, the H3 weight group, and the PE weight group."""
    runtime = registry.manifest(args.runtime_tag)
    h3 = registry.manifest(args.h3_tag)
    pe = registry.manifest(args.pe_tag)
    runtime_config = registry.config(runtime)
    h3_config = registry.config(h3)
    pe_config = registry.config(pe)
    h3_group = merge._weight_group(h3, h3_config, args.h3_layers, "h3")
    pe_group = merge._weight_group(pe, pe_config, args.pe_layers, "pe")
    layers, config = merge._combined_config(
        runtime, runtime_config, [h3_group, pe_group]
    )
    for descriptor in layers:
        registry.require_blob(descriptor["digest"])
    config_bytes = json.dumps(
        config, sort_keys=True, separators=(",", ":")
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
        "layers": len(layers),
        "weight_layers": args.h3_layers + args.pe_layers,
    }, sort_keys=True))


def main() -> int:
    """Parse registry tags and publish the combined H3-only image."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--registry", choices=["ghcr", "dockerhub", "both"], default="both"
    )
    parser.add_argument("--runtime-tag", default="h3-official-runtime")
    parser.add_argument("--h3-tag", default="h3ming-h3-weights")
    parser.add_argument("--pe-tag", default="h3-official-pe-weights")
    parser.add_argument("--target-tag", default="h3-official")
    parser.add_argument("--h3-layers", type=int, default=8)
    parser.add_argument("--pe-layers", type=int, default=1)
    args = parser.parse_args()
    names = (
        {"ghcr", "dockerhub"} if args.registry == "both" else {args.registry}
    )
    for registry in merge._registries(names):
        merge_official(registry, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())