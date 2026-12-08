#!/usr/bin/env python3
"""Assemble the final H3+Ming OCI image without downloading its layers."""
import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
OCI_CONFIG = "application/vnd.oci.image.config.v1+json"
ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    OCI_MANIFEST,
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])


class _RegistryRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Keep registry credentials away from signed blob-storage redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Follow a redirect without forwarding Authorization cross-origin."""
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        source = urllib.parse.urlsplit(req.full_url)
        target = urllib.parse.urlsplit(newurl)
        if (source.scheme, source.hostname, source.port) == (
            target.scheme, target.hostname, target.port
        ):
            return redirected
        for header_store in (redirected.headers, redirected.unredirected_hdrs):
            for key in list(header_store):
                if key.lower() == "authorization":
                    del header_store[key]
        return redirected


OPENER = urllib.request.build_opener(_RegistryRedirectHandler)


def _http(method, url, *, token=None, basic=None, data=None, headers=None,
          expected=(200,)):
    """Perform one registry HTTP request and return status, headers, body."""
    request_headers = {"Accept": "application/json", **(headers or {})}
    if token:
        request_headers["Authorization"] = f"Bearer {token}"
    if basic:
        request_headers["Authorization"] = f"Basic {basic}"
    request = urllib.request.Request(
        url, data=data, method=method, headers=request_headers
    )
    try:
        with OPENER.open(request, timeout=120) as response:
            status = response.status
            response_headers = {k.lower(): v for k, v in response.headers.items()}
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"{method} {url} -> {exc.code}: {detail}") from exc
    if status not in expected:
        raise RuntimeError(f"{method} {url} -> unexpected HTTP {status}")
    return status, response_headers, body


class Registry:
    """Small OCI registry client for manifests, configs and blob uploads."""

    def __init__(self, host, repository, username, password):
        self.host = host
        self.repository = repository
        self.username = username
        self.password = password
        self.token = self._authenticate()

    def _authenticate(self):
        """Exchange registry credentials for a repository-scoped token."""
        scope = f"repository:{self.repository}:pull,push"
        if self.host == "ghcr.io":
            url = "https://ghcr.io/token?" + urllib.parse.urlencode({
                "service": "ghcr.io", "scope": scope, "account": self.username,
            })
        else:
            url = "https://auth.docker.io/token?" + urllib.parse.urlencode({
                "service": "registry.docker.io", "scope": scope,
                "account": self.username,
            })
        basic = base64.b64encode(
            f"{self.username}:{self.password}".encode()
        ).decode()
        _status, _headers, body = _http("GET", url, basic=basic)
        payload = json.loads(body)
        return payload.get("token") or payload["access_token"]

    def _url(self, path):
        if path.startswith("http"):
            return path
        return f"https://{self.host}/v2/{self.repository}{path}"

    def _request(self, method, path, *, data=None, headers=None, expected=(200,)):
        return _http(
            method, self._url(path), token=self.token, data=data,
            headers=headers, expected=expected,
        )

    def manifest(self, reference):
        """Fetch an image manifest, resolving a one-platform index if needed."""
        _status, _headers, body = self._request(
            "GET", f"/manifests/{reference}", headers={"Accept": ACCEPT}
        )
        document = json.loads(body)
        if "manifests" not in document:
            return document
        for descriptor in document["manifests"]:
            platform = descriptor.get("platform", {})
            if platform.get("os") == "linux" and platform.get("architecture") == "amd64":
                return self.manifest(descriptor["digest"])
        raise RuntimeError(f"no linux/amd64 manifest in {reference}")

    def config(self, manifest):
        """Fetch an image config JSON document by its descriptor."""
        _status, _headers, body = self._request(
            "GET", f"/blobs/{manifest['config']['digest']}"
        )
        return json.loads(body)

    def require_blob(self, digest):
        """Fail before publishing a manifest that references a missing layer."""
        self._request("HEAD", f"/blobs/{digest}")

    def upload_blob(self, data):
        """Upload one config blob and return its digest."""
        _status, headers, _body = self._request(
            "POST", "/blobs/uploads/", expected=(202,)
        )
        location = headers["location"]
        if location.startswith("/"):
            location = f"https://{self.host}{location}"
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        separator = "&" if "?" in location else "?"
        upload_url = f"{location}{separator}digest={urllib.parse.quote(digest)}"
        self._request(
            "PUT", upload_url, data=data,
            headers={"Content-Type": "application/octet-stream"}, expected=(201,),
        )
        return digest

    def put_manifest(self, tag, manifest):
        """Publish the final OCI manifest under the requested tag."""
        body = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        self._request(
            "PUT", f"/manifests/{tag}", data=body,
            headers={"Content-Type": OCI_MANIFEST}, expected=(201,),
        )


def _non_empty_history(config):
    return [item for item in config.get("history", []) if not item.get("empty_layer")]


def _weight_group(image, config, count, label):
    """Select the last `count` layer/diff_id/history triplets from an image."""
    layers = image["layers"]
    diff_ids = config["rootfs"]["diff_ids"]
    history = _non_empty_history(config)
    if len(diff_ids) != len(layers) or len(history) != len(layers):
        raise RuntimeError(f"{label}: config and manifest layer counts differ")
    if count < 0 or count > len(layers):
        raise RuntimeError(f"{label}: invalid weight layer count {count}")
    if count == 0:
        return [], [], []
    return layers[-count:], diff_ids[-count:], history[-count:]


def _combined_config(runtime, runtime_config, groups):
    """Build a runnable config whose rootfs contains runtime then weights."""
    layers = list(runtime["layers"])
    diff_ids = list(runtime_config["rootfs"]["diff_ids"])
    history = list(runtime_config.get("history", []))
    if len(diff_ids) != len(layers):
        raise RuntimeError("runtime: config and manifest layer counts differ")
    if len(_non_empty_history(runtime_config)) != len(layers):
        history = [
            {"created": "1970-01-01T00:00:00Z", "created_by": "runtime layer"}
            for _ in layers
        ]
    for group_layers, group_diff_ids, group_history in groups:
        layers.extend(group_layers)
        diff_ids.extend(group_diff_ids)
        history.extend(group_history)
    config = dict(runtime_config)
    config["rootfs"] = dict(runtime_config["rootfs"])
    config["rootfs"]["diff_ids"] = diff_ids
    config["history"] = history
    return layers, config


def merge_images(registry, args):
    """Merge one runtime and two weights-only images in one registry."""
    runtime = registry.manifest(args.runtime_tag)
    h3 = registry.manifest(args.h3_tag)
    ming = registry.manifest(args.ming_tag)
    runtime_config = registry.config(runtime)
    h3_config = registry.config(h3)
    ming_config = registry.config(ming)
    h3_group = _weight_group(h3, h3_config, args.h3_layers, "h3")
    ming_group = _weight_group(ming, ming_config, args.ming_layers, "ming")
    layers, config = _combined_config(runtime, runtime_config, [h3_group, ming_group])
    for descriptor in layers:
        registry.require_blob(descriptor["digest"])
    config_bytes = json.dumps(
        config, sort_keys=True, separators=(",", ":")
    ).encode()
    config_digest = registry.upload_blob(config_bytes)
    manifest = {
        "schemaVersion": 2,
        "mediaType": OCI_MANIFEST,
        "config": {
            "mediaType": OCI_CONFIG,
            "digest": config_digest,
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
        "weight_layers": args.h3_layers + args.ming_layers,
    }, sort_keys=True))


def _registries(names):
    """Create registries selected by the CLI from environment credentials."""
    selected = []
    if "ghcr" in names:
        selected.append(Registry(
            "ghcr.io", "slaid099/article-gen", "slaid099", os.environ["GHCR_PAT"]
        ))
    if "dockerhub" in names:
        username = os.environ["DOCKERHUB_USERNAME"]
        selected.append(Registry(
            "registry-1.docker.io", f"{username}/article-gen",
            username, os.environ["DOCKERHUB_TOKEN"],
        ))
    return selected


def main():
    """Parse CLI arguments and publish the combined image manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", choices=["ghcr", "dockerhub", "both"],
                        default="both")
    parser.add_argument("--runtime-tag", default="h3ming-runtime")
    parser.add_argument("--h3-tag", default="h3ming-h3-weights")
    parser.add_argument("--ming-tag", default="h3ming-ming-weights")
    parser.add_argument("--target-tag", default="h3ming")
    parser.add_argument("--h3-layers", type=int, default=8)
    parser.add_argument("--ming-layers", type=int, default=5)
    args = parser.parse_args()
    names = {"ghcr", "dockerhub"} if args.registry == "both" else {args.registry}
    for registry in _registries(names):
        merge_images(registry, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())