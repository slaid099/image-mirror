#!/usr/bin/env python3
"""Cold-start Vast.ai smoke test for the MiniMax H3 video images.

The tool reproduces the production path of Content Factory: a pinned image is
rented on Vast.ai, the image's own ``onstart`` starts ComfyUI, an API-format
preset is POSTed unchanged except for the allowed substitutions, the MP4 is
downloaded over HTTP and fully decoded with PyAV on the instance, and the
instance is destroyed in ``finally``.

Two scenarios cover the published profiles:

``lite``
    ``video_minimax_h3_t2v_8.json`` with the audio branch removed before the
    request, so the result must have no audio track.

``full``
    ``video_minimax_h3_r2v_8.json`` with a generated gradient PNG, or the
    ``--reference`` image, uploaded to ComfyUI and wired into ``LoadImage``, so
    the result keeps audio and uses the R2V reference path.

One run may generate several creatives without renting a second instance:
``--jobs`` takes a JSON array of ``{"prompt": ..., "seed": ...}`` objects that
are submitted in order over the same SSH tunnel and the same boot. Every job
keeps the preset except for the allowed prompt, seed, filename-prefix and
reference-name substitutions, gets its own graph file and MP4, and is verified
with the same remote PyAV decode. ``--reference`` replaces the generated
gradient with a PNG, JPEG or WebP for the ``full`` scenario; it is uploaded
once and the 2304x4096 native reference is never resized locally, because the
R2V node scales it to the canvas itself.

The API key is read from ``VAST_API_KEY`` only. It is never printed, stored in
the manifest or included in an error message. SSH is only used to wait for the
instance, to hold the tunnel, to decode the downloaded file and to read
diagnostics; no package is installed and no model is fetched at runtime.

Offline tests live in ``tests/test_smoke_vast.py``. A live run is a separate
release step and always spends money, so it is never part of CI.
"""

import argparse
import base64
import copy
import hashlib
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import h3_profile

BUILD_DIR = Path(__file__).resolve().parent
VAST_V0 = "https://console.vast.ai/api/v0"
VAST_V1 = "https://console.vast.ai/api/v1"
IMAGE_REPOSITORY = "ghcr.io/slaid099/video-gen-2"
DEFAULT_IMAGE = f"{IMAGE_REPOSITORY}:{h3_profile.PROFILES['full'].final_tag}"
SMOKE_LABEL = "h3-smoke"
MIN_DISK_GB = 200
DEFAULT_TTL_MIN = 175
DEFAULT_HTTP_PORT = 18188
COMFY_PORT = 8188
BOOT_COMMAND = "bash /opt/h3/boot.sh onstart"
INSTANCE_TIMEOUT_S = 12 * 60
SSH_TIMEOUT_S = 70 * 60
INSTANCE_POLL_S = 10
SSH_POLL_S = 15
COMFY_POLL_S = 5
HISTORY_POLL_S = 5
QUEUE_GRACE_S = 30
DELETE_ATTEMPTS = 6
CLEANUP_POLL_S = 5
TUNNEL_TIMEOUT_S = 30
REMOTE_PYTHON = "/opt/conda/bin/python3"
SMOKE_SEED = 424242
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
REFERENCE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
REFERENCE_CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

SCENARIOS = ("lite", "full")
PRESET_FILES = {
    "lite": ("workflows/api", "video_minimax_h3_t2v_8.json"),
    "full": ("workflows/api-r2v", "video_minimax_h3_r2v_8.json"),
}
SCENARIO_PROMPTS = {
    "lite": (
        "A woman walks through a sunlit city park, natural motion, "
        "cinematic lighting."
    ),
    "full": (
        "A calm portrait of the woman in <Picture 1>, natural motion, "
        "cinematic lighting."
    ),
}
SCENARIO_PROMPT_NODES = {
    "lite": "MiniMaxH3ImageToVideo",
    "full": "MiniMaxH3ReferenceToVideo",
}
SCENARIO_AUDIO = {"lite": False, "full": True}

# PyAV is installed in the runtime image, never on the developer machine.
DECODE_SCRIPT = """
import hashlib
import json
import sys

path = sys.argv[1]
try:
    import av
    with av.open(path) as container:
        video = next(stream for stream in container.streams if stream.type == "video")
        frames = sum(1 for _ in container.decode(video))
        has_audio = any(stream.type == "audio" for stream in container.streams)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    print(json.dumps({
        "decoded_frames": frames,
        "has_audio": has_audio,
        "sha256": digest.hexdigest(),
    }))
except Exception as exc:  # noqa: BLE001 - reported as JSON to the caller
    print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
    sys.exit(1)
"""


class SmokeError(RuntimeError):
    """A smoke step failed; the instance is destroyed by the caller."""


class ConfigError(SmokeError):
    """The arguments or the environment cannot start a safe smoke run."""


class GraphError(SmokeError):
    """A preset violated the H3 node contract or was mutated unexpectedly."""


class VastError(SmokeError):
    """The Vast.ai API answered with an error or an unexpected document."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class HttpError(SmokeError):
    """An HTTP endpoint returned a non-2xx status; the body is kept for disk."""

    def __init__(self, status, url, body):
        super().__init__(f"HTTP {status} for {url}")
        self.status = status
        self.url = url
        self.body = body


class SmokeTimeout(SmokeError):
    """A wait budget or the overall TTL expired."""


class SmokeInterrupted(KeyboardInterrupt):
    """Raised by the SIGTERM handler so the finally block still runs."""


@dataclass(frozen=True)
class Config:
    """The validated run contract; the API key is excluded from repr."""

    scenario: str
    digest: str
    image: str
    offer_id: int | None
    gpu_names: tuple[str, ...]
    ssh_key: Path
    public_key: str
    api_key: str = field(repr=False)
    disk: int
    ttl_min: int
    http_port: int
    out: Path
    seed: int
    prompt: str
    jobs: tuple["Job", ...] | None = None
    reference_suffix: str | None = None
    reference_sha256: str | None = None
    reference_data: bytes | None = field(default=None, repr=False)

    @property
    def image_ref(self):
        """Return the immutable image reference sent to Vast.ai."""
        return f"{self.image}@{self.digest}"


@dataclass(frozen=True)
class Job:
    """One prompt/seed generation of a run; ``index`` starts at one."""

    index: int
    prompt: str
    seed: int


@dataclass(frozen=True)
class Generation:
    """The verified generation result that a manifest records."""

    prompt: str
    seed: int
    prompt_id: str
    filename_prefix: str
    file: str
    decoded_frames: int
    has_audio: bool
    sha256: str
    size: int


class Tunnel:
    """One SSH local-forward process and the log file it writes to."""

    def __init__(self, process, log_handle, port):
        self._process = process
        self._log = log_handle
        self.base_url = f"http://127.0.0.1:{port}"

    def stop(self):
        """Terminate the tunnel, killing it when it ignores SIGTERM."""
        process = self._process
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        self._log.close()


def log(message):
    """Print one timestamped progress line to stderr, never a secret."""
    stamp = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{stamp}] {message}", file=sys.stderr, flush=True)


def _now():
    """Return the monotonic clock used by every wait budget."""
    return time.monotonic()


def _sleep(seconds):
    """Sleep through one seam so offline tests can replace it."""
    time.sleep(seconds)


def redact(text, secret):
    """Remove a secret from diagnostic text before it reaches disk or logs."""
    value = str(text)
    if secret:
        value = value.replace(secret, "[redacted]")
    return value


def ensure_deadline(deadline, what):
    """Raise when a wait budget is exhausted."""
    if _now() >= deadline:
        raise SmokeTimeout(f"timed out waiting for {what}")


def write_json(directory, name, payload):
    """Write one JSON artifact next to the MP4 for post-mortem analysis."""
    path = Path(directory) / name
    path.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def build_parser():
    """Build the CLI; every option is documented in ``--help``."""
    parser = argparse.ArgumentParser(
        prog="smoke_vast.py",
        description=(
            "Rent the pinned MiniMax H3 image on Vast.ai, run the production "
            "ComfyUI path once and destroy the instance."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--scenario", required=True, choices=SCENARIOS,
        help="lite: T2V silent graph; full: R2V graph with audio",
    )
    parser.add_argument(
        "--digest", required=True,
        help="pinned manifest digest, sha256:<64 lowercase hex>",
    )
    parser.add_argument(
        "--image", default=DEFAULT_IMAGE,
        help="image repository and tag; the digest is appended immutably",
    )
    parser.add_argument(
        "--offer-id", type=int, default=None,
        help="rent this exact offer instead of searching the market",
    )
    parser.add_argument(
        "--gpu-names", nargs="+", default=None,
        help="only consider offers whose gpu_name is one of these names",
    )
    parser.add_argument(
        "--ssh-key", default=None,
        help="private SSH key; VAST_SSH_KEY is used when this is absent",
    )
    parser.add_argument(
        "--disk", type=int, default=MIN_DISK_GB,
        help=f"instance disk in GB; values below {MIN_DISK_GB} are rejected",
    )
    parser.add_argument(
        "--ttl-min", type=int, default=DEFAULT_TTL_MIN,
        help="overall run TTL in minutes; the instance is destroyed after it",
    )
    parser.add_argument(
        "--http-port", type=int, default=DEFAULT_HTTP_PORT,
        help="local 127.0.0.1 port for the ComfyUI tunnel",
    )
    parser.add_argument(
        "--out", required=True,
        help="artifact directory: MP4, manifest.json, instance.json, diagnostics",
    )
    parser.add_argument(
        "--jobs", default=None, metavar="PATH",
        help=(
            "JSON array of {\"prompt\": string, \"seed\": integer} objects; "
            "every entry is generated in order on the same instance"
        ),
    )
    parser.add_argument(
        "--reference", default=None, metavar="PATH",
        help=(
            "PNG/JPEG/WebP reference for --scenario full; uploaded once and "
            "used by every job"
        ),
    )
    return parser


def validate_digest(value):
    """Return a pinned digest or fail closed on any other shape."""
    if not isinstance(value, str) or not DIGEST_RE.match(value):
        raise ConfigError(
            "--digest must be sha256:<64 lowercase hex>, "
            f"got {value!r}"
        )
    return value


def read_public_key(private_key):
    """Read the matching public key, deriving it only when no ``.pub`` exists."""
    private_key = Path(private_key)
    public_path = Path(str(private_key) + ".pub")
    if public_path.is_file():
        try:
            text = public_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(
                f"cannot read SSH public key {public_path}: {exc}"
            ) from None
        if not text:
            raise ConfigError(f"empty SSH public key {public_path}")
        return text
    try:
        result = subprocess.run(
            ["ssh-keygen", "-y", "-P", "", "-f", str(private_key)],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError(
            f"cannot derive an SSH public key from {private_key}: {exc}"
        ) from None
    text = result.stdout.strip()
    if result.returncode != 0 or not text:
        raise ConfigError(
            f"cannot derive an SSH public key from {private_key}; "
            f"place {public_path.name} next to the private key"
        )
    return text


def load_jobs(path):
    """Read and validate the ``--jobs`` array before any Vast.ai call.

    The message never repeats the local path, so a failed preflight does not
    leak the developer's filesystem into logs or CI output.
    """
    source = Path(path).expanduser()
    try:
        raw = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(
            f"cannot read the --jobs file: {exc.strerror or exc}"
        ) from None
    except UnicodeDecodeError:
        raise ConfigError("the --jobs file is not UTF-8 text") from None
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise ConfigError(f"the --jobs file is not JSON: {exc}") from None
    if not isinstance(document, list):
        raise ConfigError("the --jobs file must contain a JSON array")
    if not document:
        raise ConfigError("the --jobs array must not be empty")
    jobs = []
    for index, item in enumerate(document, start=1):
        if not isinstance(item, dict):
            raise ConfigError(f"--jobs entry {index} is not an object")
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigError(
                f"--jobs entry {index} needs a non-empty prompt string"
            )
        seed = item.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ConfigError(
                f"--jobs entry {index} needs an integer seed, got {seed!r}"
            )
        if seed < 0:
            raise ConfigError(
                f"--jobs entry {index} has a negative seed {seed}"
            )
        jobs.append(Job(index=index, prompt=prompt, seed=seed))
    return tuple(jobs)


def load_reference(scenario, path):
    """Read the ``--reference`` bytes once; only the full scenario may use it.

    The bytes are never resized or re-encoded here: the native R2V node scales
    the image to the canvas itself with ``ref_image_size=match``.
    """
    if scenario != "full":
        raise ConfigError(
            "--reference is only allowed with --scenario full; lite runs a "
            "text-to-video graph without an image"
        )
    source = Path(path).expanduser()
    suffix = source.suffix.lower()
    if suffix not in REFERENCE_SUFFIXES:
        raise ConfigError(
            "--reference must be a PNG, JPEG or WebP file, got "
            f"{source.suffix or 'no file extension'!r}"
        )
    try:
        data = source.read_bytes()
    except FileNotFoundError:
        raise ConfigError("the --reference file does not exist") from None
    except IsADirectoryError:
        raise ConfigError("the --reference path is a directory") from None
    except OSError as exc:
        raise ConfigError(
            f"cannot read the --reference file: {exc.strerror or exc}"
        ) from None
    if not data:
        raise ConfigError("the --reference file is empty")
    return data, suffix, hashlib.sha256(data).hexdigest()


def load_config(args, environ=None):
    """Validate the CLI and the environment before any Vast.ai call."""
    environ = os.environ if environ is None else environ
    scenario = str(args.scenario).strip().lower()
    if scenario not in SCENARIOS:
        raise ConfigError(f"unknown scenario {args.scenario!r}")
    digest = validate_digest(args.digest)
    image = str(args.image or "").strip()
    if not image:
        raise ConfigError("--image must not be empty")
    if "@" in image:
        raise ConfigError(
            "--image must not carry a digest; pass the tag and --digest "
            "separately"
        )
    disk = int(args.disk)
    if disk < MIN_DISK_GB:
        raise ConfigError(
            f"--disk must be at least {MIN_DISK_GB} GB, got {disk}"
        )
    ttl_min = int(args.ttl_min)
    if ttl_min <= 0:
        raise ConfigError(f"--ttl-min must be positive, got {ttl_min}")
    http_port = int(args.http_port)
    if not 1 <= http_port <= 65535:
        raise ConfigError(f"--http-port must be 1..65535, got {http_port}")
    offer_id = args.offer_id
    if offer_id is not None:
        offer_id = int(offer_id)
        if offer_id <= 0:
            raise ConfigError(f"--offer-id must be positive, got {offer_id}")
    gpu_names = tuple(
        name.strip() for name in (args.gpu_names or ()) if name.strip()
    )
    ssh_value = args.ssh_key or environ.get("VAST_SSH_KEY")
    if not ssh_value:
        raise ConfigError("--ssh-key or VAST_SSH_KEY is required")
    ssh_key = Path(ssh_value).expanduser()
    if not ssh_key.is_file():
        raise ConfigError(f"SSH private key not found: {ssh_key}")
    public_key = read_public_key(ssh_key)
    api_key = (environ.get("VAST_API_KEY") or "").strip()
    if not api_key:
        raise ConfigError(
            "VAST_API_KEY must be set in the environment; it is never read "
            "from a file in the repository"
        )
    out = Path(args.out).expanduser()
    if not str(args.out).strip():
        raise ConfigError("--out must not be empty")
    jobs = None
    if args.jobs is not None:
        jobs = load_jobs(args.jobs)
    reference_suffix = None
    reference_sha256 = None
    reference_data = None
    if args.reference is not None:
        reference_data, reference_suffix, reference_sha256 = load_reference(
            scenario, Path(args.reference).expanduser()
        )
    return Config(
        scenario=scenario,
        digest=digest,
        image=image,
        offer_id=offer_id,
        gpu_names=gpu_names,
        ssh_key=ssh_key,
        public_key=public_key,
        api_key=api_key,
        disk=disk,
        ttl_min=ttl_min,
        http_port=http_port,
        out=out,
        seed=SMOKE_SEED,
        prompt=SCENARIO_PROMPTS[scenario],
        jobs=jobs,
        reference_suffix=reference_suffix,
        reference_sha256=reference_sha256,
        reference_data=reference_data,
    )


def plan_jobs(config):
    """Return the ordered jobs; a legacy run is the single preset job."""
    if config.jobs is not None:
        return tuple(config.jobs)
    return (Job(index=1, prompt=config.prompt, seed=config.seed),)


def is_multi_job(config):
    """Return whether the run was started with ``--jobs``."""
    return config.jobs is not None


def ensure_port_free(port):
    """Fail before renting when the local tunnel port is already taken."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise ConfigError(
                f"local tunnel port 127.0.0.1:{port} is not free: {exc}"
            ) from None


def http_request(method, url, data=None, headers=None, timeout=60):
    """Perform one HTTP request and return status, bytes and headers."""
    request = urllib.request.Request(url, data=data, method=method)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        raise HttpError(exc.code, url, exc.read()) from None
    except urllib.error.URLError as exc:
        raise SmokeError(f"request to {url} failed: {exc.reason}") from None


class VastClient:
    """The Vast.ai API surface used by the smoke run."""

    def __init__(self, api_key):
        self._api_key = api_key

    def _request(self, method, url, payload=None, timeout=120):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            _status, body, _headers = http_request(
                method, url, data=data, headers=headers, timeout=timeout
            )
        except HttpError as exc:
            text = redact(exc.body.decode("utf-8", "replace"), self._api_key)
            raise VastError(
                f"Vast {method} {url} failed with HTTP {exc.status}: "
                f"{text[:800]}",
                status=exc.status,
            ) from None
        if not body:
            return {}
        try:
            return json.loads(body)
        except ValueError:
            raise VastError(
                f"Vast {method} {url} returned a non-JSON body"
            ) from None

    def list_instances(self):
        """Return every instance the API key currently sees."""
        document = self._request("GET", f"{VAST_V1}/instances/")
        instances = document.get("instances")
        if not isinstance(instances, list):
            raise VastError("Vast instance list has no 'instances' array")
        return instances

    def offers(self, query):
        """Return the market offers matching a search query."""
        document = self._request("POST", f"{VAST_V0}/bundles", query)
        offers = document.get("offers")
        if not isinstance(offers, list):
            raise VastError("Vast offer search has no 'offers' array")
        return offers

    def create(self, offer_id, payload):
        """Rent one offer and return the new instance id."""
        document = self._request(
            "PUT", f"{VAST_V0}/asks/{offer_id}/", payload
        )
        if document.get("success") is False:
            text = redact(json.dumps(document)[:800], self._api_key)
            raise VastError(f"Vast refused the instance: {text}")
        for key in ("new_contract", "instance_id", "id"):
            value = document.get(key)
            if value not in (None, ""):
                return int(value)
        raise VastError("Vast create response has no instance id")

    def delete(self, instance_id):
        """Destroy one instance; a 404 already means it is gone."""
        try:
            self._request(
                "DELETE", f"{VAST_V0}/instances/{instance_id}/",
                {"id": int(instance_id)},
            )
        except VastError as exc:
            if exc.status == 404:
                return
            raise


def offers_query(config):
    """Build the market query required by the issue's offer filters."""
    query = {
        "limit": 200,
        "type": "ondemand",
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": 1},
        "gpu_ram": {"gte": 80000},
        "disk_space": {"gte": max(MIN_DISK_GB, config.disk)},
        "reliability": {"gte": 0.95},
        "order": [["dph_total", "asc"]],
    }
    if config.gpu_names:
        query["gpu_name"] = {"in": list(config.gpu_names)}
    return query


def select_offer(client, config):
    """Return the cheapest matching offer, or the explicit offer id."""
    if config.offer_id is not None:
        return config.offer_id, None
    offers = client.offers(offers_query(config))
    wanted = {name.lower() for name in config.gpu_names}
    priced = []
    for offer in offers:
        if not isinstance(offer, dict) or offer.get("id") is None:
            continue
        if wanted and str(offer.get("gpu_name") or "").lower() not in wanted:
            continue
        try:
            price = float(offer.get("dph_total"))
        except (TypeError, ValueError):
            continue
        priced.append((price, offer))
    if not priced:
        suffix = f" for GPU names {list(config.gpu_names)}" if wanted else ""
        raise VastError(f"no rentable offer matches the smoke filters{suffix}")
    _price, best = min(priced, key=lambda pair: pair[0])
    return int(best["id"]), best


def ensure_no_live_smoke(client):
    """Refuse to start while another ``h3-smoke`` instance is alive."""
    for instance in client.list_instances():
        if str(instance.get("label") or "") != SMOKE_LABEL:
            continue
        state = (
            instance.get("actual_status")
            or instance.get("cur_state")
            or "unknown"
        )
        raise SmokeError(
            f"instance {instance.get('id')} carries label {SMOKE_LABEL} and "
            f"is still {state}; destroy it before starting another smoke run"
        )


def create_instance(client, config, offer_id):
    """Rent one instance with the image's own onstart as the only boot path."""
    payload = {
        "image": config.image_ref,
        "disk": config.disk,
        "label": SMOKE_LABEL,
        "runtype": "ssh_direct",
        "cancel_unavail": True,
        "target_state": "running",
        "onstart": BOOT_COMMAND,
        "env": {"SSH_PUBLIC_KEY": config.public_key},
    }
    return client.create(offer_id, payload)


def write_instance_state(directory, config, offer_id, instance_id, offer=None):
    """Persist the instance id immediately for emergency manual recovery."""
    payload = {
        "instance_id": instance_id,
        "offer_id": offer_id,
        "scenario": config.scenario,
        "image": config.image,
        "image_ref": config.image_ref,
        "digest": config.digest,
        "label": SMOKE_LABEL,
        "created_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    if offer:
        payload["gpu_name"] = offer.get("gpu_name")
        payload["dph_total"] = offer.get("dph_total")
    return write_json(directory, "instance.json", payload)


def _find_instance(instances, instance_id):
    """Return the live instance document with this id, or None."""
    for instance in instances:
        if str(instance.get("id")) == str(instance_id):
            return instance
    return None


def wait_for_instance(client, instance_id, deadline):
    """Wait until Vast reports the instance running with an SSH endpoint."""
    while True:
        ensure_deadline(deadline, f"instance {instance_id} to run")
        instance = _find_instance(client.list_instances(), instance_id)
        if instance is None:
            raise VastError(
                f"instance {instance_id} disappeared before it started"
            )
        state = (
            instance.get("actual_status")
            or instance.get("cur_state")
            or "unknown"
        )
        if state in ("exited", "error", "failed", "offline"):
            message = str(instance.get("status_msg") or "")[:300]
            raise VastError(
                f"instance {instance_id} entered state {state}: {message}"
            )
        if state == "running" and instance.get("ssh_host") \
                and instance.get("ssh_port"):
            return instance
        log(f"instance {instance_id} is {state}; waiting for SSH")
        _sleep(INSTANCE_POLL_S)


def _ssh_options():
    """Return the non-interactive SSH options shared by every call."""
    return [
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-o", "LogLevel=ERROR",
    ]


def _ssh_argv(config, instance, command=None, forward=False):
    """Build an SSH argv for a command, a tunnel or both."""
    host = instance.get("ssh_host")
    port = instance.get("ssh_port")
    if not host or not port:
        raise SmokeError("the instance has no SSH host or port yet")
    argv = [
        "ssh", "-i", str(config.ssh_key), "-p", str(port),
        *_ssh_options(),
    ]
    if forward:
        argv.extend([
            "-N", "-T",
            "-o", "ExitOnForwardFailure=yes",
            "-L",
            f"127.0.0.1:{config.http_port}:127.0.0.1:{COMFY_PORT}",
        ])
    argv.append(f"root@{host}")
    if command is not None:
        argv.append(command)
    return argv


def run_ssh(config, instance, command, stdin=None, timeout=300):
    """Run one non-interactive SSH command against the instance."""
    return subprocess.run(
        _ssh_argv(config, instance, command=command),
        input=stdin,
        capture_output=True,
        timeout=timeout,
    )


def wait_for_ssh(config, instance, deadline):
    """Wait until key-only SSH accepts the connection."""
    last_error = "no attempt"
    while True:
        ensure_deadline(deadline, "SSH to accept the key")
        try:
            result = run_ssh(config, instance, "true", timeout=45)
        except (OSError, subprocess.SubprocessError) as exc:
            last_error = str(exc)
        else:
            if result.returncode == 0:
                log("SSH is ready")
                return
            output = result.stderr or result.stdout or b""
            last_error = output.decode("utf-8", "replace")[-400:]
        log(f"SSH is not ready yet: "
            f"{(last_error.splitlines() or [''])[0][:160]}")
        _sleep(SSH_POLL_S)


def _port_open(port):
    """Return whether something accepts TCP on the local tunnel port."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def open_tunnel(config, instance):
    """Open the local forward and wait until it accepts connections."""
    argv = _ssh_argv(config, instance, forward=True)
    log_path = Path(config.out) / "tunnel.log"
    log_handle = log_path.open("ab")
    try:
        process = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=log_handle,
        )
    except OSError:
        log_handle.close()
        raise
    deadline = _now() + TUNNEL_TIMEOUT_S
    while _now() < deadline:
        if process.poll() is not None:
            log_handle.close()
            raise SmokeError(
                "the SSH tunnel exited before forwarding; see tunnel.log"
            )
        if _port_open(config.http_port):
            log(f"SSH tunnel ready on 127.0.0.1:{config.http_port}")
            return Tunnel(process, log_handle, config.http_port)
        _sleep(0.5)
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    log_handle.close()
    raise SmokeError("the SSH tunnel did not open in time; see tunnel.log")


def wait_for_comfy(config, deadline):
    """Wait until the tunneled ComfyUI answers ``/system_stats``."""
    url = f"http://127.0.0.1:{config.http_port}/system_stats"
    last_error = "no attempt"
    while True:
        ensure_deadline(deadline, "ComfyUI /system_stats to answer")
        try:
            status, body, _headers = http_request("GET", url, timeout=15)
            document = json.loads(body)
            if status == 200 and isinstance(document, dict):
                log("ComfyUI is ready")
                return
            last_error = f"unexpected /system_stats document at HTTP {status}"
        except HttpError as exc:
            last_error = f"HTTP {exc.status}"
        except (SmokeError, OSError, ValueError) as exc:
            last_error = str(exc)
        log(f"ComfyUI is not ready yet: {last_error[:160]}")
        _sleep(COMFY_POLL_S)


def _flatten_leaves(document):
    """Flatten a graph into ``(path...) -> leaf`` pairs for a diff."""
    leaves = {}

    def walk(prefix, value):
        if isinstance(value, dict):
            for key, item in value.items():
                walk(prefix + (str(key),), item)
        else:
            leaves[prefix] = value

    walk((), document)
    return leaves


def ensure_allowed_changes(
    before, after, changed_paths, removed_nodes=(), removed_paths=(),
):
    """Fail when the builder changed anything outside the allowed set."""
    before_leaves = _flatten_leaves(before)
    after_leaves = _flatten_leaves(after)
    removed = set(before_leaves) - set(after_leaves)
    added = set(after_leaves) - set(before_leaves)
    changed = {
        path for path in set(before_leaves) & set(after_leaves)
        if before_leaves[path] != after_leaves[path]
    }
    removed_nodes = {str(node) for node in removed_nodes}
    unexpected = []
    for path in sorted(removed):
        if path[0] in removed_nodes or path in set(removed_paths):
            continue
        unexpected.append(f"removed {'.'.join(path)}")
    for path in sorted(added):
        unexpected.append(f"added {'.'.join(path)}")
    for path in sorted(changed):
        if path not in set(changed_paths):
            unexpected.append(f"changed {'.'.join(path)}")
    if unexpected:
        raise GraphError(
            "the graph builder mutated fields outside the allowed set: "
            + "; ".join(unexpected[:8])
        )


def _node_entries(document, class_type):
    """Return ``(node id, node)`` pairs of one class in the graph."""
    return [
        (str(node_id), node)
        for node_id, node in document.items()
        if isinstance(node, dict) and node.get("class_type") == class_type
    ]


def _single_node(document, class_type):
    """Return the only node of a class, or fail on a missing or duplicated one."""
    entries = _node_entries(document, class_type)
    if len(entries) != 1:
        raise GraphError(
            f"the preset must contain exactly one {class_type}, "
            f"found {len(entries)}"
        )
    return entries[0]


def preset_path(scenario):
    """Return the repository path of the scenario's API preset."""
    directory, name = PRESET_FILES[scenario]
    return BUILD_DIR / directory / name


def preset_rule(scenario):
    """Return the profile contract of the scenario's preset."""
    return h3_profile.WORKFLOW_RULES[PRESET_FILES[scenario][1]]


def _as_int(value, name):
    """Return a preset integer or fail with the preset contract message."""
    try:
        return int(value)
    except (TypeError, ValueError):
        raise GraphError(f"the preset {name} is not an integer: {value!r}") \
            from None


def _validate_preset(document, scenario):
    """Check the preset still matches the scenario contract before editing."""
    rule = preset_rule(scenario)
    _prompt_id, prompt_node = _single_node(
        document, SCENARIO_PROMPT_NODES[scenario]
    )
    inputs = prompt_node.get("inputs") or {}
    for key, expected in (
        ("width", rule["width"]),
        ("height", rule["height"]),
        ("length", rule["length"]),
    ):
        actual = _as_int(inputs.get(key), key)
        if actual != int(expected):
            raise GraphError(
                f"{PRESET_FILES[scenario][1]} has {key}={inputs.get(key)!r}, "
                f"expected {expected}"
            )
    _scheduler_id, scheduler = _single_node(document, "BasicScheduler")
    steps = _as_int(
        (scheduler.get("inputs") or {}).get("steps"), "steps"
    )
    if steps != int(rule["steps"]):
        raise GraphError(
            f"{PRESET_FILES[scenario][1]} has steps={steps!r}, "
            f"expected {rule['steps']}"
        )
    _single_node(document, "SaveVideo")
    _single_node(document, "CreateVideo")
    _single_node(document, "VAEDecode")
    _single_node(document, "RandomNoise")
    _single_node(document, "VAEDecodeAudio")
    if scenario == "lite":
        if _node_entries(document, "MiniMaxH3ReferenceToVideo"):
            raise GraphError("the lite preset must not use the R2V node")
        if _node_entries(document, "LoadImage"):
            raise GraphError("the lite preset must not load a reference image")
    else:
        _single_node(document, "MiniMaxH3ReferenceToVideo")
        _single_node(document, "LoadImage")
        if _node_entries(document, "MiniMaxH3ImageToVideo"):
            raise GraphError("the full preset must use the R2V node")


def _iter_links(value):
    """Yield every ``[node id, slot]`` link found in nested inputs."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_links(item)
        return
    if isinstance(value, list):
        if len(value) == 2 and isinstance(value[0], str) \
                and isinstance(value[1], int):
            yield value[0]
            return
        for item in value:
            yield from _iter_links(item)


def _is_referenced(document, node_id):
    """Return whether any remaining node links to this node id."""
    wanted = str(node_id)
    return any(
        link == wanted
        for node in document.values()
        if isinstance(node, dict)
        for link in _iter_links(node.get("inputs") or {})
    )


def _strip_audio(document):
    """Remove the audio branch from a T2V graph; return what was removed."""
    removed_nodes = set()
    removed_paths = set()
    for create_id, create in _node_entries(document, "CreateVideo"):
        inputs = create.get("inputs") or {}
        if "audio" in inputs:
            removed_paths.add((create_id, "inputs", "audio"))
            del inputs["audio"]
    audio_loaders = set()
    for audio_id, audio in _node_entries(document, "VAEDecodeAudio"):
        link = (audio.get("inputs") or {}).get("vae")
        if isinstance(link, list) and link:
            audio_loaders.add(str(link[0]))
        removed_nodes.add(audio_id)
    for audio_id in removed_nodes:
        del document[audio_id]
    for loader_id in audio_loaders:
        loader = document.get(loader_id)
        if loader is None:
            continue
        if loader.get("class_type") != "VAELoader":
            raise GraphError(
                f"the audio decoder points at {loader_id}, which is not a "
                "VAELoader"
            )
        if not _is_referenced(document, loader_id):
            del document[loader_id]
            removed_nodes.add(loader_id)
    for node_id, node in document.items():
        for link in _iter_links(node.get("inputs") or {}):
            if link in removed_nodes:
                raise GraphError(
                    f"node {node_id} still links to the removed audio node "
                    f"{link}"
                )
    return removed_nodes, removed_paths


def _require_audio(document, expected):
    """Assert that the graph does or does not carry a muxed audio track."""
    decoders = _node_entries(document, "VAEDecodeAudio")
    create_nodes = _node_entries(document, "CreateVideo")
    has_audio = bool(decoders) and any(
        "audio" in (create.get("inputs") or {})
        for _create_id, create in create_nodes
    )
    if has_audio != expected:
        state = "has" if has_audio else "has no"
        wanted = "keep" if expected else "remove"
        raise GraphError(
            f"the built {state} audio branch, but the scenario must {wanted} "
            "it"
        )
    if expected:
        audio_id, _audio = _single_node(document, "VAEDecodeAudio")
        link = (document[audio_id].get("inputs") or {}).get("vae")
        if not isinstance(link, list) or not link:
            raise GraphError("the audio decoder lost its audio VAE link")
        loader = document.get(str(link[0]))
        if not loader or loader.get("class_type") != "VAELoader":
            raise GraphError("the audio VAE loader is missing from the graph")


def build_graph(
    scenario, prompt, seed, filename_prefix, image_name=None, source=None,
):
    """Build the API graph with only the substitutions the issue allows."""
    if scenario not in SCENARIOS:
        raise GraphError(f"unknown scenario {scenario!r}")
    path = Path(source) if source is not None else preset_path(scenario)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GraphError(f"cannot read the preset {path}: {exc}") from None
    if not isinstance(document, dict) or not document:
        raise GraphError(f"the preset {path} is not an API graph")
    original = copy.deepcopy(document)
    _validate_preset(document, scenario)
    prompt_id, prompt_node = _single_node(
        document, SCENARIO_PROMPT_NODES[scenario]
    )
    prompt_node["inputs"]["prompt"] = prompt
    noise_id, noise_node = _single_node(document, "RandomNoise")
    noise_node["inputs"]["noise_seed"] = int(seed)
    save_id, save_node = _single_node(document, "SaveVideo")
    save_node["inputs"]["filename_prefix"] = filename_prefix
    changed = {
        (prompt_id, "inputs", "prompt"),
        (noise_id, "inputs", "noise_seed"),
        (save_id, "inputs", "filename_prefix"),
    }
    removed_nodes = set()
    removed_paths = set()
    if scenario == "full":
        if not image_name:
            raise GraphError(
                "the full R2V scenario requires an uploaded reference image"
            )
        image_id, image_node = _single_node(document, "LoadImage")
        image_node["inputs"]["image"] = image_name
        changed.add((image_id, "inputs", "image"))
        _require_audio(document, expected=True)
    else:
        removed_nodes, removed_paths = _strip_audio(document)
        _require_audio(document, expected=False)
    ensure_allowed_changes(
        original, document, changed, removed_nodes, removed_paths
    )
    return document


def make_reference_png(width=544, height=960):
    """Return a deterministic gradient PNG; it contains no personal photo."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend((
                24 + (x * 180) // width,
                32 + (y * 150) // height,
                96 + ((x + y) * 60) // (width + height),
            ))

    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def upload_reference(
    base_url, data, filename="h3_smoke_ref.png", content_type="image/png",
):
    """Upload one reference image to ComfyUI and return its LoadImage name."""
    boundary = f"----h3smoke{uuid.uuid4().hex}"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; '
        f'filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    tail = (
        f"\r\n--{boundary}\r\n"
        'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="type"\r\n\r\ninput\r\n'
        f"--{boundary}--\r\n"
    ).encode()
    try:
        _status, body, _headers = http_request(
            "POST", f"{base_url}/upload/image", data=head + data + tail,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            timeout=120,
        )
    except HttpError as exc:
        text = redact(exc.body.decode("utf-8", "replace"), "")
        raise SmokeError(
            f"ComfyUI /upload/image failed with HTTP {exc.status}: "
            f"{text[:600]}"
        ) from None
    try:
        document = json.loads(body)
    except ValueError:
        raise SmokeError("ComfyUI /upload/image returned non-JSON") from None
    if not isinstance(document, dict):
        raise SmokeError("ComfyUI /upload/image returned an unexpected body")
    name = document.get("name")
    if not name:
        raise SmokeError("ComfyUI /upload/image returned no file name")
    subfolder = str(document.get("subfolder") or "").strip("/")
    return f"{subfolder}/{name}" if subfolder else name


def _json_or_none(raw):
    """Decode a JSON body, returning None for a non-JSON response."""
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def submit_prompt(base_url, graph, directory):
    """POST the graph to ComfyUI and return its prompt id."""
    body = {
        "prompt": graph,
        "client_id": uuid.uuid4().hex,
    }
    try:
        _status, raw, _headers = http_request(
            "POST", f"{base_url}/prompt",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            timeout=120,
        )
    except HttpError as exc:
        document = _json_or_none(exc.body)
        text = exc.body.decode("utf-8", "replace")
        write_json(directory, "prompt_error.json", {
            "status": exc.status,
            "body": text,
            "node_errors": (
                document.get("node_errors")
                if isinstance(document, dict) else None
            ),
        })
        raise SmokeError(
            f"ComfyUI /prompt failed with HTTP {exc.status}: {text[:1200]}"
        ) from None
    document = _json_or_none(raw)
    if not isinstance(document, dict):
        write_json(directory, "prompt_error.json", {
            "status": 200,
            "body": raw.decode("utf-8", "replace"),
            "node_errors": None,
        })
        raise SmokeError("ComfyUI /prompt returned non-JSON")
    if document.get("node_errors"):
        write_json(directory, "prompt_error.json", {
            "status": 200,
            "body": document,
            "node_errors": document.get("node_errors"),
        })
        raise SmokeError(
            "ComfyUI rejected the graph: "
            + json.dumps(document.get("node_errors"))[:1200]
        )
    prompt_id = document.get("prompt_id")
    if not prompt_id:
        raise SmokeError("ComfyUI /prompt returned no prompt_id")
    return str(prompt_id)


def _queue_snapshot(base_url):
    """Read ``GET /queue`` for diagnostics; never mask the original error."""
    try:
        _status, raw, _headers = http_request(
            "GET", f"{base_url}/queue", timeout=30
        )
    except (SmokeError, OSError) as exc:
        return {"error": str(exc)}
    document = _json_or_none(raw)
    if isinstance(document, dict):
        return document
    return {"body": raw.decode("utf-8", "replace")}


def wait_for_history(base_url, prompt_id, deadline, directory):
    """Poll ``/history`` until ComfyUI completes the prompt."""
    seen_at = _now()
    while True:
        ensure_deadline(deadline, f"prompt {prompt_id} to finish")
        try:
            _status, raw, _headers = http_request(
                "GET", f"{base_url}/history/{urllib.parse.quote(prompt_id)}",
                timeout=60,
            )
        except HttpError as exc:
            text = exc.body.decode("utf-8", "replace")
            write_json(directory, "history_error.json", {
                "status": exc.status,
                "body": text,
            })
            raise SmokeError(
                f"ComfyUI /history failed with HTTP {exc.status}: "
                f"{text[:1200]}"
            ) from None
        document = _json_or_none(raw)
        if not isinstance(document, dict):
            raise SmokeError("ComfyUI /history returned non-JSON")
        entry = document.get(prompt_id)
        if entry is not None:
            state = entry.get("status") or {}
            if state.get("status_str") == "error":
                queue = _queue_snapshot(base_url)
                write_json(directory, "history_error.json", {
                    "status": state,
                    "messages": state.get("messages") or [],
                    "queue": queue,
                })
                raise SmokeError(
                    "ComfyUI reported an execution error: "
                    + json.dumps(state.get("messages") or [])[:1500]
                )
            if state.get("completed"):
                return entry
        elif _now() - seen_at > QUEUE_GRACE_S:
            queue = _queue_snapshot(base_url)
            running = [item[1] for item in queue.get("queue_running", [])]
            pending = [item[1] for item in queue.get("queue_pending", [])]
            if prompt_id not in running + pending:
                write_json(directory, "queue.json", queue)
                raise SmokeError(
                    f"prompt {prompt_id} vanished from the queue"
                )
        _sleep(HISTORY_POLL_S)


def find_video_output(entry, save_node_id, directory):
    """Find the SaveVideo ``filename/subfolder/type`` record in history."""
    outputs = entry.get("outputs") or {}
    if not isinstance(outputs, dict):
        write_json(directory, "history.json", entry)
        raise SmokeError("the history outputs are not an object")
    ordered = []
    key = str(save_node_id)
    if key in outputs:
        ordered.append(outputs[key])
    ordered.extend(
        output for node_id, output in outputs.items() if node_id != key
    )
    records = []
    for output in ordered:
        if not isinstance(output, dict):
            continue
        for name in ("gifs", "images", "videos"):
            items = output.get(name)
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and all(
                    field in item
                    for field in ("filename", "subfolder", "type")
                ):
                    records.append(item)
    if not records:
        write_json(directory, "history.json", entry)
        raise SmokeError(
            "the SaveVideo history entry has no filename/subfolder/type "
            "record; the full response is in history.json"
        )
    for record in records:
        if str(record["filename"]).lower().endswith(".mp4"):
            return record
    return records[0]


def _is_mp4(data):
    """Return whether the bytes look like a native MP4 container."""
    return len(data) >= 12 and data[4:8] == b"ftyp"


def download_video(base_url, record):
    """Download one SaveVideo record through ``GET /view``."""
    query = urllib.parse.urlencode({
        "filename": record["filename"],
        "subfolder": record["subfolder"],
        "type": record["type"],
    })
    try:
        _status, data, _headers = http_request(
            "GET", f"{base_url}/view?{query}", timeout=300
        )
    except HttpError as exc:
        text = exc.body.decode("utf-8", "replace")
        raise SmokeError(
            f"ComfyUI /view failed with HTTP {exc.status}: {text[:600]}"
        ) from None
    if not data:
        raise SmokeError("ComfyUI /view returned an empty body")
    if not _is_mp4(data):
        raise SmokeError("ComfyUI /view returned something that is not MP4")
    return data


def save_video(directory, data, scenario, suffix=""):
    """Save the downloaded MP4 and return its path and local SHA-256."""
    path = Path(directory) / f"native_{scenario}{suffix}.mp4"
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def decode_remote(config, instance, video, expected_audio, timeout=900):
    """Upload the MP4 to the instance and run the full PyAV decode there."""
    encoded = base64.b64encode(DECODE_SCRIPT.encode()).decode()
    script_path = "/tmp/h3-smoke-decode.py"
    video_path = f"/tmp/h3-smoke-{uuid.uuid4().hex}.mp4"
    command = (
        f"printf '%s' {encoded} | base64 -d > {script_path} && "
        f"cat > {video_path} && "
        f"{REMOTE_PYTHON} {script_path} {video_path}; rc=$?; "
        f"rm -f {script_path} {video_path}; exit $rc"
    )
    try:
        result = run_ssh(
            config, instance, command, stdin=video, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SmokeError(f"remote decode over SSH failed: {exc}") from None
    stdout = (result.stdout or b"").decode("utf-8", "replace")
    stderr = (result.stderr or b"").decode("utf-8", "replace")
    if result.returncode != 0:
        raise SmokeError(
            f"remote PyAV decode failed with exit {result.returncode}: "
            f"{(stderr or stdout)[-1200:]}"
        )
    payload = None
    for line in reversed(stdout.splitlines()):
        candidate = _json_or_none(line)
        if isinstance(candidate, dict):
            payload = candidate
            break
    if payload is None:
        raise SmokeError(
            "remote PyAV decode returned no JSON: " + (stdout or stderr)[-800:]
        )
    frames = int(payload.get("decoded_frames") or 0)
    has_audio = bool(payload.get("has_audio"))
    expected_frames = int(preset_rule(config.scenario)["length"])
    if frames != expected_frames:
        raise SmokeError(
            f"remote PyAV decoded {frames} frames, expected {expected_frames}"
        )
    if has_audio != expected_audio:
        raise SmokeError(
            f"remote PyAV reports has_audio={has_audio}, "
            f"expected {expected_audio}"
        )
    remote_sha = payload.get("sha256")
    local_sha = hashlib.sha256(video).hexdigest()
    if remote_sha and remote_sha != local_sha:
        raise SmokeError(
            "the file decoded on the instance differs from the downloaded "
            f"MP4 (remote {remote_sha}, local {local_sha})"
        )
    return {
        "decoded_frames": frames,
        "has_audio": has_audio,
        "sha256": local_sha,
    }


def prepare_reference(config, base_url, run_id):
    """Upload the run's reference image once and return its LoadImage name.

    The generated gradient stays the fallback for the full scenario without
    ``--reference``. A user reference is uploaded byte for byte: no local
    resize, crop or re-encode happens here, and its local path never reaches
    the graph, the manifest or a log line.
    """
    data = config.reference_data
    suffix = config.reference_suffix or ".png"
    if data is None:
        data = make_reference_png(
            preset_rule("full")["width"], preset_rule("full")["height"]
        )
        (Path(config.out) / "reference.png").write_bytes(data)
        filename = "h3_smoke_ref.png"
    else:
        filename = f"h3_smoke_ref_{run_id}{suffix}"
    image_name = upload_reference(
        base_url, data, filename=filename,
        content_type=REFERENCE_CONTENT_TYPES[suffix],
    )
    log(f"reference image uploaded as {image_name}")
    return image_name


def job_prefix(config, job, run_id, multi):
    """Return the SaveVideo prefix that is unique to this job and run."""
    stem = f"_{job.index:02d}" if multi else ""
    return f"video/h3_smoke_{config.scenario}_{run_id}{stem}"


def generate_job(
    config, base_url, instance, deadline, job, image_name, run_id, multi,
):
    """Submit one job over the shared tunnel and verify its own MP4."""
    stem = f"_{job.index:02d}" if multi else ""
    filename_prefix = job_prefix(config, job, run_id, multi)
    graph = build_graph(
        config.scenario, job.prompt, job.seed, filename_prefix,
        image_name=image_name,
    )
    write_json(config.out, f"graph{stem}.json", graph)
    save_id, _save = _single_node(graph, "SaveVideo")
    prompt_id = submit_prompt(base_url, graph, config.out)
    log(f"prompt {prompt_id} queued")
    entry = wait_for_history(base_url, prompt_id, deadline, config.out)
    record = find_video_output(entry, save_id, config.out)
    data = download_video(base_url, record)
    path, sha256 = save_video(config.out, data, config.scenario, stem)
    log(f"downloaded {len(data)} bytes, sha256 {sha256}")
    decoded = decode_remote(
        config, instance, data, SCENARIO_AUDIO[config.scenario]
    )
    return Generation(
        prompt=job.prompt,
        seed=job.seed,
        prompt_id=prompt_id,
        filename_prefix=filename_prefix,
        file=path.name,
        decoded_frames=decoded["decoded_frames"],
        has_audio=decoded["has_audio"],
        sha256=sha256,
        size=len(data),
    )


def generate_video(config, base_url, instance, deadline):
    """Run every job of the run in order on the one rented instance."""
    Path(config.out).mkdir(parents=True, exist_ok=True)
    jobs = plan_jobs(config)
    multi = is_multi_job(config)
    run_id = uuid.uuid4().hex[:10]
    image_name = None
    if config.scenario == "full":
        image_name = prepare_reference(config, base_url, run_id)
    generations = []
    for job in jobs:
        ensure_deadline(deadline, f"job {job.index} of {len(jobs)} to start")
        if multi:
            log(f"job {job.index}/{len(jobs)}: seed {job.seed}")
        generations.append(generate_job(
            config, base_url, instance, deadline, job, image_name, run_id,
            multi,
        ))
    return generations


def render_manifest(config, generations, offer_id, instance_id, boot_s,
                    wall_s):
    """Build the manifest without any secret or local path.

    A legacy run keeps the original flat keys; ``--jobs`` writes one record per
    generation under ``jobs`` in the order the jobs were submitted.
    """
    jobs = plan_jobs(config)
    if len(generations) != len(jobs):
        raise SmokeError(
            f"{len(generations)} generation result(s) for {len(jobs)} job(s)"
        )
    if config.jobs is not None:
        payload = {
            "image": config.image,
            "digest": config.digest,
            "scenario": config.scenario,
            "offer_id": offer_id,
            "instance_id": instance_id,
            "boot_s": round(max(0.0, boot_s), 3),
            "wall_s": round(max(0.0, wall_s), 3),
        }
        if config.reference_sha256:
            payload["reference_sha256"] = config.reference_sha256
        payload["jobs"] = [
            {
                "prompt": generation.prompt,
                "seed": generation.seed,
                "prompt_id": generation.prompt_id,
                "filename_prefix": generation.filename_prefix,
                "file": generation.file,
                "decoded_frames": generation.decoded_frames,
                "has_audio": generation.has_audio,
                "sha256": generation.sha256,
                "bytes": generation.size,
            }
            for generation in generations
        ]
        return payload
    generation = generations[0]
    return {
        "image": config.image,
        "digest": config.digest,
        "scenario": config.scenario,
        "prompt": config.prompt,
        "seed": config.seed,
        "prompt_id": generation.prompt_id,
        "offer_id": offer_id,
        "instance_id": instance_id,
        "decoded_frames": generation.decoded_frames,
        "has_audio": generation.has_audio,
        "sha256": generation.sha256,
        "bytes": generation.size,
        "boot_s": round(max(0.0, boot_s), 3),
        "wall_s": round(max(0.0, wall_s), 3),
    }


def _instance_visible(client, instance_id):
    """Return whether the instance is still listed by Vast.ai."""
    return any(
        str(instance.get("id")) == str(instance_id)
        for instance in client.list_instances()
    )


def destroy_instance(client, instance_id):
    """Delete and confirm the instance is gone, up to six attempts."""
    last_error = None
    for attempt in range(1, DELETE_ATTEMPTS + 1):
        try:
            client.delete(instance_id)
        except Exception as exc:  # noqa: BLE001 - retried and reported
            last_error = exc
        try:
            visible = _instance_visible(client, instance_id)
        except Exception as exc:  # noqa: BLE001 - retried and reported
            last_error = exc
        else:
            if not visible:
                log(f"instance {instance_id} is destroyed")
                return
        log(f"instance {instance_id} is still visible "
            f"(attempt {attempt}/{DELETE_ATTEMPTS})")
        if attempt < DELETE_ATTEMPTS:
            _sleep(CLEANUP_POLL_S * attempt)
    suffix = f": {last_error}" if last_error else ""
    raise SmokeError(
        f"instance {instance_id} is still visible after "
        f"{DELETE_ATTEMPTS} delete attempts{suffix}"
    )


def write_failure(directory, stage, error, instance_id, api_key):
    """Write a redacted failure record; the API key never reaches disk."""
    payload = {
        "stage": stage,
        "error_type": type(error).__name__,
        "error": redact(error, api_key),
        "instance_id": instance_id,
    }
    return write_json(directory, "failure.json", payload)


def _run_lifecycle(config, client):
    """Run the paid part and always clean up the instance."""
    out = Path(config.out)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log(f"error: cannot create the artifact directory {out}: {exc}")
        return 1
    started = _now()
    ttl_deadline = started + config.ttl_min * 60
    stage = "preflight"
    instance_id = None
    tunnel = None
    offer_id = None
    offer = None
    failure = None
    cleanup_errors = []
    status = 1
    try:
        ensure_no_live_smoke(client)
        stage = "offer"
        offer_id, offer = select_offer(client, config)
        log(f"offer {offer_id} selected for scenario {config.scenario}")
        stage = "create"
        instance_id = create_instance(client, config, offer_id)
        write_instance_state(
            out, config, offer_id, instance_id, offer
        )
        log(f"instance {instance_id} created; id saved to {out}")
        created_at = _now()
        stage = "instance"
        instance = wait_for_instance(
            client, instance_id,
            min(created_at + INSTANCE_TIMEOUT_S, ttl_deadline),
        )
        stage = "ssh"
        wait_for_ssh(
            config, instance, min(started + SSH_TIMEOUT_S, ttl_deadline)
        )
        stage = "tunnel"
        tunnel = open_tunnel(config, instance)
        stage = "comfy"
        wait_for_comfy(config, min(started + SSH_TIMEOUT_S, ttl_deadline))
        boot_s = _now() - created_at
        log(f"boot took {boot_s:.1f}s")
        stage = "generate"
        generations = generate_video(config, tunnel.base_url, instance,
                                     ttl_deadline)
        ensure_deadline(ttl_deadline, "the overall TTL")
        stage = "manifest"
        manifest = render_manifest(
            config, generations, offer_id, instance_id, boot_s,
            _now() - started,
        )
        write_json(out, "manifest.json", manifest)
        log(f"manifest written to {out / 'manifest.json'}")
        status = 0
    except KeyboardInterrupt:
        failure = SmokeInterrupted("smoke run interrupted")
        status = 130
        log(f"interrupted during {stage}; destroying the instance")
    except Exception as exc:  # noqa: BLE001 - CLI boundary, cleanup follows
        failure = exc
        status = 1
        log(
            f"error during {stage}: {type(exc).__name__}: "
            f"{redact(exc, config.api_key)}"
        )
    finally:
        if tunnel is not None:
            try:
                tunnel.stop()
            except Exception as exc:  # noqa: BLE001 - cleanup is best effort
                cleanup_errors.append(exc)
        if instance_id is not None:
            try:
                destroy_instance(client, instance_id)
            except Exception as exc:  # noqa: BLE001 - reported below
                cleanup_errors.append(exc)
        if failure is not None:
            try:
                write_failure(out, stage, failure, instance_id, config.api_key)
            except OSError as exc:
                log(f"warning: cannot write failure.json: {exc}")
        if cleanup_errors:
            status = 1
            for error in cleanup_errors:
                log(
                    f"cleanup failed for instance {instance_id}: "
                    f"{redact(error, config.api_key)}"
                )
            try:
                write_json(out, "cleanup.json", {
                    "instance_id": instance_id,
                    "attempts": DELETE_ATTEMPTS,
                    "errors": [
                        redact(error, config.api_key)
                        for error in cleanup_errors
                    ],
                })
            except OSError as exc:
                log(f"warning: cannot write cleanup.json: {exc}")
            log(
                f"instance {instance_id} may still be running; destroy it "
                "manually before another smoke run"
            )
    return status


def run_smoke(args, environ=None, client=None):
    """Validate the run, then execute the lifecycle and return an exit code."""
    config = load_config(args, environ)
    ensure_port_free(config.http_port)
    if client is None:
        client = VastClient(config.api_key)
    return _run_lifecycle(config, client)


def _install_signal_handlers():
    """Turn SIGTERM/SIGHUP into an exception so finally can destroy."""

    def handler(signum, _frame):
        raise SmokeInterrupted(f"received signal {signum}")

    for name in ("SIGTERM", "SIGHUP"):
        value = getattr(signal, name, None)
        if value is None:
            continue
        try:
            signal.signal(value, handler)
        except (ValueError, OSError):
            continue


def main(argv=None, environ=None, client=None):
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    _install_signal_handlers()
    try:
        return run_smoke(args, environ, client)
    except ConfigError as exc:
        log(f"error: {exc}")
        return 2
    except KeyboardInterrupt:
        log("interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
