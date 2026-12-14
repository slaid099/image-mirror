"""Offline tests for the cold-start Vast.ai smoke tool.

Nothing here touches the network, Vast.ai, SSH or a subprocess. The graph
tests read the two checked-in presets; every paid or remote seam is replaced
by a small double. A live run is a separate release step.
"""

import argparse
import copy
import hashlib
import io
import json
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

BUILD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD_DIR))

import smoke_vast  # noqa: E402

DIGEST = "sha256:" + "a" * 64
API_KEY = "test-vast-key"
PUBLIC_KEY = "ssh-ed25519 AAAATEST smoke@test"
MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64
MP4_B = b"\x00\x00\x00\x18ftypisom" + b"\x01" * 64
INSTANCE = {
    "id": 77,
    "ssh_host": "203.0.113.10",
    "ssh_port": 2222,
    "actual_status": "running",
    "cur_state": "running",
    "label": "h3-smoke",
}
MANIFEST_KEYS = {
    "image", "digest", "scenario", "prompt", "seed", "prompt_id",
    "offer_id", "instance_id", "decoded_frames", "has_audio", "sha256",
    "bytes", "boot_s", "wall_s",
}
JOB_MANIFEST_KEYS = {
    "image", "digest", "scenario", "offer_id", "instance_id", "boot_s",
    "wall_s", "jobs",
}
JOB_KEYS = {
    "prompt", "seed", "prompt_id", "filename_prefix", "file",
    "decoded_frames", "has_audio", "sha256", "bytes",
}


def make_ssh_key(directory):
    """Create a fake private key and its public companion."""
    private = Path(directory) / "id_ed25519"
    private.write_text("PRIVATE KEY", encoding="utf-8")
    Path(str(private) + ".pub").write_text(
        PUBLIC_KEY + "\n", encoding="utf-8"
    )
    return private


def make_args(directory, **overrides):
    """Return a parsed-argument namespace with valid defaults."""
    values = {
        "scenario": "lite",
        "digest": DIGEST,
        "image": smoke_vast.DEFAULT_IMAGE,
        "offer_id": 1,
        "gpu_names": None,
        "ssh_key": str(make_ssh_key(directory)),
        "disk": 200,
        "ttl_min": 175,
        "http_port": 18188,
        "out": str(Path(directory) / "out"),
        "jobs": None,
        "reference": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def make_config(directory, **overrides):
    """Return a validated Config without touching Vast.ai."""
    args = make_args(directory, **overrides)
    return smoke_vast.load_config(args, {"VAST_API_KEY": API_KEY})


def write_jobs(directory, jobs, name="jobs.json"):
    """Write a --jobs array and return its path."""
    path = Path(directory) / name
    path.write_text(
        jobs if isinstance(jobs, str) else json.dumps(jobs),
        encoding="utf-8",
    )
    return path


def write_reference(
    directory, name="reference.png", data=b"\x89PNG\r\n\x1a\nref",
):
    """Write a fake reference file and return its path."""
    path = Path(directory) / name
    path.write_bytes(data)
    return path


def make_generation(
    prompt="a calm walk", seed=smoke_vast.SMOKE_SEED, prompt_id="pid-1",
    filename_prefix="video/h3_smoke_lite_run", file="native_lite.mp4",
    decoded_frames=124, has_audio=False, sha256="d" * 64, size=4321,
):
    """Build one verified generation record for manifest and lifecycle tests."""
    return smoke_vast.Generation(
        prompt=prompt,
        seed=seed,
        prompt_id=prompt_id,
        filename_prefix=filename_prefix,
        file=file,
        decoded_frames=decoded_frames,
        has_audio=has_audio,
        sha256=sha256,
        size=size,
    )


class FakeVast:
    """A Vast.ai double that records every create and delete."""

    def __init__(self, instances=None, offers=None, create_id=77,
                 sticky=False, fail_delete=0):
        self.instances = [dict(item) for item in (instances or [])]
        self.offer_list = list(offers or [])
        self.create_id = create_id
        self.sticky = sticky
        self.fail_delete = fail_delete
        self.list_calls = 0
        self.create_calls = 0
        self.delete_calls = 0
        self.deleted = []
        self.last_query = None
        self.last_offer = None
        self.last_create_payload = None

    def list_instances(self):
        self.list_calls += 1
        return [dict(item) for item in self.instances]

    def offers(self, query):
        self.last_query = query
        return list(self.offer_list)

    def create(self, offer_id, payload):
        self.create_calls += 1
        self.last_offer = offer_id
        self.last_create_payload = payload
        self.instances.append(dict(INSTANCE, id=self.create_id))
        return self.create_id

    def delete(self, instance_id):
        self.delete_calls += 1
        if self.fail_delete:
            self.fail_delete -= 1
            raise smoke_vast.VastError("transient delete failure")
        self.deleted.append(instance_id)
        if not self.sticky:
            self.instances = [
                item for item in self.instances
                if str(item.get("id")) != str(instance_id)
            ]


class FakeTunnel:
    """A tunnel double that records whether it was stopped."""

    def __init__(self, port=18188):
        self.base_url = f"http://127.0.0.1:{port}"
        self.stopped = False

    def stop(self):
        self.stopped = True


class FakeHttp:
    """A callable replacing ``smoke_vast.http_request``."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, data=None, headers=None, timeout=60):
        self.calls.append({
            "method": method,
            "url": url,
            "data": data,
            "headers": headers or {},
            "timeout": timeout,
        })
        if not self.responses:
            raise AssertionError(f"unexpected request: {method} {url}")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class GraphTest(unittest.TestCase):
    """The two scenarios may only change the fields the issue allows."""

    def test_lite_graph_is_silent_and_keeps_the_video_path(self):
        original = json.loads(
            smoke_vast.preset_path("lite").read_text(encoding="utf-8")
        )
        built = smoke_vast.build_graph(
            "lite", "a calm walk", 11, "video/smoke"
        )
        self.assertEqual(set(built), set(original) - {"4", "13"})
        self.assertFalse(
            [node for node in built.values()
             if node["class_type"] == "VAEDecodeAudio"]
        )
        self.assertFalse(
            [node for node in built.values()
             if (node.get("inputs") or {}).get("vae_name")
             == "minimax_h3_audio_vae_fp32.safetensors"]
        )
        create = next(
            node for node in built.values()
            if node["class_type"] == "CreateVideo"
        )
        self.assertNotIn("audio", create["inputs"])
        self.assertEqual(built["6"]["class_type"], "MiniMaxH3ImageToVideo")
        self.assertEqual(built["6"]["inputs"]["prompt"], "a calm walk")
        self.assertEqual(built["6"]["inputs"]["width"], 544)
        self.assertEqual(built["6"]["inputs"]["height"], 960)
        self.assertEqual(built["6"]["inputs"]["length"], 124)
        self.assertEqual(built["9"]["inputs"]["steps"], 8)
        self.assertEqual(built["10"]["inputs"]["noise_seed"], 11)
        self.assertEqual(
            built["15"]["inputs"]["filename_prefix"], "video/smoke"
        )
        self.assertEqual(built["3"]["class_type"], "VAELoader")
        self.assertEqual(built["12"]["class_type"], "VAEDecode")

    def test_full_graph_keeps_audio_and_the_r2v_reference(self):
        original = json.loads(
            smoke_vast.preset_path("full").read_text(encoding="utf-8")
        )
        built = smoke_vast.build_graph(
            "full", "portrait of <Picture 1>", 12, "video/full",
            image_name="h3_smoke_ref.png",
        )
        self.assertEqual(set(built), set(original))
        self.assertEqual(built["6"]["class_type"],
                         "MiniMaxH3ReferenceToVideo")
        self.assertEqual(built["6"]["inputs"]["ref_images.ref_image_0"],
                         ["16", 0])
        self.assertEqual(built["16"]["inputs"]["image"],
                         "h3_smoke_ref.png")
        self.assertEqual(built["13"]["class_type"], "VAEDecodeAudio")
        self.assertEqual(built["14"]["inputs"]["audio"], ["13", 0])
        self.assertEqual(built["4"]["inputs"]["vae_name"],
                         "minimax_h3_audio_vae_fp32.safetensors")
        self.assertEqual(built["6"]["inputs"]["prompt"],
                         "portrait of <Picture 1>")
        self.assertEqual(built["10"]["inputs"]["noise_seed"], 12)
        self.assertEqual(built["15"]["inputs"]["filename_prefix"],
                         "video/full")

    def test_full_graph_requires_a_reference_image(self):
        with self.assertRaisesRegex(smoke_vast.GraphError, "reference"):
            smoke_vast.build_graph("full", "p", 1, "video/x")

    def test_lite_removes_only_the_audio_branch(self):
        original = json.loads(
            smoke_vast.preset_path("lite").read_text(encoding="utf-8")
        )
        built = smoke_vast.build_graph(
            "lite", "p", 1, "video/x", image_name=None
        )
        removed = set(original) - set(built)
        self.assertEqual(removed, {"4", "13"})
        smoke_vast.ensure_allowed_changes(
            original, built,
            changed_paths={
                ("6", "inputs", "prompt"),
                ("10", "inputs", "noise_seed"),
                ("15", "inputs", "filename_prefix"),
            },
            removed_nodes={"4", "13"},
            removed_paths={("14", "inputs", "audio")},
        )

    def test_a_job_only_substitutes_prompt_seed_and_prefix(self):
        allowed = {
            ("6", "inputs", "prompt"),
            ("10", "inputs", "noise_seed"),
            ("15", "inputs", "filename_prefix"),
        }
        for scenario in ("lite", "full"):
            with self.subTest(scenario=scenario):
                extra = (
                    {"image_name": "h3_smoke_ref_run.png"}
                    if scenario == "full" else {}
                )
                first = smoke_vast.build_graph(
                    scenario, "one", 1, "video/a", **extra
                )
                second = smoke_vast.build_graph(
                    scenario, "two", 2, "video/b", **extra
                )
                smoke_vast.ensure_allowed_changes(first, second, allowed)
                with self.assertRaisesRegex(
                    smoke_vast.GraphError, "outside the allowed set"
                ):
                    smoke_vast.ensure_allowed_changes(
                        first, second, allowed - {("6", "inputs", "prompt")}
                    )
                _id, first_prompt = smoke_vast._single_node(
                    first, smoke_vast.SCENARIO_PROMPT_NODES[scenario]
                )
                _id, second_prompt = smoke_vast._single_node(
                    second, smoke_vast.SCENARIO_PROMPT_NODES[scenario]
                )
                for key in set(first_prompt["inputs"]) - {"prompt"}:
                    self.assertEqual(
                        first_prompt["inputs"][key],
                        second_prompt["inputs"][key],
                    )
                _id, first_steps = smoke_vast._single_node(
                    first, "BasicScheduler"
                )
                _id, second_steps = smoke_vast._single_node(
                    second, "BasicScheduler"
                )
                self.assertEqual(first_steps, second_steps)

    def test_unexpected_graph_mutation_is_rejected(self):
        original = json.loads(
            smoke_vast.preset_path("lite").read_text(encoding="utf-8")
        )
        mutated = copy.deepcopy(original)
        mutated["6"]["inputs"]["width"] = 720
        with self.assertRaisesRegex(
            smoke_vast.GraphError, "outside the allowed set"
        ):
            smoke_vast.ensure_allowed_changes(original, mutated, set())
        with self.assertRaisesRegex(smoke_vast.GraphError, "width=720"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "preset.json"
                path.write_text(json.dumps(mutated), encoding="utf-8")
                smoke_vast.build_graph(
                    "lite", "p", 1, "video/x", source=path
                )

    def test_preset_with_the_wrong_step_count_is_rejected(self):
        document = json.loads(
            smoke_vast.preset_path("lite").read_text(encoding="utf-8")
        )
        document["9"]["inputs"]["steps"] = 12
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preset.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(smoke_vast.GraphError, "steps=12"):
                smoke_vast.build_graph(
                    "lite", "p", 1, "video/x", source=path
                )

    def test_a_duplicated_prompt_node_is_rejected(self):
        document = json.loads(
            smoke_vast.preset_path("lite").read_text(encoding="utf-8")
        )
        document["99"] = copy.deepcopy(document["6"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preset.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(
                smoke_vast.GraphError, "exactly one MiniMaxH3ImageToVideo"
            ):
                smoke_vast.build_graph(
                    "lite", "p", 1, "video/x", source=path
                )

    def test_generated_reference_png_has_the_scenario_canvas(self):
        png = smoke_vast.make_reference_png()
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        width, height, depth, color = struct.unpack(">IIBB", png[16:26])
        self.assertEqual((width, height, depth, color), (544, 960, 8, 2))
        self.assertEqual(png, smoke_vast.make_reference_png())


class ConfigTest(unittest.TestCase):
    """Bad arguments must fail before any Vast.ai call."""

    def test_rejects_bad_digests(self):
        bad = [
            "", "abc", "sha256:" + "A" * 64, "sha256:" + "a" * 63,
            "sha256:" + "g" * 64, "sha256:" + "a" * 65, None,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for value in bad:
                with self.subTest(digest=value):
                    args = make_args(tmp, digest=value)
                    with self.assertRaises(smoke_vast.ConfigError):
                        smoke_vast.load_config(
                            args, {"VAST_API_KEY": API_KEY}
                        )

    def test_accepts_a_pinned_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            self.assertEqual(config.digest, DIGEST)
            self.assertEqual(config.image_ref,
                             f"{smoke_vast.DEFAULT_IMAGE}@{DIGEST}")

    def test_rejects_disk_below_200_and_accepts_200(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(smoke_vast.ConfigError, "200"):
                smoke_vast.load_config(
                    make_args(tmp, disk=199), {"VAST_API_KEY": API_KEY}
                )
            self.assertEqual(make_config(tmp, disk=200).disk, 200)

    def test_api_key_is_read_only_from_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(tmp)
            with self.assertRaisesRegex(
                smoke_vast.ConfigError, "VAST_API_KEY"
            ):
                smoke_vast.load_config(args, {})
            config = smoke_vast.load_config(
                args, {"VAST_API_KEY": API_KEY}
            )
            self.assertEqual(config.api_key, API_KEY)
            self.assertNotIn(API_KEY, repr(config))

    def test_ssh_key_can_come_from_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = make_ssh_key(tmp)
            args = make_args(tmp, ssh_key=None)
            config = smoke_vast.load_config(args, {
                "VAST_API_KEY": API_KEY,
                "VAST_SSH_KEY": str(key),
            })
            self.assertEqual(config.ssh_key, key)
            self.assertEqual(config.public_key, PUBLIC_KEY)

    def test_a_missing_ssh_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(tmp, ssh_key=str(Path(tmp) / "missing"))
            with self.assertRaisesRegex(
                smoke_vast.ConfigError, "not found"
            ):
                smoke_vast.load_config(args, {"VAST_API_KEY": API_KEY})

    def test_image_with_a_digest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(
                tmp, image=f"ghcr.io/x/y@{DIGEST}"
            )
            with self.assertRaisesRegex(smoke_vast.ConfigError, "digest"):
                smoke_vast.load_config(args, {"VAST_API_KEY": API_KEY})

    def test_a_busy_http_port_is_rejected_before_vast(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
                args = make_args(tmp, http_port=port)
                client = FakeVast()
                with self.assertRaisesRegex(
                    smoke_vast.ConfigError, "not free"
                ):
                    smoke_vast.run_smoke(
                        args, {"VAST_API_KEY": API_KEY}, client
                    )
                self.assertEqual(client.create_calls, 0)

    def test_an_already_live_smoke_instance_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeVast(instances=[{
                "id": 9, "label": "h3-smoke",
                "actual_status": "running",
            }])
            code = smoke_vast.run_smoke(
                make_args(tmp), {"VAST_API_KEY": API_KEY}, client
            )
            self.assertNotEqual(code, 0)
            self.assertEqual(client.create_calls, 0)

    def test_missing_api_key_does_not_create_an_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeVast()
            with self.assertRaises(smoke_vast.ConfigError):
                smoke_vast.run_smoke(
                    make_args(tmp), {}, client
                )
            self.assertEqual(client.create_calls, 0)


class JobsConfigTest(unittest.TestCase):
    """--jobs is parsed and validated before any Vast.ai call."""

    def test_jobs_keep_their_order_and_accept_seed_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_jobs(tmp, [
                {"prompt": "first creative", "seed": 0},
                {"prompt": "second creative", "seed": 424242},
            ])
            config = make_config(tmp, jobs=str(path))
            self.assertEqual(
                [(job.index, job.prompt, job.seed) for job in config.jobs],
                [(1, "first creative", 0), (2, "second creative", 424242)],
            )
            self.assertEqual(len(smoke_vast.plan_jobs(config)), 2)
            self.assertTrue(smoke_vast.is_multi_job(config))

    def test_equal_prompt_and_seed_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_jobs(tmp, [{"prompt": "same", "seed": 7}] * 2)
            config = make_config(tmp, jobs=str(path))
            self.assertEqual(
                [job.seed for job in config.jobs], [7, 7]
            )
            self.assertEqual(
                [job.index for job in config.jobs], [1, 2]
            )

    def test_a_legacy_run_plans_one_preset_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            self.assertIsNone(config.jobs)
            self.assertFalse(smoke_vast.is_multi_job(config))
            planned = smoke_vast.plan_jobs(config)
            self.assertEqual(len(planned), 1)
            self.assertEqual(
                planned[0].prompt, smoke_vast.SCENARIO_PROMPTS["lite"]
            )
            self.assertEqual(planned[0].seed, smoke_vast.SMOKE_SEED)

    def test_bad_jobs_documents_are_rejected(self):
        cases = [
            ("missing", None, "cannot read the --jobs file"),
            ("broken", "{", "not JSON"),
            ("object", {"prompt": "p", "seed": 1}, "JSON array"),
            ("empty", [], "must not be empty"),
            ("scalar entry", [1], "not an object"),
            ("null entry", [None], "not an object"),
            ("no prompt", [{"seed": 1}], "non-empty prompt"),
            ("blank prompt", [{"prompt": "   ", "seed": 1}],
             "non-empty prompt"),
            ("numeric prompt", [{"prompt": 5, "seed": 1}],
             "non-empty prompt"),
            ("no seed", [{"prompt": "p"}], "integer seed"),
            ("string seed", [{"prompt": "p", "seed": "1"}], "integer seed"),
            ("float seed", [{"prompt": "p", "seed": 1.5}], "integer seed"),
            ("bool seed", [{"prompt": "p", "seed": True}], "integer seed"),
            ("null seed", [{"prompt": "p", "seed": None}], "integer seed"),
            ("negative seed", [{"prompt": "p", "seed": -1}], "negative seed"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for label, payload, message in cases:
                with self.subTest(case=label):
                    if payload is None:
                        path = Path(tmp) / "absent-jobs.json"
                    else:
                        path = write_jobs(tmp, payload)
                    with self.assertRaises(smoke_vast.ConfigError) as raised:
                        make_config(tmp, jobs=str(path))
                    self.assertIn(message, str(raised.exception))
                    self.assertNotIn(str(Path(tmp)), str(raised.exception))

    def test_a_bad_jobs_file_never_reaches_vast(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeVast()
            path = write_jobs(tmp, [])
            with self.assertRaises(smoke_vast.ConfigError):
                smoke_vast.run_smoke(
                    make_args(tmp, jobs=str(path)),
                    {"VAST_API_KEY": API_KEY}, client,
                )
            self.assertEqual(client.create_calls, 0)
            self.assertEqual(client.list_calls, 0)

    def test_an_empty_jobs_value_is_rejected_before_vast(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeVast()
            with self.assertRaisesRegex(
                smoke_vast.ConfigError, "cannot read the --jobs file"
            ):
                smoke_vast.run_smoke(
                    make_args(tmp, jobs=""),
                    {"VAST_API_KEY": API_KEY}, client,
                )
            self.assertEqual(client.create_calls, 0)
            self.assertEqual(client.list_calls, 0)


class ReferenceConfigTest(unittest.TestCase):
    """--reference is read once, full only, and never re-encoded locally."""

    def test_supported_images_are_read_byte_for_byte(self):
        for name in ("ref.png", "ref.jpg", "ref.jpeg", "ref.webp", "REF.PNG"):
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as tmp:
                    data = b"\x89PNG\r\n\x1a\n" + name.encode()
                    path = write_reference(tmp, name, data)
                    config = make_config(
                        tmp, scenario="full", reference=str(path)
                    )
                    self.assertEqual(config.reference_data, data)
                    self.assertEqual(
                        config.reference_suffix, Path(name).suffix.lower()
                    )
                    self.assertEqual(
                        config.reference_sha256,
                        hashlib.sha256(data).hexdigest(),
                    )
                    self.assertNotIn(str(path), repr(config))

    def test_lite_rejects_a_reference_before_reading_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                smoke_vast.ConfigError,
                "only allowed with --scenario full",
            ):
                make_config(
                    tmp, scenario="lite",
                    reference=str(Path(tmp) / "missing.png"),
                )

    def test_bad_reference_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "dir.png"
            directory.mkdir()
            cases = [
                (Path(tmp) / "missing.png", "does not exist"),
                (write_reference(tmp, "ref.gif"), "PNG, JPEG or WebP"),
                (write_reference(tmp, "noext", b"x"), "PNG, JPEG or WebP"),
                (write_reference(tmp, "empty.png", b""), "empty"),
                (directory, "directory"),
            ]
            for path, message in cases:
                with self.subTest(path=path.name):
                    with self.assertRaises(smoke_vast.ConfigError) as raised:
                        make_config(
                            tmp, scenario="full", reference=str(path)
                        )
                    self.assertIn(message, str(raised.exception))
                    self.assertNotIn(str(Path(tmp)), str(raised.exception))

    def test_an_empty_reference_value_never_falls_back_to_the_gradient(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = (
                ("full", "PNG, JPEG or WebP"),
                ("lite", "only allowed with --scenario full"),
            )
            for scenario, message in cases:
                with self.subTest(scenario=scenario):
                    client = FakeVast()
                    with self.assertRaisesRegex(
                        smoke_vast.ConfigError, message
                    ):
                        smoke_vast.run_smoke(
                            make_args(
                                tmp, scenario=scenario, reference=""
                            ),
                            {"VAST_API_KEY": API_KEY}, client,
                        )
                    self.assertEqual(client.create_calls, 0)
                    self.assertEqual(client.list_calls, 0)


class OfferTest(unittest.TestCase):
    """The market query carries the required filters and the cheapest win."""

    def test_query_has_the_required_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            query = smoke_vast.offers_query(config)
            self.assertEqual(query["gpu_ram"], {"gte": 80000})
            self.assertEqual(query["disk_space"], {"gte": 200})
            self.assertEqual(query["reliability"], {"gte": 0.95})
            self.assertEqual(query["rentable"], {"eq": True})
            self.assertEqual(query["rented"], {"eq": False})
            self.assertEqual(query["num_gpus"], {"eq": 1})
            self.assertEqual(query["order"], [["dph_total", "asc"]])
            self.assertNotIn("gpu_name", query)

    def test_selects_the_cheapest_offer(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp, offer_id=None)
            client = FakeVast(offers=[
                {"id": 1, "dph_total": 1.2, "gpu_name": "L40S"},
                {"id": 2, "dph_total": 0.7, "gpu_name": "RTX 4090"},
                {"id": 3, "dph_total": 1.0, "gpu_name": "A100"},
            ])
            offer_id, offer = smoke_vast.select_offer(client, config)
            self.assertEqual(offer_id, 2)
            self.assertEqual(offer["gpu_name"], "RTX 4090")
            self.assertEqual(client.last_query["order"],
                             [["dph_total", "asc"]])

    def test_gpu_names_filter_the_query_and_the_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(
                tmp, offer_id=None, gpu_names=["RTX 4090"]
            )
            client = FakeVast(offers=[
                {"id": 1, "dph_total": 0.5, "gpu_name": "L40S"},
                {"id": 2, "dph_total": 0.9, "gpu_name": "RTX 4090"},
            ])
            offer_id, _offer = smoke_vast.select_offer(client, config)
            self.assertEqual(offer_id, 2)
            self.assertEqual(client.last_query["gpu_name"],
                             {"in": ["RTX 4090"]})

    def test_an_explicit_offer_skips_the_market(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp, offer_id=65191428)
            client = FakeVast(offers=[])
            offer_id, offer = smoke_vast.select_offer(client, config)
            self.assertEqual((offer_id, offer), (65191428, None))
            self.assertIsNone(client.last_query)

    def test_an_empty_market_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp, offer_id=None)
            with self.assertRaisesRegex(
                smoke_vast.VastError, "no rentable offer"
            ):
                smoke_vast.select_offer(FakeVast(offers=[]), config)


class VastClientTest(unittest.TestCase):
    """The Vast client uses the documented endpoints and hides the key."""

    def test_list_instances_uses_v1_and_the_bearer_key(self):
        fake = FakeHttp([(200, b'{"instances": []}', {})])
        with mock.patch.object(smoke_vast, "http_request", fake):
            client = smoke_vast.VastClient(API_KEY)
            self.assertEqual(client.list_instances(), [])
        call = fake.calls[0]
        self.assertEqual(call["method"], "GET")
        self.assertEqual(
            call["url"],
            "https://console.vast.ai/api/v1/instances/",
        )
        self.assertEqual(
            call["headers"]["Authorization"], f"Bearer {API_KEY}"
        )

    def test_offer_search_posts_to_the_bundles_endpoint(self):
        fake = FakeHttp([(200, b'{"offers": []}', {})])
        with mock.patch.object(smoke_vast, "http_request", fake):
            client = smoke_vast.VastClient(API_KEY)
            self.assertEqual(client.offers({"limit": 1}), [])
        call = fake.calls[0]
        self.assertEqual(call["method"], "POST")
        self.assertEqual(
            call["url"], "https://console.vast.ai/api/v0/bundles"
        )
        self.assertEqual(json.loads(call["data"]), {"limit": 1})

    def test_create_returns_new_contract_and_delete_sends_the_id(self):
        fake = FakeHttp([
            (200, b'{"success": true, "new_contract": 77}', {}),
            (200, b"", {}),
        ])
        with mock.patch.object(smoke_vast, "http_request", fake):
            client = smoke_vast.VastClient(API_KEY)
            self.assertEqual(client.create(123, {"disk": 200}), 77)
            client.delete(77)
        create_call, delete_call = fake.calls
        self.assertEqual(create_call["method"], "PUT")
        self.assertEqual(
            create_call["url"],
            "https://console.vast.ai/api/v0/asks/123/",
        )
        self.assertEqual(delete_call["method"], "DELETE")
        self.assertEqual(
            delete_call["url"],
            "https://console.vast.ai/api/v0/instances/77/",
        )
        self.assertEqual(json.loads(delete_call["data"]), {"id": 77})

    def test_an_error_body_never_leaks_the_key(self):
        body = f"denied for {API_KEY}".encode()
        fake = FakeHttp([
            smoke_vast.HttpError(401, "https://console.vast.ai/x", body),
        ])
        with mock.patch.object(smoke_vast, "http_request", fake):
            client = smoke_vast.VastClient(API_KEY)
            with self.assertRaises(smoke_vast.VastError) as raised:
                client.list_instances()
        self.assertNotIn(API_KEY, str(raised.exception))
        self.assertIn("[redacted]", str(raised.exception))


class PromptTest(unittest.TestCase):
    """HTTP errors and missing SaveVideo records leave artifacts on disk."""

    def test_prompt_posts_the_graph_and_a_unique_client_id(self):
        graph = {"1": {"class_type": "UNETLoader", "inputs": {}}}
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeHttp([
                (200, b'{"prompt_id": "pid-1"}', {}),
            ])
            with mock.patch.object(smoke_vast, "http_request", fake):
                prompt_id = smoke_vast.submit_prompt(
                    "http://127.0.0.1:18188", graph, tmp
                )
            self.assertEqual(prompt_id, "pid-1")
            call = fake.calls[0]
            self.assertEqual(call["method"], "POST")
            self.assertTrue(call["url"].endswith("/prompt"))
            body = json.loads(call["data"])
            self.assertEqual(body["prompt"], graph)
            self.assertEqual(len(body["client_id"]), 32)
            self.assertNotEqual(body["client_id"], "pid-1")

    def test_prompt_http_error_saves_the_body_and_node_errors(self):
        body = b'{"error": "bad graph", "node_errors": {"6": "missing"}}'
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeHttp([
                smoke_vast.HttpError(400, "http://x/prompt", body),
            ])
            with mock.patch.object(smoke_vast, "http_request", fake):
                with self.assertRaisesRegex(
                    smoke_vast.SmokeError, "bad graph"
                ):
                    smoke_vast.submit_prompt("http://x", {}, tmp)
            saved = json.loads(
                (Path(tmp) / "prompt_error.json").read_text()
            )
            self.assertEqual(saved["status"], 400)
            self.assertEqual(saved["node_errors"], {"6": "missing"})
            self.assertIn("bad graph", saved["body"])

    def test_prompt_node_errors_on_a_200_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeHttp([
                (200, b'{"prompt_id": "p", "node_errors": {"6": "x"}}', {}),
            ])
            with mock.patch.object(smoke_vast, "http_request", fake):
                with self.assertRaisesRegex(
                    smoke_vast.SmokeError, "rejected the graph"
                ):
                    smoke_vast.submit_prompt("http://x", {}, tmp)
            self.assertTrue((Path(tmp) / "prompt_error.json").is_file())

    def test_history_error_saves_status_messages_and_queue(self):
        entry = {
            "77": {
                "status": {
                    "status_str": "error",
                    "messages": [["execution_error", {"message": "boom"}]],
                },
                "outputs": {},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeHttp([
                (200, json.dumps(entry).encode(), {}),
                (200, b'{"queue_running": [], "queue_pending": []}', {}),
            ])
            with mock.patch.object(smoke_vast, "http_request", fake):
                with self.assertRaisesRegex(
                    smoke_vast.SmokeError, "execution error"
                ):
                    smoke_vast.wait_for_history(
                        "http://x", "77", smoke_vast._now() + 60, tmp
                    )
            saved = json.loads(
                (Path(tmp) / "history_error.json").read_text()
            )
            self.assertEqual(saved["status"]["status_str"], "error")
            self.assertEqual(saved["messages"][0][0], "execution_error")
            self.assertEqual(saved["queue"]["queue_running"], [])

    def test_missing_save_video_record_saves_the_history(self):
        entry = {"outputs": {"15": {"text": ["no video here"]}}}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                smoke_vast.SmokeError, "filename/subfolder/type"
            ):
                smoke_vast.find_video_output(entry, "15", tmp)
            saved = json.loads((Path(tmp) / "history.json").read_text())
            self.assertEqual(saved, entry)

    def test_video_record_is_found_under_images_or_videos(self):
        record = {
            "filename": "MiniMax_00001_.mp4",
            "subfolder": "video",
            "type": "output",
        }
        for key in ("gifs", "images", "videos"):
            with self.subTest(key=key):
                entry = {"outputs": {"15": {key: [record]}}}
                with tempfile.TemporaryDirectory() as tmp:
                    found = smoke_vast.find_video_output(entry, "15", tmp)
                self.assertEqual(found, record)

    def test_download_uses_the_record_query_and_rejects_bad_bodies(self):
        record = {
            "filename": "clip one.mp4",
            "subfolder": "video",
            "type": "output",
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeHttp([(200, MP4, {})])
            with mock.patch.object(smoke_vast, "http_request", fake):
                data = smoke_vast.download_video("http://x", record)
            self.assertEqual(data, MP4)
            query = fake.calls[0]["url"].split("?", 1)[1]
            parsed = dict(
                part.split("=", 1) for part in query.split("&")
            )
            self.assertEqual(parsed["subfolder"], "video")
            self.assertEqual(parsed["type"], "output")
            self.assertIn("clip", parsed["filename"])
            for body in (b"", b"<html>not a video</html>"):
                fake = FakeHttp([(200, body, {})])
                with mock.patch.object(smoke_vast, "http_request", fake):
                    with self.assertRaises(smoke_vast.SmokeError):
                        smoke_vast.download_video("http://x", record)

    def test_upload_image_is_multipart_and_returns_the_comfy_path(self):
        png = b"\x89PNG\r\n\x1a\nfake"
        fake = FakeHttp([
            (200, b'{"name": "h3_smoke_ref.png", "subfolder": "input"}', {}),
        ])
        with mock.patch.object(smoke_vast, "http_request", fake):
            name = smoke_vast.upload_reference("http://x", png)
        self.assertEqual(name, "input/h3_smoke_ref.png")
        call = fake.calls[0]
        self.assertTrue(
            call["headers"]["Content-Type"].startswith(
                "multipart/form-data; boundary="
            )
        )
        self.assertIn(b'name="image"', call["data"])
        self.assertIn(b'filename="h3_smoke_ref.png"', call["data"])
        self.assertIn(b"Content-Type: image/png", call["data"])
        self.assertIn(png, call["data"])

    def test_upload_image_uses_the_reference_content_type(self):
        fake = FakeHttp([
            (200, b'{"name": "ref.webp", "subfolder": ""}', {}),
        ])
        with mock.patch.object(smoke_vast, "http_request", fake):
            name = smoke_vast.upload_reference(
                "http://x", b"webp-bytes", filename="ref.webp",
                content_type="image/webp",
            )
        self.assertEqual(name, "ref.webp")
        self.assertIn(b"Content-Type: image/webp", fake.calls[0]["data"])
        self.assertIn(b'filename="ref.webp"', fake.calls[0]["data"])


class ArtifactTest(unittest.TestCase):
    """The native file and its SHA-256 are computed from downloaded bytes."""

    def test_save_video_writes_the_bytes_and_hashes_them_locally(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, sha256 = smoke_vast.save_video(tmp, MP4, "lite")
            self.assertEqual(path.read_bytes(), MP4)
            self.assertEqual(
                sha256, hashlib.sha256(MP4).hexdigest()
            )
            self.assertFalse(path.read_bytes() == b"")


class GenerateTest(unittest.TestCase):
    """The HTTP generation path wires the uploaded reference into the graph."""

    def test_full_generation_uploads_the_png_and_downloads_the_video(self):
        sha = hashlib.sha256(MP4).hexdigest()
        history = {
            "pid-1": {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {"15": {"images": [{
                    "filename": "MiniMax_00001_.mp4",
                    "subfolder": "video",
                    "type": "output",
                }]}},
            },
        }
        responses = [
            (200, b'{"name": "h3_smoke_ref.png", "subfolder": ""}', {}),
            (200, b'{"prompt_id": "pid-1"}', {}),
            (200, json.dumps(history).encode(), {}),
            (200, MP4, {}),
        ]
        fake = FakeHttp(responses)
        decode = subprocess.CompletedProcess(
            args=[], returncode=0,
            stdout=json.dumps({
                "decoded_frames": 124, "has_audio": True, "sha256": sha,
            }).encode(),
            stderr=b"",
        )
        ssh = mock.Mock(return_value=decode)
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp, scenario="full", offer_id=None)
            with mock.patch.object(smoke_vast, "http_request", fake), \
                    mock.patch.object(smoke_vast, "run_ssh", ssh):
                generations = smoke_vast.generate_video(
                    config, "http://127.0.0.1:18188", dict(INSTANCE),
                    smoke_vast._now() + 60,
                )
            self.assertEqual(len(generations), 1)
            generation = generations[0]
            reference = Path(tmp) / "out" / "reference.png"
            self.assertTrue(reference.is_file())
            graph = json.loads(
                (Path(tmp) / "out" / "graph.json").read_text()
            )
            self.assertEqual(graph["16"]["inputs"]["image"],
                             "h3_smoke_ref.png")
            self.assertEqual(generation.prompt_id, "pid-1")
            self.assertEqual(generation.prompt,
                             smoke_vast.SCENARIO_PROMPTS["full"])
            self.assertEqual(generation.seed, smoke_vast.SMOKE_SEED)
            self.assertEqual(generation.file, "native_full.mp4")
            self.assertEqual(generation.decoded_frames, 124)
            self.assertTrue(generation.has_audio)
            self.assertEqual(generation.sha256, sha)
            self.assertEqual(generation.size, len(MP4))
            prompt_call = [
                call for call in fake.calls
                if call["url"].endswith("/prompt")
            ][0]
            submitted = json.loads(prompt_call["data"])["prompt"]
            self.assertEqual(submitted["16"]["inputs"]["image"],
                             "h3_smoke_ref.png")
            self.assertEqual(submitted["14"]["inputs"]["audio"], ["13", 0])
            self.assertTrue(
                (Path(tmp) / "out" / "native_full.mp4").is_file()
            )


def history_entry(prompt_id, filename):
    """Return one completed history document for a prompt id."""
    return {
        prompt_id: {
            "status": {"completed": True, "status_str": "success"},
            "outputs": {"15": {"images": [{
                "filename": filename,
                "subfolder": "video",
                "type": "output",
            }]}},
        },
    }


def decode_result(video, has_audio, frames=124):
    """Return a completed remote PyAV decode for one MP4."""
    return subprocess.CompletedProcess(
        args=[], returncode=0,
        stdout=json.dumps({
            "decoded_frames": frames,
            "has_audio": has_audio,
            "sha256": hashlib.sha256(video).hexdigest(),
        }).encode(),
        stderr=b"",
    )


class MultiJobGenerateTest(unittest.TestCase):
    """Job artefacts, the shared reference and per-job verification."""

    def _run(self, tmp, scenario, jobs, videos, audios, reference=None,
             upload_name=None, frames=None):
        path = write_jobs(tmp, jobs)
        overrides = {"scenario": scenario, "jobs": str(path)}
        if reference is not None:
            overrides["reference"] = str(reference)
        config = make_config(tmp, **overrides)
        upload_name = upload_name or "h3_smoke_ref_run.png"
        responses = []
        if scenario == "full":
            responses.append((
                200,
                json.dumps({"name": upload_name, "subfolder": ""}).encode(),
                {},
            ))
        for index, video in enumerate(videos, start=1):
            prompt_id = f"pid-{index}"
            responses.extend([
                (200, json.dumps({"prompt_id": prompt_id}).encode(), {}),
                (200, json.dumps(history_entry(
                    prompt_id, f"MiniMax_{index:05d}_.mp4"
                )).encode(), {}),
                (200, video, {}),
            ])
        fake = FakeHttp(responses)
        counts = frames or [124] * len(videos)
        ssh = mock.Mock(side_effect=[
            decode_result(video, audio, count)
            for video, audio, count in zip(videos, audios, counts)
        ])
        with mock.patch.object(smoke_vast, "http_request", fake), \
                mock.patch.object(smoke_vast, "run_ssh", ssh):
            generations = smoke_vast.generate_video(
                config, "http://127.0.0.1:18188", dict(INSTANCE),
                smoke_vast._now() + 600,
            )
        return generations, fake, ssh, Path(tmp) / "out", config

    def test_two_lite_jobs_keep_their_own_graph_mp4_and_prefix(self):
        jobs = [
            {"prompt": "first creative", "seed": 0},
            {"prompt": "second creative", "seed": 424242},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            generations, fake, ssh, out, _config = self._run(
                tmp, "lite", jobs, [MP4, MP4_B], [False, False]
            )
            self.assertEqual(len(generations), 2)
            first, second = generations
            self.assertEqual(
                (first.prompt, first.seed), ("first creative", 0)
            )
            self.assertEqual(
                (second.prompt, second.seed), ("second creative", 424242)
            )
            self.assertEqual(first.file, "native_lite_01.mp4")
            self.assertEqual(second.file, "native_lite_02.mp4")
            self.assertEqual(
                (out / "native_lite_01.mp4").read_bytes(), MP4
            )
            self.assertEqual(
                (out / "native_lite_02.mp4").read_bytes(), MP4_B
            )
            self.assertEqual(
                first.sha256, hashlib.sha256(MP4).hexdigest()
            )
            self.assertEqual(
                second.sha256, hashlib.sha256(MP4_B).hexdigest()
            )
            self.assertEqual((first.size, second.size),
                             (len(MP4), len(MP4_B)))
            self.assertFalse((out / "native_lite.mp4").exists())
            self.assertFalse((out / "graph.json").exists())
            graphs = [
                json.loads((out / f"graph_0{index}.json").read_text())
                for index in (1, 2)
            ]
            self.assertEqual(
                graphs[0]["6"]["inputs"]["prompt"], "first creative"
            )
            self.assertEqual(
                graphs[1]["6"]["inputs"]["prompt"], "second creative"
            )
            self.assertEqual(graphs[0]["10"]["inputs"]["noise_seed"], 0)
            self.assertEqual(
                graphs[1]["10"]["inputs"]["noise_seed"], 424242
            )
            prefix_1 = graphs[0]["15"]["inputs"]["filename_prefix"]
            prefix_2 = graphs[1]["15"]["inputs"]["filename_prefix"]
            self.assertNotEqual(prefix_1, prefix_2)
            self.assertEqual(prefix_1, first.filename_prefix)
            self.assertEqual(
                prefix_1.rsplit("_", 1)[0], prefix_2.rsplit("_", 1)[0]
            )
            self.assertTrue(prefix_1.endswith("_01"))
            self.assertTrue(prefix_2.endswith("_02"))
            for graph in graphs:
                create = next(
                    node for node in graph.values()
                    if node["class_type"] == "CreateVideo"
                )
                self.assertNotIn("audio", create["inputs"])
                self.assertEqual(
                    graph["6"]["inputs"]["width"], 544
                )
                self.assertEqual(
                    graph["6"]["inputs"]["length"], 124
                )
                self.assertNotIn(
                    "VAEDecodeAudio",
                    [node["class_type"] for node in graph.values()],
                )
            views = [
                urllib.parse.unquote(call["url"])
                for call in fake.calls if "/view?" in call["url"]
            ]
            self.assertEqual(len(views), 2)
            self.assertIn("MiniMax_00001_.mp4", views[0])
            self.assertIn("MiniMax_00002_.mp4", views[1])
            self.assertEqual(
                [call.kwargs["stdin"] for call in ssh.call_args_list],
                [MP4, MP4_B],
            )

    def test_two_full_jobs_share_one_uploaded_reference(self):
        reference_data = b"\x89PNG\r\n\x1a\nreal-reference"
        with tempfile.TemporaryDirectory() as tmp:
            reference = write_reference(tmp, "woman.jpg", reference_data)
            jobs = [
                {"prompt": "in <Picture 1> on a balcony", "seed": 3},
                {"prompt": "in <Picture 1> in a kitchen", "seed": 4},
            ]
            generations, fake, ssh, out, config = self._run(
                tmp, "full", jobs, [MP4, MP4_B], [True, True],
                reference=reference,
                upload_name="h3_smoke_ref_0123456789.jpg",
            )
            uploads = [
                call for call in fake.calls
                if call["url"].endswith("/upload/image")
            ]
            self.assertEqual(len(uploads), 1)
            self.assertIn(reference_data, uploads[0]["data"])
            self.assertIn(b"Content-Type: image/jpeg", uploads[0]["data"])
            self.assertRegex(
                uploads[0]["data"],
                rb'filename="h3_smoke_ref_[0-9a-f]{10}\.jpg"',
            )
            graphs = [
                json.loads((out / f"graph_0{index}.json").read_text())
                for index in (1, 2)
            ]
            for graph in graphs:
                self.assertEqual(
                    graph["16"]["inputs"]["image"],
                    "h3_smoke_ref_0123456789.jpg",
                )
                self.assertEqual(
                    graph["6"]["inputs"]["ref_images.ref_image_0"],
                    ["16", 0],
                )
                self.assertEqual(graph["14"]["inputs"]["audio"], ["13", 0])
                self.assertEqual(
                    graph["4"]["inputs"]["vae_name"],
                    "minimax_h3_audio_vae_fp32.safetensors",
                )
            self.assertNotEqual(
                graphs[0]["6"]["inputs"]["prompt"],
                graphs[1]["6"]["inputs"]["prompt"],
            )
            self.assertTrue(all(item.has_audio for item in generations))
            self.assertEqual(
                config.reference_sha256,
                hashlib.sha256(reference_data).hexdigest(),
            )
            for index in (1, 2):
                text = (out / f"graph_0{index}.json").read_text()
                self.assertNotIn(str(reference), text)
            self.assertFalse((out / "reference.png").exists())
            self.assertEqual(len(ssh.call_args_list), 2)

    def test_identical_jobs_still_get_unique_artifacts(self):
        jobs = [
            {"prompt": "same prompt", "seed": 7},
            {"prompt": "same prompt", "seed": 7},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            generations, _fake, _ssh, out, _config = self._run(
                tmp, "lite", jobs, [MP4, MP4_B], [False, False]
            )
            self.assertNotEqual(
                generations[0].filename_prefix,
                generations[1].filename_prefix,
            )
            self.assertNotEqual(
                generations[0].file, generations[1].file
            )
            self.assertNotEqual(
                generations[0].prompt_id, generations[1].prompt_id
            )
            self.assertTrue((out / "graph_01.json").is_file())
            self.assertTrue((out / "graph_02.json").is_file())
            self.assertTrue((out / "native_lite_01.mp4").is_file())
            self.assertTrue((out / "native_lite_02.mp4").is_file())

    def test_a_second_job_must_pass_its_own_decode_and_audio_check(self):
        jobs = [
            {"prompt": "one", "seed": 1},
            {"prompt": "two", "seed": 2},
        ]
        cases = [
            ([False, True], None, "has_audio=True"),
            ([False, False], [124, 123], "decoded 123 frames"),
        ]
        for audios, frames, message in cases:
            with self.subTest(message=message):
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaisesRegex(
                        smoke_vast.SmokeError, message
                    ):
                        self._run(
                            tmp, "lite", jobs, [MP4, MP4_B], audios,
                            frames=frames,
                        )
                    out = Path(tmp) / "out"
                    self.assertEqual(
                        (out / "native_lite_01.mp4").read_bytes(), MP4
                    )
                    self.assertFalse((out / "manifest.json").exists())


class ManifestTest(unittest.TestCase):
    """The manifest records jobs in order and never a local path."""

    def _multi_config(self, tmp, **overrides):
        path = write_jobs(tmp, [
            {"prompt": "one", "seed": 1},
            {"prompt": "two", "seed": 2},
        ])
        return make_config(tmp, jobs=str(path), **overrides)

    def _pair(self):
        return [
            make_generation(
                prompt="one", seed=1, prompt_id="pid-1",
                filename_prefix="video/h3_smoke_full_run_01",
                file="native_full_01.mp4", has_audio=True,
                sha256="a" * 64, size=111,
            ),
            make_generation(
                prompt="two", seed=2, prompt_id="pid-2",
                filename_prefix="video/h3_smoke_full_run_02",
                file="native_full_02.mp4", has_audio=True,
                sha256="b" * 64, size=222,
            ),
        ]

    def test_multi_job_manifest_lists_each_job_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = write_reference(tmp)
            config = self._multi_config(
                tmp, scenario="full", reference=str(reference)
            )
            manifest = smoke_vast.render_manifest(
                config, self._pair(), 5, 77, 1.5, 9.25
            )
            self.assertEqual(
                set(manifest), JOB_MANIFEST_KEYS | {"reference_sha256"}
            )
            self.assertEqual(manifest["scenario"], "full")
            self.assertEqual(manifest["image"], smoke_vast.DEFAULT_IMAGE)
            self.assertEqual(manifest["digest"], DIGEST)
            self.assertEqual(manifest["offer_id"], 5)
            self.assertEqual(manifest["instance_id"], 77)
            self.assertEqual(manifest["boot_s"], 1.5)
            self.assertEqual(manifest["wall_s"], 9.25)
            self.assertEqual(set(manifest["jobs"][0]), JOB_KEYS)
            self.assertEqual(
                [job["prompt"] for job in manifest["jobs"]],
                ["one", "two"],
            )
            self.assertEqual(
                [job["seed"] for job in manifest["jobs"]], [1, 2]
            )
            self.assertEqual(
                [job["prompt_id"] for job in manifest["jobs"]],
                ["pid-1", "pid-2"],
            )
            self.assertEqual(
                [job["file"] for job in manifest["jobs"]],
                ["native_full_01.mp4", "native_full_02.mp4"],
            )
            self.assertEqual(
                [job["sha256"] for job in manifest["jobs"]],
                ["a" * 64, "b" * 64],
            )
            self.assertEqual(
                [job["bytes"] for job in manifest["jobs"]], [111, 222]
            )
            self.assertEqual(
                manifest["reference_sha256"],
                hashlib.sha256(reference.read_bytes()).hexdigest(),
            )
            text = json.dumps(manifest)
            self.assertNotIn(str(reference), text)
            self.assertNotIn(str(Path(tmp)), text)

    def test_the_reference_key_is_absent_without_a_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._multi_config(tmp, scenario="lite")
            manifest = smoke_vast.render_manifest(
                config, self._pair(), 5, 77, 1.0, 2.0
            )
            self.assertEqual(set(manifest), JOB_MANIFEST_KEYS)
            self.assertNotIn("reference_sha256", manifest)

    def test_a_legacy_run_keeps_the_flat_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            generation = make_generation()
            manifest = smoke_vast.render_manifest(
                config, [generation], 5, 77, 2.0, 20.0
            )
            self.assertEqual(set(manifest), MANIFEST_KEYS)
            self.assertEqual(manifest["prompt"], config.prompt)
            self.assertEqual(manifest["seed"], config.seed)
            self.assertEqual(manifest["prompt_id"], generation.prompt_id)
            self.assertEqual(manifest["decoded_frames"], 124)
            self.assertEqual(manifest["bytes"], generation.size)
            self.assertNotIn("jobs", manifest)

    def test_a_result_count_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._multi_config(tmp)
            with self.assertRaisesRegex(smoke_vast.SmokeError, "for 2 job"):
                smoke_vast.render_manifest(
                    config, [make_generation()], 5, 77, 1.0, 2.0
                )


class RemoteDecodeTest(unittest.TestCase):
    """The full decode runs through PyAV on the instance, never locally."""

    def _decode(self, payload, expected_audio=False, returncode=0,
                stderr=b""):
        result = subprocess.CompletedProcess(
            args=[], returncode=returncode,
            stdout=json.dumps(payload).encode() if payload is not None
            else b"",
            stderr=stderr,
        )
        fake = mock.Mock(return_value=result)
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            with mock.patch.object(smoke_vast, "run_ssh", fake):
                value = smoke_vast.decode_remote(
                    config, INSTANCE, b"video-bytes", expected_audio
                )
        return value, fake

    def test_full_pyav_decode_returns_frames_and_audio(self):
        sha = hashlib.sha256(b"video-bytes").hexdigest()
        value, fake = self._decode(
            {"decoded_frames": 124, "has_audio": True, "sha256": sha},
            expected_audio=True,
        )
        self.assertEqual(value["decoded_frames"], 124)
        self.assertTrue(value["has_audio"])
        self.assertEqual(value["sha256"], sha)
        call = fake.call_args
        self.assertEqual(call.kwargs["stdin"], b"video-bytes")
        command = call.args[2]
        self.assertIn("/opt/conda/bin/python3", command)
        for forbidden in ("pip", "uv ", "curl", "boot.sh", "scp"):
            self.assertNotIn(forbidden, command)

    def test_wrong_frame_count_is_rejected(self):
        with self.assertRaisesRegex(
            smoke_vast.SmokeError, "decoded 123 frames"
        ):
            self._decode({"decoded_frames": 123, "has_audio": False})

    def test_wrong_audio_presence_is_rejected(self):
        with self.assertRaisesRegex(
            smoke_vast.SmokeError, "has_audio=True"
        ):
            self._decode({"decoded_frames": 124, "has_audio": True})

    def test_a_remote_sha_mismatch_is_rejected(self):
        with self.assertRaisesRegex(
            smoke_vast.SmokeError, "differs from the downloaded"
        ):
            self._decode({
                "decoded_frames": 124, "has_audio": False,
                "sha256": "b" * 64,
            })

    def test_a_failed_remote_decode_is_rejected(self):
        with self.assertRaisesRegex(
            smoke_vast.SmokeError, "exit 3"
        ):
            self._decode(
                None, returncode=3, stderr=b"no PyAV module"
            )


class CleanupTest(unittest.TestCase):
    """The instance is deleted and its absence is confirmed."""

    def test_retries_a_delete_and_confirms_absence(self):
        client = FakeVast(instances=[dict(INSTANCE)], fail_delete=2)
        with mock.patch.object(smoke_vast, "_sleep"):
            smoke_vast.destroy_instance(client, 77)
        self.assertEqual(client.delete_calls, 3)
        self.assertEqual(client.deleted, [77])
        self.assertEqual(client.instances, [])

    def test_a_404_delete_is_confirmed_by_the_listing(self):
        class GoneVast(FakeVast):
            def delete(self, instance_id):
                self.delete_calls += 1
                raise smoke_vast.VastError("gone", status=404)

        client = GoneVast(instances=[])
        smoke_vast.destroy_instance(client, 77)
        self.assertEqual(client.delete_calls, 1)

    def test_six_attempts_then_failure_with_the_instance_id(self):
        client = FakeVast(instances=[dict(INSTANCE)], sticky=True)
        with mock.patch.object(smoke_vast, "_sleep"):
            with self.assertRaisesRegex(smoke_vast.SmokeError, "77"):
                smoke_vast.destroy_instance(client, 77)
        self.assertEqual(client.delete_calls, smoke_vast.DELETE_ATTEMPTS)

    def test_a_sticky_instance_writes_cleanup_json_and_fails_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(tmp)
            client = FakeVast(
                offers=[{"id": 5, "dph_total": 0.5,
                         "gpu_name": "RTX 4090"}],
                sticky=True,
            )
            generation = make_generation(
                prompt_id="pid", has_audio=False, sha256="c" * 64, size=123,
            )
            tunnel = FakeTunnel()
            stderr = io.StringIO()
            patches = success_patches([generation], tunnel)
            with mock.patch.multiple(smoke_vast, **patches), \
                    mock.patch.object(smoke_vast, "_sleep"), \
                    redirect_stderr(stderr):
                code = smoke_vast.run_smoke(
                    args, {"VAST_API_KEY": API_KEY}, client
                )
            self.assertEqual(code, 1)
            self.assertEqual(client.delete_calls,
                             smoke_vast.DELETE_ATTEMPTS)
            cleanup = json.loads(
                (Path(tmp) / "out" / "cleanup.json").read_text()
            )
            self.assertEqual(cleanup["instance_id"], 77)
            self.assertIn("77", stderr.getvalue())
            self.assertNotIn(API_KEY, stderr.getvalue())


class LifecycleTest(unittest.TestCase):
    """Success, every failure stage and the manifest contract."""

    def _run_success(self, tmp, scenario="lite", **overrides):
        args = make_args(tmp, scenario=scenario, offer_id=None, **overrides)
        client = FakeVast(
            offers=[{"id": 5, "dph_total": 0.5, "gpu_name": "RTX 4090"}]
        )
        generation = make_generation(
            prompt_id="pid-1", has_audio=scenario == "full",
            sha256="d" * 64, size=4321,
        )
        tunnel = FakeTunnel()
        out = Path(tmp) / "out"

        def wait_instance(*_args, **_kwargs):
            saved = json.loads((out / "instance.json").read_text())
            self.assertEqual(saved["instance_id"], 77)
            return dict(INSTANCE)

        patches = success_patches([generation], tunnel)
        patches["wait_for_instance"] = mock.Mock(side_effect=wait_instance)
        with mock.patch.multiple(smoke_vast, **patches):
            code = smoke_vast.run_smoke(
                args, {"VAST_API_KEY": API_KEY}, client
            )
        return code, client, generation, tunnel, out

    def test_success_writes_manifest_and_destroys_the_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, client, generation, tunnel, out = self._run_success(tmp)
            self.assertEqual(code, 0)
            self.assertTrue(tunnel.stopped)
            self.assertEqual(client.deleted, [77])
            self.assertEqual(client.instances, [])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(set(manifest), MANIFEST_KEYS)
            self.assertEqual(manifest["image"],
                             smoke_vast.DEFAULT_IMAGE)
            self.assertEqual(manifest["digest"], DIGEST)
            self.assertEqual(manifest["scenario"], "lite")
            self.assertEqual(manifest["prompt"],
                             smoke_vast.SCENARIO_PROMPTS["lite"])
            self.assertEqual(manifest["seed"], smoke_vast.SMOKE_SEED)
            self.assertEqual(manifest["prompt_id"], "pid-1")
            self.assertEqual(manifest["offer_id"], 5)
            self.assertEqual(manifest["instance_id"], 77)
            self.assertEqual(manifest["decoded_frames"], 124)
            self.assertFalse(manifest["has_audio"])
            self.assertEqual(manifest["sha256"], "d" * 64)
            self.assertEqual(manifest["bytes"], 4321)
            self.assertGreaterEqual(manifest["boot_s"], 0)
            self.assertGreaterEqual(manifest["wall_s"], 0)
            self.assertNotIn(API_KEY, (out / "manifest.json").read_text())
            self.assertEqual(
                client.last_create_payload["onstart"],
                "bash /opt/h3/boot.sh onstart",
            )
            self.assertEqual(client.last_create_payload["image"],
                             f"{smoke_vast.DEFAULT_IMAGE}@{DIGEST}")
            self.assertEqual(client.last_create_payload["disk"], 200)
            self.assertEqual(client.last_create_payload["runtype"],
                             "ssh_direct")
            self.assertEqual(client.last_create_payload["target_state"],
                             "running")
            self.assertEqual(
                client.last_create_payload["env"]["SSH_PUBLIC_KEY"],
                PUBLIC_KEY,
            )
            self.assertEqual(client.last_create_payload["label"],
                             "h3-smoke")

    def test_full_success_records_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _client, _generation, _tunnel, out = \
                self._run_success(tmp, scenario="full")
            self.assertEqual(code, 0)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["scenario"], "full")
            self.assertTrue(manifest["has_audio"])

    def test_every_failure_stage_still_destroys_the_instance(self):
        stages = {
            "instance": "wait_for_instance",
            "ssh": "wait_for_ssh",
            "comfy": "wait_for_comfy",
            "generate": "generate_video",
        }
        for stage, function in stages.items():
            with self.subTest(stage=stage):
                with tempfile.TemporaryDirectory() as tmp:
                    args = make_args(tmp)
                    client = FakeVast(
                        offers=[{"id": 5, "dph_total": 0.5,
                                 "gpu_name": "RTX 4090"}]
                    )
                    tunnel = FakeTunnel()
                    patches = success_patches(
                        [make_generation(
                            prompt_id="pid", sha256="e" * 64, size=1,
                        )],
                        tunnel,
                    )
                    patches[function] = mock.Mock(
                        side_effect=smoke_vast.SmokeError("boom")
                    )
                    with mock.patch.multiple(smoke_vast, **patches):
                        code = smoke_vast.run_smoke(
                            args, {"VAST_API_KEY": API_KEY}, client
                        )
                    self.assertEqual(code, 1)
                    self.assertEqual(client.deleted, [77])
                    if stage in ("comfy", "generate"):
                        self.assertTrue(tunnel.stopped)
                    failure = json.loads(
                        (Path(tmp) / "out" / "failure.json").read_text()
                    )
                    self.assertEqual(failure["stage"], stage)
                    self.assertEqual(failure["instance_id"], 77)

    def test_an_interrupt_still_destroys_the_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(tmp)
            client = FakeVast(
                offers=[{"id": 5, "dph_total": 0.5,
                         "gpu_name": "RTX 4090"}]
            )
            patches = success_patches(
                [make_generation(prompt_id="pid", sha256="e" * 64, size=1)],
                FakeTunnel(),
            )
            patches["generate_video"] = mock.Mock(
                side_effect=KeyboardInterrupt()
            )
            with mock.patch.multiple(smoke_vast, **patches):
                code = smoke_vast.run_smoke(
                    args, {"VAST_API_KEY": API_KEY}, client
                )
            self.assertEqual(code, 130)
            self.assertEqual(client.deleted, [77])

    def test_failure_json_redacts_the_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(tmp)
            client = FakeVast(
                offers=[{"id": 5, "dph_total": 0.5,
                         "gpu_name": "RTX 4090"}]
            )
            patches = success_patches(
                [make_generation(prompt_id="pid", sha256="e" * 64, size=1)],
                FakeTunnel(),
            )
            patches["generate_video"] = mock.Mock(
                side_effect=smoke_vast.SmokeError(f"auth {API_KEY} failed")
            )
            stderr = io.StringIO()
            with mock.patch.multiple(smoke_vast, **patches), \
                    redirect_stderr(stderr):
                smoke_vast.run_smoke(
                    args, {"VAST_API_KEY": API_KEY}, client
                )
            text = (Path(tmp) / "out" / "failure.json").read_text()
            self.assertNotIn(API_KEY, text)
            self.assertIn("[redacted]", text)
            self.assertNotIn(API_KEY, stderr.getvalue())

    def test_a_failed_cleanup_is_visible_and_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(tmp)
            client = FakeVast(
                offers=[{"id": 5, "dph_total": 0.5,
                         "gpu_name": "RTX 4090"}],
                sticky=True,
            )
            stderr = io.StringIO()
            patches = success_patches(
                [make_generation(prompt_id="pid", sha256="e" * 64, size=1)],
                FakeTunnel(),
            )
            with mock.patch.multiple(smoke_vast, **patches), \
                    mock.patch.object(smoke_vast, "_sleep"), \
                    redirect_stderr(stderr):
                code = smoke_vast.run_smoke(
                    args, {"VAST_API_KEY": API_KEY}, client
                )
            self.assertEqual(code, 1)
            self.assertIn("instance 77", stderr.getvalue())
            self.assertNotIn(API_KEY, stderr.getvalue())


class MultiJobLifecycleTest(unittest.TestCase):
    """Two jobs are one instance, one tunnel, one boot and one cleanup."""

    def test_two_jobs_share_one_instance_tunnel_and_boot(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = write_reference(tmp)
            jobs = write_jobs(tmp, [
                {"prompt": "balcony", "seed": 3},
                {"prompt": "kitchen", "seed": 4},
            ])
            args = make_args(
                tmp, scenario="full", offer_id=None,
                jobs=str(jobs), reference=str(reference),
            )
            client = FakeVast(
                offers=[{"id": 5, "dph_total": 0.5,
                         "gpu_name": "RTX 4090"}]
            )
            generations = [
                make_generation(
                    prompt="balcony", seed=3, prompt_id="pid-1",
                    filename_prefix="video/h3_smoke_full_run_01",
                    file="native_full_01.mp4", has_audio=True,
                ),
                make_generation(
                    prompt="kitchen", seed=4, prompt_id="pid-2",
                    filename_prefix="video/h3_smoke_full_run_02",
                    file="native_full_02.mp4", has_audio=True,
                ),
            ]
            tunnel = FakeTunnel()
            patches = success_patches(generations, tunnel)
            with mock.patch.multiple(smoke_vast, **patches):
                code = smoke_vast.run_smoke(
                    args, {"VAST_API_KEY": API_KEY}, client
                )
            out = Path(tmp) / "out"
            self.assertEqual(code, 0)
            self.assertEqual(client.create_calls, 1)
            self.assertEqual(patches["open_tunnel"].call_count, 1)
            self.assertEqual(patches["wait_for_instance"].call_count, 1)
            self.assertEqual(patches["wait_for_ssh"].call_count, 1)
            self.assertEqual(patches["generate_video"].call_count, 1)
            self.assertTrue(tunnel.stopped)
            self.assertEqual(client.deleted, [77])
            self.assertEqual(client.instances, [])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(
                set(manifest), JOB_MANIFEST_KEYS | {"reference_sha256"}
            )
            self.assertEqual(manifest["instance_id"], 77)
            self.assertEqual(manifest["offer_id"], 5)
            self.assertEqual(
                [job["prompt"] for job in manifest["jobs"]],
                ["balcony", "kitchen"],
            )
            self.assertEqual(
                [job["file"] for job in manifest["jobs"]],
                ["native_full_01.mp4", "native_full_02.mp4"],
            )
            self.assertEqual(
                manifest["reference_sha256"],
                hashlib.sha256(reference.read_bytes()).hexdigest(),
            )
            text = (out / "manifest.json").read_text()
            self.assertNotIn(API_KEY, text)
            self.assertNotIn(str(reference), text)

    def test_a_second_job_failure_keeps_the_first_mp4_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = write_jobs(tmp, [
                {"prompt": "one", "seed": 1},
                {"prompt": "two", "seed": 2},
            ])
            args = make_args(
                tmp, scenario="lite", offer_id=None, jobs=str(jobs)
            )
            client = FakeVast(
                offers=[{"id": 5, "dph_total": 0.5,
                         "gpu_name": "RTX 4090"}]
            )
            fake = FakeHttp([
                (200, b'{"prompt_id": "pid-1"}', {}),
                (200, json.dumps(history_entry(
                    "pid-1", "MiniMax_00001_.mp4"
                )).encode(), {}),
                (200, MP4, {}),
                smoke_vast.HttpError(
                    500, "http://x/prompt", b'{"error": "boom"}'
                ),
            ])
            ssh = mock.Mock(return_value=decode_result(MP4, False))
            tunnel = FakeTunnel()
            patches = {
                "wait_for_instance": mock.Mock(return_value=dict(INSTANCE)),
                "wait_for_ssh": mock.Mock(),
                "open_tunnel": mock.Mock(return_value=tunnel),
                "wait_for_comfy": mock.Mock(),
            }
            with mock.patch.multiple(smoke_vast, **patches), \
                    mock.patch.object(smoke_vast, "http_request", fake), \
                    mock.patch.object(smoke_vast, "run_ssh", ssh):
                code = smoke_vast.run_smoke(
                    args, {"VAST_API_KEY": API_KEY}, client
                )
            out = Path(tmp) / "out"
            self.assertEqual(code, 1)
            self.assertEqual(client.create_calls, 1)
            self.assertEqual(len(fake.calls), 4)
            self.assertTrue(tunnel.stopped)
            self.assertEqual(client.deleted, [77])
            self.assertEqual(client.instances, [])
            self.assertEqual(
                (out / "native_lite_01.mp4").read_bytes(), MP4
            )
            self.assertTrue((out / "graph_01.json").is_file())
            self.assertFalse((out / "native_lite_02.mp4").exists())
            self.assertFalse((out / "manifest.json").exists())
            failure = json.loads((out / "failure.json").read_text())
            self.assertEqual(failure["stage"], "generate")
            self.assertIn("500", failure["error"])
            self.assertNotIn(API_KEY, failure["error"])


class CliTest(unittest.TestCase):
    """The CLI exposes every documented option and every scenario."""

    def test_help_lists_scenarios_and_options(self):
        help_text = smoke_vast.build_parser().format_help()
        for token in (
            "--scenario", "lite", "full", "--digest", "--image",
            "--offer-id", "--gpu-names", "--ssh-key", "--disk",
            "--ttl-min", "--http-port", "--out", "--jobs", "--reference",
        ):
            self.assertIn(token, help_text)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                smoke_vast.main(["--help"])
        self.assertEqual(raised.exception.code, 0)

    def test_digest_and_scenario_are_required(self):
        parser = smoke_vast.build_parser()
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                parser.parse_args(["--scenario", "lite", "--out", "/tmp/x"])
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                parser.parse_args(["--digest", DIGEST, "--out", "/tmp/x"])
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                parser.parse_args(["--scenario", "lite", "--digest", DIGEST])

    def test_jobs_and_reference_are_parsed(self):
        args = smoke_vast.build_parser().parse_args([
            "--scenario", "full", "--digest", DIGEST, "--out", "/tmp/x",
            "--jobs", "/tmp/jobs.json", "--reference", "/tmp/ref.png",
        ])
        self.assertEqual(args.jobs, "/tmp/jobs.json")
        self.assertEqual(args.reference, "/tmp/ref.png")
        default = smoke_vast.build_parser().parse_args([
            "--scenario", "lite", "--digest", DIGEST, "--out", "/tmp/x",
        ])
        self.assertIsNone(default.jobs)
        self.assertIsNone(default.reference)


def success_patches(generations, tunnel):
    """Return module patches that make the paid lifecycle offline."""
    return {
        "wait_for_instance": mock.Mock(return_value=dict(INSTANCE)),
        "wait_for_ssh": mock.Mock(),
        "open_tunnel": mock.Mock(return_value=tunnel),
        "wait_for_comfy": mock.Mock(),
        "generate_video": mock.Mock(return_value=list(generations)),
    }


if __name__ == "__main__":
    unittest.main()
