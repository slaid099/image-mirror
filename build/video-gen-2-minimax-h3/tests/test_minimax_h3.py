"""Focused, offline tests for the MiniMax H3 video build assets.

They cover the weight split/join/verify helper, the static workflow checker,
the guarded GHCR cleanup and the OCI merge composition. Nothing here needs a
GPU, Docker, a registry or network access.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BUILD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BUILD_DIR.parents[1]
sys.path.insert(0, str(BUILD_DIR))

import cleanup_package_versions as cleanup  # noqa: E402
import merge_minimax_h3 as merge_mod  # noqa: E402
import verify_image  # noqa: E402
import verify_weights  # noqa: E402

WORKFLOW_FILE = (
    REPO_ROOT / ".github" / "workflows" / "build-video-gen-2-minimax-h3.yml"
)
WORKFLOWS_DIR = BUILD_DIR / "workflows"


def write(path, content):
    """Write bytes to a path, creating its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


class SplitAndHashTest(unittest.TestCase):
    """The weight helper must never guess about parts or hashes."""

    def test_split_parts_orders_and_detects_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "model.safetensors.part01", b"b")
            write(root / "model.safetensors.part00", b"a")
            parts, problems = verify_weights.split_parts(
                root / "model.safetensors"
            )
            self.assertEqual(problems, [])
            self.assertEqual(
                [path.name for path in parts],
                ["model.safetensors.part00", "model.safetensors.part01"],
            )
            write(root / "model.safetensors.part03", b"d")
            _parts, problems = verify_weights.split_parts(
                root / "model.safetensors"
            )
            self.assertTrue(
                any("contiguous" in problem for problem in problems)
            )

    def test_split_parts_rejects_single_digit_and_stray_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "model.safetensors.part0", b"a")
            write(root / "model.safetensors.part00.tmp", b"b")
            _parts, problems = verify_weights.split_parts(
                root / "model.safetensors"
            )
            self.assertEqual(len(problems), 2)
            self.assertTrue(all("unexpected" in problem for problem in problems))

    def test_sha256_parts_matches_concatenation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = write(root / "a.part00", b"hello ")
            second = write(root / "a.part01", b"world")
            expected = hashlib.sha256(b"hello world").hexdigest()
            self.assertEqual(
                verify_weights.sha256_parts([first, second]), expected
            )

    def test_check_parts_reports_count_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            part = write(Path(tmp) / "a.part00", b"abc")
            self.assertEqual(
                verify_weights.check_parts([part], (3,), "a"), []
            )
            self.assertTrue(
                any("3 != 4" in error
                    for error in verify_weights.check_parts(
                        [part], (4,), "a"
                    ))
            )
            self.assertTrue(
                any("2 parts" in error
                    for error in verify_weights.check_parts(
                        [part, part], (3,), "a"
                    ))
            )


class VerifyAndJoinTest(unittest.TestCase):
    """Verify and join must use the exact sizes and hashes from the contract."""

    CONTENT = b"0123456789"

    def expected(self):
        """Return a tiny contract that mirrors the real helper structure."""
        return {
            "diffusion_models/model.safetensors": (
                len(self.CONTENT),
                hashlib.sha256(self.CONTENT).hexdigest(),
                (4, 6),
            ),
        }

    def test_verify_accepts_the_part_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "diffusion_models/model.safetensors.part00",
                  self.CONTENT[:4])
            write(root / "diffusion_models/model.safetensors.part01",
                  self.CONTENT[4:])
            self.assertEqual(
                verify_weights.verify_models(root, True, self.expected()), []
            )
            self.assertFalse(
                (root / "diffusion_models/model.safetensors").exists()
            )

    def test_verify_rejects_a_corrupted_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            content = b"01234567"
            contract = {
                "diffusion_models/model.safetensors": (
                    len(content),
                    hashlib.sha256(content).hexdigest(),
                    (4, 4),
                ),
            }
            root = Path(tmp)
            write(root / "diffusion_models/model.safetensors.part00", b"0123")
            write(root / "diffusion_models/model.safetensors.part01", b"XXXX")
            errors = verify_weights.verify_models(root, True, contract)
            self.assertTrue(any(error.startswith("sha256:") for error in errors))

    def test_verify_rejects_a_full_file_for_a_split_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "diffusion_models/model.safetensors.part00",
                  self.CONTENT[:4])
            write(root / "diffusion_models/model.safetensors.part01",
                  self.CONTENT[4:])
            contract = {
                "vae/full.safetensors": (
                    len(self.CONTENT),
                    hashlib.sha256(self.CONTENT).hexdigest(),
                    None,
                ),
            }
            write(root / "vae/full.safetensors.part00", self.CONTENT)
            errors = verify_weights.verify_models(root, True, contract)
            self.assertTrue(any("must be a full file" in error
                                for error in errors))

    def test_join_writes_verifies_and_removes_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "diffusion_models/model.safetensors.part00",
                  self.CONTENT[:4])
            write(root / "diffusion_models/model.safetensors.part01",
                  self.CONTENT[4:])
            self.assertEqual(
                verify_weights.join_models(root, self.expected()), []
            )
            target = root / "diffusion_models/model.safetensors"
            self.assertEqual(target.read_bytes(), self.CONTENT)
            self.assertFalse(
                list((root / "diffusion_models").glob("*.part*"))
            )

    def test_join_removes_leftover_parts_after_a_good_full_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "diffusion_models/model.safetensors", self.CONTENT)
            write(root / "diffusion_models/model.safetensors.part00",
                  self.CONTENT[:4])
            self.assertEqual(
                verify_weights.join_models(root, self.expected()), []
            )
            self.assertFalse(
                list((root / "diffusion_models").glob("*.part*"))
            )

    def test_join_refuses_to_split_a_single_file_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = {
                "vae/full.safetensors": (
                    len(self.CONTENT),
                    hashlib.sha256(self.CONTENT).hexdigest(),
                    None,
                ),
            }
            write(root / "vae/full.safetensors.part00", self.CONTENT)
            errors = verify_weights.join_models(root, contract)
            self.assertTrue(any("must be a full file" in error
                                for error in errors))


class WorkflowDocumentTest(unittest.TestCase):
    """The three shipped UI workflows must satisfy their T2V/I2V/R2V rules."""

    def load(self, name):
        """Load one shipped workflow document."""
        return json.loads((WORKFLOWS_DIR / name).read_text())

    def test_shipped_workflows_pass_the_static_contract(self):
        for name, rules in verify_image.WORKFLOWS.items():
            with self.subTest(name=name):
                document = self.load(name)
                self.assertEqual(
                    verify_image.check_workflow_document(document, name, rules),
                    [],
                )

    def test_baked_prompt_is_rejected(self):
        name = "video_minimax_h3_t2v.json"
        document = self.load(name)
        for node in document["nodes"]:
            if node["type"] == "MiniMaxH3ImageToVideo":
                node["widgets_values"][0] = "a baked prompt"
        errors = verify_image.check_workflow_document(
            document, name, verify_image.WORKFLOWS[name]
        )
        self.assertTrue(any("bakes a prompt" in error for error in errors))

    def test_missing_audio_link_is_rejected(self):
        name = "video_minimax_h3_r2v.json"
        document = self.load(name)
        for node in document["nodes"]:
            if node["type"] == "CreateVideo":
                node["inputs"][1]["link"] = None
        errors = verify_image.check_workflow_document(
            document, name, verify_image.WORKFLOWS[name]
        )
        self.assertTrue(any("audio is not wired" in error
                            for error in errors))

    def test_last_link_id_mismatch_is_rejected(self):
        name = "video_minimax_h3_t2v.json"
        document = self.load(name)
        document["last_link_id"] = 999
        errors = verify_image.check_workflow_document(
            document, name, verify_image.WORKFLOWS[name]
        )
        self.assertTrue(any("last_link_id does not match" in error
                            for error in errors))


class WorkspaceAndWeightLayoutTest(unittest.TestCase):
    """Static image checks must fail on extra media and wrong weight layouts."""

    def make_workspace(self, root):
        """Build a fake /workspace that satisfies the composition contract."""
        comfyui = root / "ComfyUI"
        (comfyui / "input").mkdir(parents=True)
        (comfyui / "output").mkdir(parents=True)
        workflows = comfyui / "user" / "default" / "workflows"
        workflows.mkdir(parents=True)
        for path in WORKFLOWS_DIR.glob("*.json"):
            shutil.copy(path, workflows / path.name)
        models = comfyui / "models"
        for relative in ("diffusion_models", "text_encoders", "vae"):
            (models / relative).mkdir(parents=True)
        return comfyui

    def test_a_clean_workspace_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfyui = self.make_workspace(root)
            self.assertEqual(
                verify_image.check_workspace(root, comfyui), []
            )
            self.assertEqual(
                verify_image.check_workflows(
                    comfyui / "user" / "default" / "workflows"
                ),
                [],
            )

    def test_input_image_and_extra_user_file_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfyui = self.make_workspace(root)
            write(comfyui / "input" / "example.png", b"png")
            write(comfyui / "user" / "default" / "notes.txt", b"x")
            errors = verify_image.check_workspace(root, comfyui)
            self.assertTrue(any("baked input files" in error
                                for error in errors))
            self.assertTrue(any("unexpected user files" in error
                                for error in errors))

    def test_weight_layout_checks_parts_sizes_and_total(self):
        content = b"abcdef"
        relative = "diffusion_models/model.safetensors"
        expected_file = f"{relative}.part00"
        contract = {
            relative: (
                len(content),
                hashlib.sha256(content).hexdigest(),
                (len(content),),
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            write(models / expected_file, content)
            with mock.patch.object(verify_weights, "EXPECTED", contract):
                with mock.patch.object(
                    verify_image, "TOTAL_WEIGHT_BYTES", len(content)
                ):
                    self.assertEqual(
                        verify_image.check_weight_layout(
                            models, {expected_file: len(content)}
                        ),
                        [],
                    )
                write(models / "vae/extra.safetensors", b"x")
                expected = {
                    expected_file: len(content),
                    "vae/extra.safetensors": 1,
                }
                with mock.patch.object(
                    verify_image, "TOTAL_WEIGHT_BYTES", len(content) + 1
                ):
                    self.assertEqual(
                        verify_image.check_weight_layout(models, expected), []
                    )
                write(models / "vae/unexpected.safetensors", b"x")
                with mock.patch.object(
                    verify_image, "TOTAL_WEIGHT_BYTES", len(content) + 1
                ):
                    errors = verify_image.check_weight_layout(models, expected)
                self.assertTrue(any("unexpected weight files" in error
                                    for error in errors))

    def test_weight_layout_accepts_full_file_models(self):
        content = b"abcdef"
        relative = "vae/full.safetensors"
        contract = {
            relative: (
                len(content),
                hashlib.sha256(content).hexdigest(),
                None,
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            write(models / relative, content)
            with mock.patch.object(
                verify_weights, "EXPECTED", contract
            ), mock.patch.object(
                verify_image, "TOTAL_WEIGHT_BYTES", len(content)
            ):
                self.assertEqual(
                    verify_image.check_weight_layout(
                        models, {relative: len(content)}
                    ),
                    [],
                )
            write(models / f"{relative}.part00", content)
            with mock.patch.object(
                verify_weights, "EXPECTED", contract
            ), mock.patch.object(
                verify_image, "TOTAL_WEIGHT_BYTES", 2 * len(content)
            ):
                errors = verify_image.check_weight_layout(
                    models,
                    {
                        relative: len(content),
                        f"{relative}.part00": len(content),
                    },
                )
            self.assertTrue(any("must be a full file" in error
                                for error in errors))
            (models / relative).unlink()
            with mock.patch.object(
                verify_weights, "EXPECTED", contract
            ), mock.patch.object(
                verify_image, "TOTAL_WEIGHT_BYTES", len(content)
            ):
                errors = verify_image.check_weight_layout(
                    models, {f"{relative}.part00": len(content)}
                )
            self.assertTrue(any("missing full file" in error
                                for error in errors))


def sha(text):
    """Return a sha256 digest for a test label."""
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


class FakeRegistry:
    """Minimal registry double for the OCI merge helper."""

    def __init__(self):
        self.host = "ghcr.io"
        self.repository = "slaid099/video-gen-2"
        self.tags = {}
        self.images = {}
        self.configs = {}
        self.blobs = set()
        self.published = []
        self.uploads = []
        self.required = []

    def add_image(self, tag, layer_sizes, base_size=7):
        """Register one single-platform image with its config document."""
        layers = []
        for index, size in enumerate([base_size, *layer_sizes]):
            digest = sha(f"{tag}-layer-{index}-{size}")
            layers.append({
                "mediaType": (
                    "application/vnd.oci.image.layer.v1.tar+gzip"
                ),
                "digest": digest,
                "size": size,
            })
            self.blobs.add(digest)
        config_document = {
            "rootfs": {
                "diff_ids": [
                    sha(f"{tag}-diff-{index}")
                    for index in range(len(layers))
                ],
            },
            "history": [{"created_by": tag} for _ in layers],
        }
        config_bytes = json.dumps(config_document, sort_keys=True).encode()
        config_digest = "sha256:" + hashlib.sha256(config_bytes).hexdigest()
        self.configs[config_digest] = config_document
        self.blobs.add(config_digest)
        manifest = {
            "schemaVersion": 2,
            "mediaType": merge_mod.merge.OCI_MANIFEST,
            "config": {
                "mediaType": merge_mod.merge.OCI_CONFIG,
                "digest": config_digest,
                "size": len(config_bytes),
            },
            "layers": layers,
        }
        digest = sha(f"manifest-{tag}")
        self.images[digest] = manifest
        self.tags[tag] = digest
        return digest

    def _request(self, method, path, *, data=None, headers=None,
                 expected=(200,)):
        if path.startswith("/manifests/"):
            tag = path[len("/manifests/"):]
            if tag not in self.tags:
                raise RuntimeError(
                    f"GET https://{self.host}{path} -> 404: not found"
                )
            return 200, {"docker-content-digest": self.tags[tag]}, b""
        raise AssertionError(f"unexpected {method} {path}")

    def manifest(self, reference):
        """Return a manifest by digest or tag."""
        if reference in self.images:
            return self.images[reference]
        return self.images[self.tags[reference]]

    def config(self, image):
        """Return the config document of an image."""
        return self.configs[image["config"]["digest"]]

    def require_blob(self, digest):
        """Record and check that a layer blob exists."""
        self.required.append(digest)
        if digest not in self.blobs:
            raise AssertionError(f"missing blob {digest}")

    def upload_blob(self, data):
        """Compute, store and record a config blob upload."""
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        self.blobs.add(digest)
        self.configs[digest] = json.loads(data)
        self.uploads.append(digest)
        return digest

    def put_manifest(self, tag, manifest):
        """Publish a manifest under a tag."""
        digest = sha(f"published-{tag}")
        self.published.append(tag)
        self.images[digest] = manifest
        self.tags[tag] = digest


# Compressed OCI blob sizes, as a registry reports them in layer descriptors.
# They are deliberately different from the raw safetensors totals that
# verify_weights.py and verify_image.py check after extraction.
FL2VA_LAYERS = (4_512_345_678, 4_601_234_567, 2_045_678_901)
TE_LAYERS = (4_712_345_678, 4_801_234_567, 4_890_123_456, 801_234_567)
VAE_LAYERS = (1_987_654_321,)


def merge_args(**overrides):
    """Return argparse-style arguments with valid digests."""
    values = {
        "repository": "slaid099/video-gen-2",
        "runtime_tag": "minimax-h3-runtime",
        "runtime_digest": sha("runtime"),
        "fl2va_tag": "minimax-h3-fl2va",
        "fl2va_digest": sha("fl2va"),
        "ref2va_tag": "minimax-h3-ref2va",
        "ref2va_digest": sha("ref2va"),
        "te_tag": "minimax-h3-te",
        "te_digest": sha("te"),
        "vae_tag": "minimax-h3-vae",
        "vae_digest": sha("vae"),
        "target_tag": "minimax-h3-v1",
        "check_only": False,
        "verify_target": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def fake_registry():
    """Build a registry with one runtime and four compressed weight groups."""
    registry = FakeRegistry()
    args = merge_args()
    registry.add_image(
        args.runtime_tag,
        (512_345_678, 12_345_678, 1_234_567_890),
        base_size=5,
    )
    registry.add_image(args.fl2va_tag, FL2VA_LAYERS)
    registry.add_image(args.ref2va_tag, FL2VA_LAYERS)
    registry.add_image(args.te_tag, TE_LAYERS)
    registry.add_image(args.vae_tag, VAE_LAYERS)
    for field, tag in (
        ("runtime", args.runtime_tag),
        ("fl2va", args.fl2va_tag),
        ("ref2va", args.ref2va_tag),
        ("te", args.te_tag),
        ("vae", args.vae_tag),
    ):
        setattr(args, f"{field}_digest", registry.tags[tag])
    return registry, args


class MergeCompositionTest(unittest.TestCase):
    """The final manifest must append exactly the eleven weight layers."""

    def test_combined_appends_runtime_then_weights(self):
        registry, args = fake_registry()
        document = merge_mod.combined(registry, args)
        weights = [
            layer
            for group in document["groups"]
            for layer in group[0]
        ]
        self.assertEqual(len(weights), 11)
        self.assertEqual(
            [layer["size"] for layer in weights],
            [*FL2VA_LAYERS, *FL2VA_LAYERS, *TE_LAYERS, *VAE_LAYERS],
        )
        self.assertEqual(
            document["layers"][:len(registry.manifest(args.runtime_digest)["layers"])],
            registry.manifest(args.runtime_digest)["layers"],
        )
        self.assertEqual(
            len(document["config"]["rootfs"]["diff_ids"]),
            len(document["layers"]),
        )
        self.assertEqual(
            len(document["config"]["history"]), len(document["layers"])
        )
        for layer in document["layers"]:
            self.assertRegex(layer["digest"], r"^sha256:[0-9a-f]{64}$")
            self.assertGreater(layer["size"], 0)
        self.assertNotIn("weight_bytes", document)

    def test_compressed_layer_sizes_are_not_raw_weight_totals(self):
        """Compressed OCI sizes must never be compared with raw model bytes.

        The previous gate summed descriptor sizes and required 72,498,421,376
        bytes, so a real build would fail before publishing. These fake groups
        use realistic compressed sizes that intentionally differ from the raw
        safetensors totals, which the offline verifiers own.
        """
        registry, args = fake_registry()
        document = merge_mod.combined(registry, args)
        compressed = sum(
            layer["size"] for group in document["groups"] for layer in group[0]
        )
        self.assertEqual(
            compressed,
            sum([*FL2VA_LAYERS, *FL2VA_LAYERS, *TE_LAYERS, *VAE_LAYERS]),
        )
        self.assertNotEqual(compressed, 72_498_421_376)
        self.assertEqual(len(document["layers"]), 4 + 11)

    def test_invalid_layer_descriptor_is_rejected(self):
        registry, args = fake_registry()
        registry.manifest(args.fl2va_digest)["layers"][-1]["size"] = 0
        with self.assertRaisesRegex(
            RuntimeError, "invalid compressed layer size"
        ):
            merge_mod.combined(registry, args)

    def test_check_only_never_publishes(self):
        registry, args = fake_registry()
        args.check_only = True
        merge_mod.merge_minimax(registry, args)
        self.assertEqual(registry.published, [])
        self.assertEqual(registry.uploads, [])

    def test_existing_target_is_never_overwritten(self):
        registry, args = fake_registry()
        registry.tags[args.target_tag] = sha("existing")
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            merge_mod.merge_minimax(registry, args)
        self.assertEqual(registry.published, [])

    def test_latest_is_never_published(self):
        registry, args = fake_registry()
        args.target_tag = "latest"
        with self.assertRaisesRegex(RuntimeError, "latest"):
            merge_mod.merge_minimax(registry, args)

    def test_a_moved_group_tag_aborts_the_merge(self):
        registry, args = fake_registry()
        registry.tags[args.te_tag] = sha("moved")
        with self.assertRaisesRegex(RuntimeError, "now points to"):
            merge_mod.combined(registry, args)
        self.assertEqual(registry.published, [])

    def test_a_malformed_digest_is_rejected_before_registry_work(self):
        registry, args = fake_registry()
        args.vae_digest = "sha256:abc"
        with self.assertRaisesRegex(RuntimeError, "vae-digest"):
            merge_mod.combined(registry, args)

    def test_publish_and_verify_target(self):
        registry, args = fake_registry()
        merge_mod.merge_minimax(registry, args)
        self.assertEqual(registry.published, [args.target_tag])
        self.assertEqual(len(registry.required), len(
            registry.manifest(registry.tags[args.target_tag])["layers"]
        ))
        merge_mod.verify_target(registry, args)


class VerifyPublishedManifestTest(unittest.TestCase):
    """Recovery verification must be read-only and exact."""

    def published_registry(self):
        """Return a published fake with 19 runtime and 11 weight layers."""
        registry = FakeRegistry()
        args = merge_args()
        registry.add_image(
            args.runtime_tag, (512_345_678,) * 18, base_size=5
        )
        registry.add_image(args.fl2va_tag, FL2VA_LAYERS)
        registry.add_image(args.ref2va_tag, FL2VA_LAYERS)
        registry.add_image(args.te_tag, TE_LAYERS)
        registry.add_image(args.vae_tag, VAE_LAYERS)
        for field, tag in (
            ("runtime", args.runtime_tag),
            ("fl2va", args.fl2va_tag),
            ("ref2va", args.ref2va_tag),
            ("te", args.te_tag),
            ("vae", args.vae_tag),
        ):
            setattr(args, f"{field}_digest", registry.tags[tag])
        merge_mod.merge_minimax(registry, args)
        args.expected_target_digest = registry.tags[args.target_tag]
        return registry, args

    def test_verify_published_accepts_the_exact_final_manifest(self):
        registry, args = self.published_registry()
        digest = merge_mod.verify_published(registry, args)
        self.assertEqual(digest, args.expected_target_digest)
        self.assertEqual(len(registry.published), 1)

    def test_verify_published_rejects_a_different_digest(self):
        registry, args = self.published_registry()
        args.expected_target_digest = sha("moved")
        with self.assertRaisesRegex(RuntimeError, "expected"):
            merge_mod.verify_published(registry, args)

    def test_verify_published_rejects_a_non_30_layer_manifest(self):
        registry, args = fake_registry()
        merge_mod.merge_minimax(registry, args)
        with self.assertRaisesRegex(RuntimeError, "expected 30"):
            merge_mod.verify_published(registry, args)

    def test_resolve_digests_pins_missing_groups_from_tags(self):
        registry, args = fake_registry()
        for field in ("runtime", "fl2va", "ref2va", "te", "vae"):
            setattr(args, f"{field}_digest", None)
        merge_mod.resolve_digests(registry, args)
        for field, tag in (
            ("runtime", args.runtime_tag),
            ("fl2va", args.fl2va_tag),
            ("ref2va", args.ref2va_tag),
            ("te", args.te_tag),
            ("vae", args.vae_tag),
        ):
            self.assertEqual(
                getattr(args, f"{field}_digest"), registry.tags[tag]
            )


def version(version_id, name, tags):
    """Build a package version payload."""
    return {
        "id": version_id,
        "name": name,
        "metadata": {"container": {"tags": tags}},
    }


class CleanupGuardTest(unittest.TestCase):
    """Cleanup must only ever delete one-tag temporary versions."""

    def state(self, versions, require_final=False):
        """Return the cleanup state for a version list."""
        return cleanup.preconditions(versions, require_final=require_final)

    def base_versions(self):
        """Return final, preserved and temporary versions."""
        return [
            version(1, "sha256:final", [cleanup.FINAL_TAG]),
            version(2, "sha256:ltx", [cleanup.PRESERVED_TAG]),
            version(3, "sha256:runtime", ["minimax-h3-runtime"]),
        ]

    def test_preconditions_accepts_the_expected_state(self):
        state = self.state(self.base_versions(), require_final=True)
        self.assertEqual(state.final_id, "1")
        self.assertEqual(state.preserved_id, "2")

    def test_cleanup_only_allows_a_missing_final(self):
        versions = self.base_versions()[1:]
        state = self.state(versions, require_final=False)
        self.assertIsNone(state.final_id)
        with self.assertRaisesRegex(cleanup.CleanupError, "found 0"):
            self.state(versions, require_final=True)

    def test_duplicate_final_or_preserved_is_refused(self):
        versions = self.base_versions()
        versions.append(version(4, "sha256:final2", [cleanup.FINAL_TAG]))
        with self.assertRaisesRegex(cleanup.CleanupError, "at most one"):
            self.state(versions)
        versions = self.base_versions()
        versions.append(version(5, "sha256:ltx2", [cleanup.PRESERVED_TAG]))
        with self.assertRaisesRegex(cleanup.CleanupError, "exactly one"):
            self.state(versions)

    def test_final_with_extra_tags_is_refused(self):
        versions = self.base_versions()
        versions[0] = version(1, "sha256:final", [cleanup.FINAL_TAG, "x"])
        with self.assertRaisesRegex(cleanup.CleanupError, "expected exactly"):
            self.state(versions)

    def test_latest_and_shared_ids_are_refused(self):
        versions = self.base_versions()
        versions.append(version(6, "sha256:latest", ["latest"]))
        with self.assertRaisesRegex(cleanup.CleanupError, "latest"):
            self.state(versions)
        versions = self.base_versions()
        versions[1] = version(1, "sha256:ltx", [cleanup.PRESERVED_TAG])
        with self.assertRaisesRegex(cleanup.CleanupError, "same package"):
            self.state(versions)

    def test_delete_uses_the_numeric_id_path(self):
        versions = self.base_versions()
        state = self.state(versions)
        fresh = self.base_versions()
        calls = []
        with mock.patch.object(
            cleanup, "load_versions", return_value=fresh
        ), mock.patch.object(
            cleanup, "api_call", side_effect=lambda method, path: calls.append(
                (method, path)
            )
        ):
            self.assertTrue(
                cleanup.delete_exact_tag_version(
                    "minimax-h3-runtime", state, versions
                )
            )
        self.assertEqual(
            calls,
            [("DELETE",
              "/users/slaid099/packages/container/video-gen-2/versions/3")],
        )

    def test_extra_tags_or_protected_ids_are_refused(self):
        state = self.state(self.base_versions())
        tagged = [version(3, "sha256:runtime", ["minimax-h3-runtime", "x"])]
        with self.assertRaisesRegex(cleanup.CleanupError, "refusing"):
            cleanup.delete_exact_tag_version(
                "minimax-h3-runtime", state, tagged
            )
        protected = [version(1, "sha256:final", ["minimax-h3-runtime"])]
        with self.assertRaisesRegex(cleanup.CleanupError, "refusing"):
            cleanup.delete_exact_tag_version(
                "minimax-h3-runtime", state, protected
            )

    def test_absent_tag_is_idempotent(self):
        state = self.state(self.base_versions())
        with mock.patch.object(cleanup, "api_call") as api:
            self.assertFalse(
                cleanup.delete_exact_tag_version(
                    "minimax-h3-te", state, self.base_versions()
                )
            )
        api.assert_not_called()

    def test_a_tag_that_moves_before_delete_is_refused(self):
        state = self.state(self.base_versions())
        fresh = [
            version(1, "sha256:final", [cleanup.FINAL_TAG]),
            version(2, "sha256:ltx", [cleanup.PRESERVED_TAG]),
            version(4, "sha256:moved", ["minimax-h3-runtime"]),
            version(3, "sha256:runtime", ["other"]),
        ]
        with mock.patch.object(
            cleanup, "load_versions", return_value=fresh
        ), mock.patch.object(cleanup, "api_call") as api:
            with self.assertRaisesRegex(cleanup.CleanupError, "tag list"):
                cleanup.delete_exact_tag_version(
                    "minimax-h3-runtime", state, self.base_versions()
                )
        api.assert_not_called()

    def test_final_state_requires_preserved_digest_and_no_latest(self):
        versions = self.base_versions()[:2]
        state = self.state(versions)
        cleanup.assert_final_state(versions, state)
        changed = [versions[0], version(2, "sha256:other",
                                         [cleanup.PRESERVED_TAG])]
        with self.assertRaisesRegex(cleanup.CleanupError, "digest changed"):
            cleanup.assert_final_state(changed, state)
        latest = [*versions, version(9, "sha256:latest", ["latest"])]
        with self.assertRaisesRegex(cleanup.CleanupError, "latest"):
            cleanup.assert_final_state(latest, state)

    def test_missing_final_state_is_asserted_as_absent(self):
        versions = self.base_versions()[1:2]
        state = self.state(versions)
        cleanup.assert_final_state(versions, state)
        appeared = self.base_versions()[:2]
        with self.assertRaisesRegex(cleanup.CleanupError, "appeared"):
            cleanup.assert_final_state(appeared, state)


class CleanupApiTest(unittest.TestCase):
    """The gh wrapper must use github.token, paginate and explain 403."""

    def fake_gh(self, directory, body):
        """Write a fake gh executable returning a fixed result."""
        path = Path(directory) / "gh"
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(0o755)
        return str(path)

    def test_load_versions_paginates_and_detects_duplicates(self):
        def fake_api(method, path):
            page = "1" if path.endswith("page=1") else "2"
            if page == "1":
                return json.dumps([
                    version(index, f"sha256:{index}", [f"t{index}"])
                    for index in range(100)
                ])
            return json.dumps([version(100, "sha256:100", ["t100"])])

        with mock.patch.object(cleanup, "api_call", side_effect=fake_api):
            self.assertEqual(len(cleanup.load_versions()), 101)
        with mock.patch.object(
            cleanup, "api_call",
            side_effect=lambda method, path: json.dumps(
                [version(1, "sha256:1", ["a"])]
            ),
        ):
            self.assertEqual(len(cleanup.load_versions()), 1)

    def test_a_non_list_response_is_refused(self):
        with mock.patch.object(
            cleanup, "api_call", return_value=json.dumps({"message": "no"})
        ):
            with self.assertRaisesRegex(cleanup.CleanupError, "unexpected"):
                cleanup.load_versions()

    def test_403_names_the_manage_actions_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            gh = self.fake_gh(
                tmp,
                "echo 'gh: HTTP 403: forbidden' >&2\nexit 1\n",
            )
            with mock.patch.dict(
                os.environ,
                {"GH_BIN": gh, "GH_TOKEN": "github-token"},
                clear=False,
            ):
                os.environ.pop("GHCR_PAT", None)
                with self.assertRaisesRegex(
                    cleanup.CleanupError, "Manage Actions access"
                ) as caught:
                    cleanup.api_call("GET", "/versions")
        self.assertIn("No package version was deleted", str(caught.exception))

    def test_ghcr_pat_is_stripped_from_the_gh_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "env.log"
            gh = self.fake_gh(
                tmp,
                f"env > {log}\nprintf '[]'\n",
            )
            with mock.patch.dict(
                os.environ,
                {
                    "GH_BIN": gh,
                    "GH_TOKEN": "github-token",
                    "GHCR_PAT": "registry-pat",
                },
                clear=False,
            ):
                cleanup.api_call("GET", "/versions")
            text = log.read_text()
            self.assertIn("GH_TOKEN=github-token", text)
            self.assertNotIn("GHCR_PAT", text)

    def test_gh_token_must_not_be_ghcr_pat(self):
        with mock.patch.dict(
            os.environ,
            {"GH_TOKEN": "same", "GHCR_PAT": "same"},
            clear=False,
        ):
            os.environ.pop("GITHUB_TOKEN", None)
            with self.assertRaisesRegex(cleanup.CleanupError, "GHCR_PAT"):
                cleanup.api_call("GET", "/versions")


class BuildAssetTest(unittest.TestCase):
    """The Dockerfiles, start script and workflow must keep the hard contracts."""

    REVISION = "4b53a35191437de05370da548e59aeabe2a5a09a"
    COMFYUI_COMMIT = "d7ccaa84794dd08136aaa27cb9ca005f64444fa9"

    def read(self, name):
        """Read one build asset."""
        return (BUILD_DIR / name).read_text()

    def test_weight_dockerfiles_use_curl_ranges_and_exact_sizes(self):
        cases = {
            "Dockerfile.fl2va": (
                "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                (8_589_934_592, 8_589_934_592, 3_790_510_432),
                "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
            ),
            "Dockerfile.ref2va": (
                "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                (8_589_934_592, 8_589_934_592, 3_790_510_432),
                "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
            ),
            "Dockerfile.text-encoder": (
                "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                (8_589_934_592, 8_589_934_592, 8_589_934_592, 1_371_538_376),
                "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
            ),
        }
        for name, (model, sizes, digest) in cases.items():
            with self.subTest(name=name):
                text = self.read(name)
                self.assertIn(f"H3_REVISION={self.REVISION}", text)
                self.assertIn(
                    "curl -fL --retry 5 --retry-all-errors", text
                )
                self.assertIn(f'"{digest}"', text)
                self.assertNotIn("aria2", text)
                for size in sizes:
                    self.assertIn(f"-eq {size}", text)
                self.assertIn(model, text)

    def test_vae_dockerfile_has_both_full_files(self):
        text = self.read("Dockerfile.vae")
        self.assertIn("minimax_h3_video_vae_int8_convrot.safetensors", text)
        self.assertIn("minimax_h3_audio_vae_fp32.safetensors", text)
        self.assertIn("-eq 2811065184", text)
        self.assertIn("-eq 605254808", text)
        self.assertIn(
            "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
            text,
        )
        self.assertIn(
            "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
            text,
        )

    def test_runtime_dockerfile_pins_the_stack_and_stays_offline(self):
        text = self.read("Dockerfile")
        self.assertIn(
            "FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime", text
        )
        self.assertIn(self.COMFYUI_COMMIT, text)
        self.assertIn("comfy-kitchen==0.2.42", text)
        self.assertIn("comfy-aimdo==0.6.0", text)
        self.assertIn('"av>=17.1.0"', text)
        self.assertIn(
            "COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:"
            "9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 ",
            text,
        )
        self.assertNotIn("uv:latest", text)
        self.assertIn("HF_HUB_OFFLINE=1", text)
        self.assertIn("TRANSFORMERS_OFFLINE=1", text)
        self.assertIn("git checkout \"$COMFYUI_COMMIT\"", text)
        self.assertIn("/^torch$/d", text)
        self.assertNotIn("pip install -r requirements", text)
        self.assertNotIn("huggingface.co", text)
        self.assertNotIn("civitai", text)
        self.assertIn(
            "video_minimax_h3_t2v.json", text
        )
        self.assertIn("video_minimax_h3_i2v.json", text)
        self.assertIn("video_minimax_h3_r2v.json", text)

    def test_start_script_verifies_and_joins_without_downloads(self):
        text = self.read("start.sh")
        self.assertIn("verify_weights.py --allow-parts", text)
        self.assertIn("verify_weights.py --join-parts", text)
        self.assertIn("main.py --listen", text)
        for needle in ("pip install", "uv pip", "curl ", "wget ",
                       "huggingface.co", "civitai"):
            self.assertNotIn(needle, text)
        subprocess.run(["bash", "-n", str(BUILD_DIR / "start.sh")], check=True)

    def test_merge_helper_defaults_to_the_video_repository(self):
        text = self.read("merge_minimax_h3.py")
        self.assertIn('default="slaid099/video-gen-2"', text)
        self.assertIn('"--runtime-digest", default=None', text)
        self.assertIn("only --verify-published resolves them from tags", text)
        self.assertIn("refusing to publish the latest tag", text)

    def test_merge_helper_does_not_gate_on_raw_weight_bytes(self):
        text = self.read("merge_minimax_h3.py")
        self.assertNotIn("72_498_421_376", text)
        self.assertNotIn("weight_bytes", text)
        self.assertIn("compressed registry blob size", text)

    def test_cleanup_helper_targets_user_package_versions(self):
        text = self.read("cleanup_package_versions.py")
        self.assertIn(
            'f"/users/{OWNER}/packages/container/{PACKAGE}/versions"', text
        )
        self.assertIn('PAGE_SIZE = 100', text)
        self.assertIn('TEMP_TAGS = (', text)
        for tag in cleanup.TEMP_TAGS:
            self.assertIn(f'"{tag}"', text)

    def workflow_sections(self):
        """Split the jobs block into per-job text without a YAML dependency."""
        text = WORKFLOW_FILE.read_text()
        marker = "\njobs:\n"
        jobs = text[text.index(marker) + len(marker):]
        matches = list(re.finditer(r"(?m)^  ([a-z][a-z0-9-]*):\n", jobs))
        sections = {}
        for index, match in enumerate(matches):
            end = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(jobs)
            )
            sections[match.group(1)] = jobs[match.start():end]
        return text, sections

    def steps_of(self, section):
        """Split one job section into its named steps."""
        matches = list(re.finditer(r"(?m)^      - name: (.+)\n", section))
        steps = {}
        for index, match in enumerate(matches):
            end = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(section)
            )
            steps[match.group(1).strip()] = section[match.start():end]
        return steps

    def test_workflow_isolates_secrets_and_pins_actions(self):
        text, sections = self.workflow_sections()
        self.assertLess(text.index("  test:"), text.index("  build:"))
        self.assertIn("needs: test", sections["build"])
        self.assertNotIn("GHCR_PAT", sections["test"])
        self.assertNotIn("GHCR_PAT", sections["cleanup-only"])
        self.assertNotIn("secrets.", sections["test"])

        pat_lines = [
            line
            for line in sections["build"].splitlines()
            if "GHCR_PAT: ${{ secrets.GHCR_PAT }}" in line
        ]
        self.assertEqual(len(pat_lines), 4)
        for line in pat_lines:
            self.assertRegex(
                line,
                r"^ {10}GHCR_PAT: \$\{\{ secrets\.GHCR_PAT \}\}$",
            )
        build_steps = self.steps_of(sections["build"])
        self.assertIn("GHCR_PAT", build_steps["Login to GHCR"])
        self.assertIn("--password-stdin", build_steps["Login to GHCR"])
        for name in (
            "Check merge inputs before publishing",
            "Merge final manifest",
            "Verify published manifest",
        ):
            self.assertIn("GHCR_PAT", build_steps[name])
        self.assertNotIn(
            "GHCR_PAT", build_steps["Delete temporary package versions"]
        )
        self.assertNotIn(
            "GHCR_PAT",
            self.steps_of(sections["cleanup-only"])[
                "Delete leftover temporary package versions"
            ],
        )
        for section in ("build", "cleanup-only"):
            self.assertIn(
                "GH_TOKEN: ${{ github.token }}", sections[section]
            )

        uses = [
            line.strip()
            for line in text.splitlines()
            if line.strip().startswith("uses:")
        ]
        self.assertTrue(uses)
        for line in uses:
            self.assertRegex(
                line, r"^uses: \S+@[0-9a-f]{40}(?:\s+#.*)?$"
            )

    def test_workflow_keeps_the_required_guards(self):
        text = WORKFLOW_FILE.read_text()
        self.assertIn("cleanup_only", text)
        self.assertIn("GH_TOKEN: ${{ github.token }}", text)
        self.assertIn(
            "build/video-gen-2-minimax-h3/cleanup_package_versions.py",
            text,
        )
        self.assertIn("--require-final", text)
        self.assertIn("ltx-2.5", text)
        self.assertIn("minimax-h3-v1", text)
        for tag in cleanup.TEMP_TAGS:
            self.assertIn(tag, text)
        self.assertNotIn("-t ghcr.io/slaid099/video-gen-2:latest", text)
        self.assertIn("video-gen-2:latest must stay absent", text)
        self.assertIn("GPU end-to-end generation, VRAM, audio/video decode "
                      "and quality were not tested.", text)

    def test_workflow_adds_the_verify_published_recovery_path(self):
        text, sections = self.workflow_sections()
        inputs = text[:text.index("permissions:")]
        self.assertIn("verify_published:", inputs)
        self.assertIn("expected_final_digest:", inputs)
        self.assertIn("mutually exclusive", sections["validate-inputs"])
        self.assertIn("needs: validate-inputs", sections["test"])
        self.assertIn("!inputs.verify_published", sections["build"])
        self.assertIn("inputs.verify_published", sections["verify-published"])
        self.assertIn(
            "if: ${{ inputs.cleanup_only }}", sections["cleanup-only"]
        )

        steps = self.steps_of(sections["verify-published"])
        manifest = steps["Verify published manifest"]
        self.assertIn("--verify-published", manifest)
        self.assertIn("--expected-target-digest", manifest)
        self.assertIn("GHCR_PAT", manifest)
        stream = steps["Stream and verify weight layers"]
        self.assertIn(
            "build/video-gen-2-minimax-h3/verify_published.py", stream
        )
        self.assertIn("--weights-dir", stream)
        self.assertIn("GHCR_PAT", stream)
        pull = steps["Pull only the runtime image"]
        self.assertIn("docker pull", pull)
        self.assertIn("runtime_digest", pull)
        self.assertIn("@${runtime_digest}", pull)
        self.assertIn("minimax-h3-published.json", pull)
        self.assertNotIn("docker pull \"$IMAGE\"", sections["verify-published"])
        self.assertNotIn("buildx build", sections["verify-published"])
        self.assertNotIn(
            "cleanup_package_versions.py", sections["verify-published"]
        )
        for name in (
            "Verify streamed weights",
            "Repeat offline verification",
            "Static composition check",
            "Offline ComfyUI quick test",
            "Offline node registration check",
        ):
            self.assertIn(":/workspace/ComfyUI/models", steps[name])
            for needle in ("--gpus", "VAEDecodeAudio("):
                self.assertNotIn(needle, steps[name])
        self.assertIn(
            "Read-only verification: no build, push, merge or package deletion.",
            sections["verify-published"],
        )
        self.assertIn(
            "GPU end-to-end generation, VRAM, audio/video decode "
            "and quality were not tested.",
            sections["verify-published"],
        )


if __name__ == "__main__":
    unittest.main()
