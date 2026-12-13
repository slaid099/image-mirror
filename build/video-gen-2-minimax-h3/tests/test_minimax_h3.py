"""Focused, offline tests for the MiniMax H3 video build assets.

They cover the weight split/join/verify helper, the static API-workflow checker,
the guarded GHCR cleanup, the manifest promotion and the OCI merge composition.
Nothing here needs a GPU, Docker, a registry or network access.
"""

import argparse
import hashlib
import json
import os
import re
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
import h3_profile  # noqa: E402
import merge_minimax_h3 as merge_mod  # noqa: E402
import preflight  # noqa: E402
import regroup_published  # noqa: E402
import validate_workflows  # noqa: E402
import verify_image  # noqa: E402
import verify_published  # noqa: E402
import verify_weights  # noqa: E402

WORKFLOW_FILE = (
    REPO_ROOT / ".github" / "workflows" / "build-video-gen-2-minimax-h3.yml"
)
WORKFLOWS_DIR = BUILD_DIR / "workflows" / "api"
R2V_WORKFLOWS_DIR = BUILD_DIR / "workflows" / "api-r2v"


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
    """The shipped API workflows must satisfy their mode rules."""

    def load(self, name):
        """Load one shipped workflow document from its single source."""
        for directory in (WORKFLOWS_DIR, R2V_WORKFLOWS_DIR):
            path = directory / name
            if path.is_file():
                return json.loads(path.read_text())
        raise FileNotFoundError(name)

    def check(self, name, document):
        """Run the static checker for one workflow name."""
        return verify_image.check_workflow_document(
            document, name, verify_image.WORKFLOWS[name]
        )

    def node_of(self, document, class_type):
        """Return (id, node) for the single node of one class."""
        matches = [
            (node_id, node)
            for node_id, node in document.items()
            if node["class_type"] == class_type
        ]
        self.assertEqual(len(matches), 1, class_type)
        return matches[0]

    def test_shipped_workflows_pass_the_static_contract(self):
        for name, rules in verify_image.WORKFLOWS.items():
            with self.subTest(name=name):
                document = self.load(name)
                self.assertEqual(
                    verify_image.check_workflow_document(document, name, rules),
                    [],
                )

    def test_the_workflow_set_is_exactly_the_nine_presets(self):
        common = {path.name for path in WORKFLOWS_DIR.glob("*.json")}
        reference = {path.name for path in R2V_WORKFLOWS_DIR.glob("*.json")}
        self.assertEqual(common, set(h3_profile.COMMON_WORKFLOWS))
        self.assertEqual(reference, set(h3_profile.R2V_WORKFLOWS))
        self.assertEqual(len(common), 6)
        self.assertEqual(len(reference), 3)
        self.assertEqual(common | reference, set(verify_image.WORKFLOWS))
        for mode in ("t2v", "i2v", "r2v"):
            for suffix in ("_20", "_8", "_4"):
                self.assertIn(f"video_minimax_h3_{mode}{suffix}.json",
                              common | reference)

    def test_baked_prompt_is_rejected(self):
        name = "video_minimax_h3_t2v_20.json"
        document = self.load(name)
        _h3_id, h3 = self.node_of(document, "MiniMaxH3ImageToVideo")
        h3["inputs"]["prompt"] = "a baked prompt"
        self.assertTrue(any("bakes a prompt" in error
                            for error in self.check(name, document)))

    def test_missing_audio_link_is_rejected(self):
        name = "video_minimax_h3_r2v_8.json"
        document = self.load(name)
        _creator_id, creator = self.node_of(document, "CreateVideo")
        creator["inputs"]["audio"] = None
        self.assertTrue(any("audio is not wired" in error
                            for error in self.check(name, document)))

    def test_missing_audio_decoder_is_rejected(self):
        name = "video_minimax_h3_t2v_20.json"
        document = self.load(name)
        audio_id, _decoder = self.node_of(document, "VAEDecodeAudio")
        del document[audio_id]
        errors = self.check(name, document)
        self.assertTrue(
            any(
                "expected one VAEDecodeAudio, found 0" in error
                for error in errors
            ),
            errors,
        )

    def test_a_ui_document_is_rejected(self):
        name = "video_minimax_h3_t2v_20.json"
        errors = self.check(name, {"nodes": [], "links": []})
        self.assertTrue(any("expected API format" in error for error in errors))

    def test_a_wrong_lora_is_rejected(self):
        name = "video_minimax_h3_t2v_4.json"
        document = self.load(name)
        _lora_id, lora = self.node_of(document, "LoraLoaderModelOnly")
        lora["inputs"]["lora_name"] = verify_image.LORA_FL2V_8
        self.assertTrue(any("LoRA" in error
                            for error in self.check(name, document)))

    def test_preset_canvases_follow_the_audit_contract(self):
        """20-step is the 1344x768 audio baseline; 8-step keeps 544x960."""
        expected = {}
        for mode in ("t2v", "i2v", "r2v"):
            expected[f"video_minimax_h3_{mode}_20.json"] = (1344, 768)
            expected[f"video_minimax_h3_{mode}_8.json"] = (544, 960)
            expected[f"video_minimax_h3_{mode}_4.json"] = (768, 1344)
        found = {}
        for name in expected:
            document = self.load(name)
            h3 = [
                node
                for node in document.values()
                if node["class_type"] in (
                    "MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo",
                )
            ]
            self.assertEqual(len(h3), 1, name)
            found[name] = (
                h3[0]["inputs"]["width"], h3[0]["inputs"]["height"],
            )
        self.assertEqual(found, expected)

    def test_the_base_preset_must_not_load_a_lora(self):
        name = "video_minimax_h3_t2v_20.json"
        document = self.load(name)
        document["50"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": verify_image.LORA_FL2V_8,
                "strength_model": 1.0,
            },
        }
        self.assertTrue(any("must not load a LoRA" in error
                            for error in self.check(name, document)))

    def test_a_4step_fl2v_canvas_off_768p_is_rejected(self):
        name = "video_minimax_h3_i2v_4.json"
        document = self.load(name)
        _h3_id, h3 = self.node_of(document, "MiniMaxH3ImageToVideo")
        h3["inputs"]["width"] = 544
        errors = self.check(name, document)
        self.assertTrue(any("width 544 != 768" in error for error in errors))

    def test_the_legacy_savevideo_widgets_are_rejected(self):
        name = "video_minimax_h3_t2v_20.json"
        document = self.load(name)
        _save_id, save = self.node_of(document, "SaveVideo")
        save["inputs"]["format"] = ["auto", "auto"]
        self.assertTrue(any("SaveVideo format" in error
                            for error in self.check(name, document)))

    def test_the_nested_savevideo_dict_is_rejected(self):
        """The execute-level dict is not the API prompt encoding.

        ComfyUI rebuilds {"format": "auto", "codec": {"codec": "auto"}} from
        the flat keys ``format`` and ``format.codec``; a nested dict under
        ``format`` never matches the dynamic option and the queue call fails.
        """
        name = "video_minimax_h3_t2v_20.json"
        document = self.load(name)
        _save_id, save = self.node_of(document, "SaveVideo")
        save["inputs"]["format"] = {
            "format": "auto", "codec": {"codec": "auto"},
        }
        save["inputs"].pop("format.codec")
        self.assertTrue(any("flat dynamic option key" in error
                            for error in self.check(name, document)))

    def test_a_top_level_codec_is_rejected(self):
        name = "video_minimax_h3_t2v_20.json"
        document = self.load(name)
        _save_id, save = self.node_of(document, "SaveVideo")
        save["inputs"]["codec"] = "auto"
        self.assertTrue(any("top-level codec" in error
                            for error in self.check(name, document)))

    def test_a_stray_node_is_rejected(self):
        name = "video_minimax_h3_t2v_20.json"
        document = self.load(name)
        document["99"] = {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "res_multistep"},
        }
        self.assertTrue(any("not feeding SaveVideo" in error
                            for error in self.check(name, document)))

    def test_the_scheduler_must_use_the_lora_model(self):
        name = "video_minimax_h3_t2v_8.json"
        document = self.load(name)
        _scheduler_id, scheduler = self.node_of(document, "BasicScheduler")
        scheduler["inputs"]["model"] = ["1", 0]
        self.assertTrue(any("scheduler does not use the same model" in error
                            for error in self.check(name, document)))

    def test_t2v_must_not_have_input_images(self):
        name = "video_minimax_h3_t2v_20.json"
        document = self.load(name)
        _h3_id, h3 = self.node_of(document, "MiniMaxH3ImageToVideo")
        h3["inputs"]["first_frame"] = ["20", 0]
        document["20"] = {"class_type": "LoadImage", "inputs": {"image": ""}}
        self.assertTrue(any("T2V bakes input images" in error
                            for error in self.check(name, document)))


class WorkspaceAndWeightLayoutTest(unittest.TestCase):
    """Static image checks must fail on extra media and wrong weight layouts."""

    def make_workspace(self, root):
        """Build a fake /workspace that satisfies the composition contract."""
        comfyui = root / "ComfyUI"
        (comfyui / "input").mkdir(parents=True)
        (comfyui / "output").mkdir(parents=True)
        for relative in ("diffusion_models", "text_encoders", "vae", "loras"):
            (comfyui / "models" / relative).mkdir(parents=True)
        return comfyui

    def test_a_clean_workspace_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfyui = self.make_workspace(root)
            self.assertEqual(
                verify_image.check_workspace(
                    root, comfyui, WORKFLOWS_DIR,
                    contract=h3_profile.profile("lite"),
                ),
                [],
            )

    def test_input_image_and_extra_user_file_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfyui = self.make_workspace(root)
            write(comfyui / "input" / "example.png", b"png")
            write(comfyui / "user" / "default" / "notes.txt", b"x")
            errors = verify_image.check_workspace(
                root, comfyui, WORKFLOWS_DIR,
                contract=h3_profile.profile("lite"),
            )
            self.assertTrue(any("baked input files" in error
                                for error in errors))
            self.assertTrue(any("unexpected user files" in error
                                for error in errors))

    def test_a_missing_workflow_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfyui = self.make_workspace(root)
            workflows = Path(tmp) / "workflows"
            workflows.mkdir()
            errors = verify_image.check_workspace(
                root, comfyui, workflows,
                contract=h3_profile.profile("lite"),
            )
            self.assertTrue(any("missing workflow files" in error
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
            self.assertEqual(
                verify_image.check_weight_layout(
                    models,
                    expected={expected_file: len(content)},
                    weights=contract,
                ),
                [],
            )
            write(models / "vae/extra.safetensors", b"x")
            expected = {
                expected_file: len(content),
                "vae/extra.safetensors": 1,
            }
            self.assertEqual(
                verify_image.check_weight_layout(
                    models, expected=expected, weights=contract
                ),
                [],
            )
            write(models / "vae/unexpected.safetensors", b"x")
            errors = verify_image.check_weight_layout(
                models, expected=expected, weights=contract
            )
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
            self.assertEqual(
                verify_image.check_weight_layout(
                    models,
                    expected={relative: len(content)},
                    weights=contract,
                ),
                [],
            )
            write(models / f"{relative}.part00", content)
            errors = verify_image.check_weight_layout(
                models,
                expected={
                    relative: len(content),
                    f"{relative}.part00": len(content),
                },
                weights=contract,
            )
            self.assertTrue(any("must be a full file" in error
                                for error in errors))
            (models / relative).unlink()
            errors = verify_image.check_weight_layout(
                models,
                expected={f"{relative}.part00": len(content)},
                weights=contract,
            )
            self.assertTrue(any("missing full file" in error
                                for error in errors))

    def test_the_shipped_contract_sums_to_the_expected_total(self):
        full = h3_profile.profile("full")
        lite = h3_profile.profile("lite")
        total = sum(size for size, _sha, _parts in full.weights.values())
        self.assertEqual(total, full.total_weight_bytes)
        self.assertEqual(total, 80_323_193_368)
        self.assertEqual(len(full.weights), 9)
        self.assertEqual(len(full.weight_files), 16)
        self.assertEqual(
            sum(
                1 for _size, _sha, parts in full.weights.values()
                if parts is not None
            ),
            3,
        )
        lite_total = sum(
            size for size, _sha, _parts in lite.weights.values()
        )
        self.assertEqual(lite_total, lite.total_weight_bytes)
        self.assertEqual(lite_total, 55_440_427_752)
        self.assertEqual(len(lite.weights), 6)
        self.assertEqual(len(lite.weight_files), 11)

    def test_the_layout_contract_matches_the_weight_contract(self):
        full = h3_profile.profile("full")
        expected = {}
        for relative, (size, _sha, parts) in full.weights.items():
            if parts is None:
                expected[relative] = size
            else:
                for index, part_size in enumerate(parts):
                    expected[f"{relative}.part{index:02d}"] = part_size
        self.assertEqual(expected, verify_image.WEIGHT_FILES)
        self.assertEqual(expected, full.weight_files)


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
        """Publish a manifest under a tag, content-addressed like a registry."""
        body = json.dumps(
            manifest, sort_keys=True, separators=(",", ":")
        ).encode()
        digest = "sha256:" + hashlib.sha256(body).hexdigest()
        self.images[digest] = manifest
        self.tags[tag] = digest
        self.published.append(tag)
        return digest


# Compressed OCI blob sizes, as a registry reports them in layer descriptors.
# They are deliberately different from the raw safetensors totals that
# verify_weights.py and verify_image.py check after extraction.
FL2VA_LAYERS = (4_512_345_678, 4_601_234_567, 2_045_678_901)
TE_LAYERS = (4_712_345_678, 4_801_234_567, 4_890_123_456, 801_234_567)
VAE_LAYERS = (1_987_654_321,)
LORA_LAYERS = (1_876_543_210,)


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
        "loras_tag": "minimax-h3-loras",
        "loras_digest": sha("loras"),
        "target_tag": "minimax-h3-v1",
        "expected_target_digest": None,
        "check_only": False,
        "verify_target": False,
        "replace_tag": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def fake_registry():
    """Build a registry with one runtime and five compressed weight groups."""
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
    registry.add_image(args.loras_tag, LORA_LAYERS)
    for field, tag in (
        ("runtime", args.runtime_tag),
        ("fl2va", args.fl2va_tag),
        ("ref2va", args.ref2va_tag),
        ("te", args.te_tag),
        ("vae", args.vae_tag),
        ("loras", args.loras_tag),
    ):
        setattr(args, f"{field}_digest", registry.tags[tag])
    return registry, args


class MergeCompositionTest(unittest.TestCase):
    """The final manifest must append exactly the twelve weight layers."""

    def test_combined_appends_runtime_then_weights(self):
        registry, args = fake_registry()
        document = merge_mod.combined(registry, args)
        weights = [
            layer
            for group in document["groups"]
            for layer in group[0]
        ]
        self.assertEqual(len(weights), 12)
        self.assertEqual(
            [layer["size"] for layer in weights],
            [
                *FL2VA_LAYERS, *FL2VA_LAYERS, *TE_LAYERS, *VAE_LAYERS,
                *LORA_LAYERS,
            ],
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
            sum([
                *FL2VA_LAYERS, *FL2VA_LAYERS, *TE_LAYERS, *VAE_LAYERS,
                *LORA_LAYERS,
            ]),
        )
        self.assertNotEqual(compressed, 72_498_421_376)
        self.assertNotEqual(
            compressed, h3_profile.profile("full").total_weight_bytes
        )
        self.assertEqual(len(document["layers"]), 4 + 12)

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

    def test_replace_tag_replaces_a_ghost_candidate_only(self):
        registry, args = fake_registry()
        args.target_tag = "minimax-h3-v1-candidate"
        registry.tags[args.target_tag] = sha("ghost")
        args.replace_tag = True
        merge_mod.merge_minimax(registry, args)
        self.assertEqual(registry.published, ["minimax-h3-v1-candidate"])

    def test_replace_tag_is_refused_for_the_final_tag(self):
        registry, args = fake_registry()
        registry.tags[args.target_tag] = sha("ghost")
        args.replace_tag = True
        with self.assertRaisesRegex(RuntimeError, "candidate"):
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


class PromoteManifestTest(unittest.TestCase):
    """Promotion may only move the final tag onto the verified manifest."""

    def candidate_registry(self):
        """Publish a candidate manifest and retarget the arguments."""
        registry, args = fake_registry()
        args.target_tag = "minimax-h3-v1-candidate"
        merge_mod.merge_minimax(registry, args)
        candidate = registry.tags[args.target_tag]
        args.target_tag = "minimax-h3-v1"
        args.expected_target_digest = candidate
        return registry, args, candidate

    def test_promote_publishes_the_verified_manifest(self):
        registry, args, candidate = self.candidate_registry()
        digest = merge_mod.promote(registry, args)
        self.assertEqual(digest, candidate)
        self.assertEqual(registry.tags[args.target_tag], candidate)
        self.assertIn(args.target_tag, registry.published)

    def test_promote_replaces_an_older_final_tag(self):
        registry, args, candidate = self.candidate_registry()
        registry.tags[args.target_tag] = sha("rollback-digest")
        digest = merge_mod.promote(registry, args)
        self.assertEqual(digest, candidate)
        self.assertEqual(registry.tags[args.target_tag], candidate)

    def test_promote_refuses_a_different_digest(self):
        registry, args, _candidate = self.candidate_registry()
        args.expected_target_digest = sha("not-the-verified-manifest")
        registry.tags[args.target_tag] = sha("rollback-digest")
        with self.assertRaisesRegex(RuntimeError, "refusing to move"):
            merge_mod.promote(registry, args)
        self.assertEqual(registry.tags[args.target_tag], sha("rollback-digest"))

    def test_promote_is_idempotent_when_the_tag_is_already_right(self):
        registry, args, candidate = self.candidate_registry()
        registry.tags[args.target_tag] = candidate
        before = list(registry.published)
        digest = merge_mod.promote(registry, args)
        self.assertEqual(digest, candidate)
        self.assertEqual(registry.published, before)

    def test_promote_refuses_latest(self):
        registry, args, _candidate = self.candidate_registry()
        args.target_tag = "latest"
        with self.assertRaisesRegex(RuntimeError, "latest"):
            merge_mod.promote(registry, args)

    def test_promote_refuses_a_malformed_expected_digest(self):
        registry, args, _candidate = self.candidate_registry()
        args.expected_target_digest = "sha256:abc"
        with self.assertRaisesRegex(RuntimeError, "expected-target-digest"):
            merge_mod.promote(registry, args)


class VerifyPublishedManifestTest(unittest.TestCase):
    """Recovery verification must be read-only and exact."""

    def published_registry(self):
        """Return a published fake with 21 runtime and 12 weight layers."""
        registry = FakeRegistry()
        args = merge_args()
        registry.add_image(
            args.runtime_tag, (512_345_678,) * 20, base_size=5
        )
        registry.add_image(args.fl2va_tag, FL2VA_LAYERS)
        registry.add_image(args.ref2va_tag, FL2VA_LAYERS)
        registry.add_image(args.te_tag, TE_LAYERS)
        registry.add_image(args.vae_tag, VAE_LAYERS)
        registry.add_image(args.loras_tag, LORA_LAYERS)
        for field, tag in (
            ("runtime", args.runtime_tag),
            ("fl2va", args.fl2va_tag),
            ("ref2va", args.ref2va_tag),
            ("te", args.te_tag),
            ("vae", args.vae_tag),
            ("loras", args.loras_tag),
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

    def test_verify_published_accepts_a_pre_label_full_profile_manifest(self):
        """A pre-label Full image keeps its recovery path."""
        registry, args = self.published_registry()
        manifest = registry.manifest(registry.tags[args.target_tag])
        config = registry.config(manifest)
        labels = config["config"]["Labels"]
        labels.pop(h3_profile.PROFILE_LABEL)
        # Re-store the pre-label config under its own digest, as a real
        # manifest published before the profile label existed would.
        config_bytes = json.dumps(config, sort_keys=True).encode()
        config_digest = "sha256:" + hashlib.sha256(config_bytes).hexdigest()
        registry.configs[config_digest] = config
        registry.blobs.add(config_digest)
        manifest["config"]["digest"] = config_digest
        manifest["config"]["size"] = len(config_bytes)
        registry.put_manifest(args.target_tag, manifest)
        args.expected_target_digest = registry.tags[args.target_tag]
        self.assertEqual(
            merge_mod.verify_published(registry, args),
            args.expected_target_digest,
        )
        args.profile = "lite"
        with self.assertRaisesRegex(
            RuntimeError, "only the pre-label full image may omit it"
        ):
            merge_mod.verify_published(registry, args)

    def test_verify_published_rejects_a_different_digest(self):
        registry, args = self.published_registry()
        args.expected_target_digest = sha("moved")
        with self.assertRaisesRegex(RuntimeError, "expected"):
            merge_mod.verify_published(registry, args)

    def test_verify_published_rejects_a_non_33_layer_manifest(self):
        registry, args = fake_registry()
        merge_mod.merge_minimax(registry, args)
        with self.assertRaisesRegex(RuntimeError, "expected 33"):
            merge_mod.verify_published(registry, args)

    def test_resolve_digests_pins_missing_groups_from_tags(self):
        registry, args = fake_registry()
        for field in ("runtime", "fl2va", "ref2va", "te", "vae", "loras"):
            setattr(args, f"{field}_digest", None)
        merge_mod.resolve_digests(registry, args)
        for field, tag in (
            ("runtime", args.runtime_tag),
            ("fl2va", args.fl2va_tag),
            ("ref2va", args.ref2va_tag),
            ("te", args.te_tag),
            ("vae", args.vae_tag),
            ("loras", args.loras_tag),
        ):
            self.assertEqual(
                getattr(args, f"{field}_digest"), registry.tags[tag]
            )

    def test_the_merged_config_carries_the_provenance_labels(self):
        registry, args = fake_registry()
        document = merge_mod.combined(registry, args)
        labels = document["config"]["config"]["Labels"]
        self.assertEqual(labels, merge_mod.group_labels(args))
        self.assertEqual(
            labels["dev.slaid098.minimax-h3.runtime"], args.runtime_digest
        )
        self.assertEqual(
            labels["dev.slaid098.minimax-h3.loras"], args.loras_digest
        )

    def test_labels_keep_the_image_verifiable_after_tag_cleanup(self):
        registry, args = self.published_registry()
        expected = args.expected_target_digest
        for tag in (
            args.runtime_tag, args.fl2va_tag, args.ref2va_tag,
            args.te_tag, args.vae_tag, args.loras_tag,
        ):
            registry.tags.pop(tag)
        for field in ("runtime", "fl2va", "ref2va", "te", "vae", "loras"):
            setattr(args, f"{field}_digest", None)
        merge_mod.resolve_published_digests(registry, args)
        self.assertTrue(args.tags_optional)
        digest = merge_mod.verify_published(registry, args)
        self.assertEqual(digest, expected)

    def test_a_pinned_tag_that_moved_is_still_refused_in_recovery(self):
        registry, args = self.published_registry()
        registry.tags[args.te_tag] = sha("moved")
        for field in ("runtime", "fl2va", "ref2va", "te", "vae", "loras"):
            setattr(args, f"{field}_digest", None)
        merge_mod.resolve_published_digests(registry, args)
        with self.assertRaisesRegex(RuntimeError, "now points to"):
            merge_mod.verify_published(registry, args)


def version(version_id, name, tags):
    """Build a package version payload."""
    return {
        "id": version_id,
        "name": name,
        "metadata": {"container": {"tags": tags}},
    }


class RegroupPublishedTest(unittest.TestCase):
    """A runtime-only rebuild must reuse the published weight bytes exactly."""

    def published_image(self):
        """Publish one merged fake with 21 runtime and 12 weight layers."""
        registry = FakeRegistry()
        args = merge_args()
        registry.add_image(
            args.runtime_tag, (512_345_678,) * 20, base_size=5
        )
        registry.add_image(args.fl2va_tag, FL2VA_LAYERS)
        registry.add_image(args.ref2va_tag, FL2VA_LAYERS)
        registry.add_image(args.te_tag, TE_LAYERS)
        registry.add_image(args.vae_tag, VAE_LAYERS)
        registry.add_image(args.loras_tag, LORA_LAYERS)
        for field, tag in (
            ("runtime", args.runtime_tag),
            ("fl2va", args.fl2va_tag),
            ("ref2va", args.ref2va_tag),
            ("te", args.te_tag),
            ("vae", args.vae_tag),
            ("loras", args.loras_tag),
        ):
            setattr(args, f"{field}_digest", registry.tags[tag])
        merge_mod.merge_minimax(registry, args)
        args.expected_target_digest = registry.tags[args.target_tag]
        # Cleanup deletes the temporary group tags after promotion; the merged
        # image keeps referencing their layer blobs.
        for spec in merge_mod.group_specs():
            registry.tags.pop(spec.tag, None)
        return registry, args

    def merged_document(self, registry, args, group_digests):
        """Recompose the merged document from explicit group digests."""
        for field, digest in group_digests.items():
            setattr(args, f"{field}_digest", digest)
        return merge_mod.combined(registry, args)

    def test_regroup_reuses_the_published_weight_layers_exactly(self):
        registry, args = self.published_image()
        source = args.expected_target_digest
        source_manifest = registry.manifest(source)
        source_config = registry.config(source_manifest)
        groups = regroup_published.publish_groups(registry, source)
        self.assertEqual(
            sorted(groups), sorted(spec.key for spec in merge_mod.group_specs())
        )
        for spec in merge_mod.group_specs():
            self.assertEqual(registry.tags[spec.tag], groups[spec.key])
        document = self.merged_document(registry, args, groups)
        self.assertEqual(len(document["layers"]), 33)
        self.assertEqual(
            document["layers"][-12:], source_manifest["layers"][-12:]
        )
        self.assertEqual(
            document["config"]["rootfs"]["diff_ids"][-12:],
            source_config["rootfs"]["diff_ids"][-12:],
        )
        self.assertEqual(
            merge_mod.compose_manifest(document)[2],
            merge_mod.compose_manifest(document)[2],
        )

    def test_regroup_publishes_only_configs_not_layer_blobs(self):
        registry, args = self.published_image()
        before = len(registry.uploads)
        regroup_published.publish_groups(registry, args.expected_target_digest)
        self.assertEqual(len(registry.uploads) - before, 5)

    def test_regroup_refuses_an_unexpected_layer_count(self):
        registry, args = fake_registry()
        merge_mod.merge_minimax(registry, args)
        document = registry.manifest(registry.tags[args.target_tag])
        document["layers"] = document["layers"][:-1]
        with self.assertRaisesRegex(RuntimeError, "layers"):
            regroup_published.group_slices(
                document, registry.config(document)
            )

    def test_regroup_refuses_to_overwrite_a_group_tag(self):
        registry, args = self.published_image()
        registry.tags[merge_mod.group_specs()[0].tag] = sha("taken")
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            regroup_published.publish_groups(
                registry, args.expected_target_digest
            )

    def test_group_document_rejects_mismatched_slices(self):
        _spec = merge_mod.group_specs()[0]
        with self.assertRaisesRegex(RuntimeError, "expected"):
            regroup_published.group_document(
                _spec, [], [], [],
            )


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
            version(4, "sha256:candidate", ["minimax-h3-v1-candidate"]),
            version(5, "sha256:loras", ["minimax-h3-loras"]),
        ]

    def test_temp_tags_cover_every_weight_group_and_the_candidate(self):
        self.assertEqual(len(cleanup.TEMP_TAGS), 7)
        for tag in (
            "minimax-h3-runtime",
            "minimax-h3-fl2va",
            "minimax-h3-ref2va",
            "minimax-h3-te",
            "minimax-h3-vae",
            "minimax-h3-loras",
            "minimax-h3-v1-candidate",
        ):
            self.assertIn(tag, cleanup.TEMP_TAGS)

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
        versions.append(version(6, "sha256:final2", [cleanup.FINAL_TAG]))
        with self.assertRaisesRegex(cleanup.CleanupError, "at most one"):
            self.state(versions)
        versions = self.base_versions()
        versions.append(version(7, "sha256:ltx2", [cleanup.PRESERVED_TAG]))
        with self.assertRaisesRegex(cleanup.CleanupError, "exactly one"):
            self.state(versions)

    def test_final_with_extra_tags_is_refused(self):
        versions = self.base_versions()
        versions[0] = version(1, "sha256:final", [cleanup.FINAL_TAG, "x"])
        with self.assertRaisesRegex(cleanup.CleanupError, "expected exactly"):
            self.state(versions)

    def test_latest_and_shared_ids_are_refused(self):
        versions = self.base_versions()
        versions.append(version(8, "sha256:latest", ["latest"]))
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
            version(9, "sha256:moved", ["minimax-h3-runtime"]),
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

    def test_only_tag_cleanup_keeps_the_weight_group_tags(self):
        before = self.base_versions()
        after = [item for item in before if item["id"] != 4]
        calls = []
        with mock.patch.object(
            cleanup, "load_versions",
            side_effect=[before, before, after],
        ), mock.patch.object(
            cleanup,
            "api_call",
            side_effect=lambda method, path: calls.append((method, path)),
        ):
            deleted = cleanup.cleanup_tag("minimax-h3-v1-candidate")
        self.assertEqual(deleted, ["minimax-h3-v1-candidate"])
        self.assertEqual(
            calls,
            [("DELETE",
              "/users/slaid099/packages/container/video-gen-2/versions/4")],
        )

    def test_only_tag_refuses_a_foreign_tag(self):
        with self.assertRaisesRegex(cleanup.CleanupError, "refusing"):
            cleanup.cleanup_tag("minimax-h3-v1")
        with self.assertRaisesRegex(cleanup.CleanupError, "refusing"):
            cleanup.cleanup_tag("latest")

    def test_check_never_deletes_and_reports_the_state(self):
        calls = []
        with mock.patch.object(
            cleanup, "load_versions", return_value=self.base_versions()
        ), mock.patch.object(
            cleanup,
            "api_call",
            side_effect=lambda method, path: calls.append((method, path)),
        ):
            present = cleanup.check_access()
        self.assertEqual(calls, [])
        self.assertEqual(
            present,
            ["minimax-h3-runtime", "minimax-h3-loras", "minimax-h3-v1-candidate"],
        )

    def test_check_still_applies_the_preconditions(self):
        versions = self.base_versions()
        versions.append(version(9, "sha256:latest", ["latest"]))
        with mock.patch.object(cleanup, "load_versions", return_value=versions):
            with self.assertRaisesRegex(cleanup.CleanupError, "latest"):
                cleanup.check_access()

    def test_assert_absent_accepts_a_clean_package(self):
        versions = self.base_versions()[:2]
        with mock.patch.object(cleanup, "load_versions", return_value=versions):
            cleanup.assert_absent()

    def test_assert_absent_refuses_a_leftover_temporary_version(self):
        versions = self.base_versions()
        with mock.patch.object(cleanup, "load_versions", return_value=versions):
            with self.assertRaisesRegex(
                cleanup.CleanupError, "cleanup_only=true"
            ):
                cleanup.assert_absent()

    def test_assert_absent_refuses_latest_even_without_temp_tags(self):
        versions = self.base_versions()[:2]
        versions.append(version(9, "sha256:latest", ["latest"]))
        with mock.patch.object(cleanup, "load_versions", return_value=versions):
            with self.assertRaisesRegex(cleanup.CleanupError, "latest"):
                cleanup.assert_absent()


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


class LiveSchemaCheckTest(unittest.TestCase):
    """The live checks stay strict unless the parts-only mode is asked for."""

    @staticmethod
    def response(payload):
        """Return a minimal urlopen response with JSON bytes."""
        return mock.Mock(read=lambda: json.dumps(payload).encode())

    def urlopen(self, url, timeout=None):
        """Answer system_stats and every object_info query."""
        if url.endswith("/system_stats"):
            return self.response({"system": {"comfyui_version": "0.47.4"}})
        node = url.rsplit("/", 1)[-1]
        return self.response({node: {"input": {}}})

    def run_main(self, module, argv):
        """Run one helper's main with a fake HTTP layer and argv."""
        with mock.patch.object(
            module.urllib.request, "urlopen", side_effect=self.urlopen
        ), mock.patch.object(sys, "argv", ["prog", *argv]):
            return module.main()

    def test_preflight_requires_models_unless_the_flag_is_set(self):
        with mock.patch.object(preflight, "check_schema", return_value=[]), \
                mock.patch.object(
                    preflight, "check_models", return_value=["model missing"]
                ):
            self.assertEqual(self.run_main(preflight, []), 1)
            self.assertEqual(
                self.run_main(preflight, ["--skip-models"]), 0
            )

    def test_model_filename_options_can_be_skipped_for_parts(self):
        info = {
            "UNETLoader": {"input": {"required": {
                "unet_name": [["other.safetensors"]],
                "weight_dtype": [["default"]],
            }}},
            "SaveVideo": {"input": {"required": {
                "format": [["auto"]],
            }}},
        }
        document = {
            "1": {"class_type": "UNETLoader", "inputs": {
                "unet_name": "model.safetensors",
                "weight_dtype": "default",
            }},
            "2": {"class_type": "SaveVideo", "inputs": {
                "format": "auto",
                "format.codec": "auto",
            }},
        }
        strict = validate_workflows.validate_document(document, info, "t.json")
        self.assertTrue(
            any("is not an option" in error for error in strict), strict
        )
        relaxed = validate_workflows.validate_document(
            document, info, "t.json", check_filenames=False,
        )
        self.assertEqual(relaxed, [])


class ProfileContractTest(unittest.TestCase):
    """The Full and Lite contracts are the single source for every helper."""

    def read(self, name):
        """Read one build asset."""
        return (BUILD_DIR / name).read_text()

    def lite_registry(self):
        """Return a fake registry and arguments for the Lite contract."""
        registry = FakeRegistry()
        args = merge_args(
            profile="lite",
            runtime_tag="minimax-h3-lite-runtime",
            fl2va_tag="minimax-h3-lite-fl2va",
            ref2va_tag="minimax-h3-lite-ref2va",
            ref2va_digest=None,
            te_tag="minimax-h3-lite-te",
            vae_tag="minimax-h3-lite-vae",
            loras_tag="minimax-h3-lite-loras",
            target_tag="minimax-h3-lite-v1",
        )
        registry.add_image(
            args.runtime_tag, (512_345_678,) * 20, base_size=5
        )
        for tag, layers in (
            (args.fl2va_tag, FL2VA_LAYERS),
            (args.te_tag, TE_LAYERS),
            (args.vae_tag, VAE_LAYERS),
            (args.loras_tag, LORA_LAYERS),
        ):
            registry.add_image(tag, layers)
        for field, tag in (
            ("runtime", args.runtime_tag),
            ("fl2va", args.fl2va_tag),
            ("te", args.te_tag),
            ("vae", args.vae_tag),
            ("loras", args.loras_tag),
        ):
            setattr(args, f"{field}_digest", registry.tags[tag])
        return registry, args

    def published_lite(self):
        """Publish the fake Lite manifest and pin its digest."""
        registry, args = self.lite_registry()
        merge_mod.merge_minimax(registry, args)
        args.expected_target_digest = registry.tags[args.target_tag]
        return registry, args

    def test_profile_contracts_have_the_required_counts_and_totals(self):
        full = h3_profile.profile("full")
        lite = h3_profile.profile("lite")
        self.assertEqual(len(full.workflows), 9)
        self.assertEqual(len(full.weight_files), 16)
        self.assertEqual(full.weight_layers, 12)
        self.assertEqual(full.total_layers, 33)
        self.assertEqual(full.total_weight_bytes, 80_323_193_368)
        self.assertEqual(len(lite.workflows), 6)
        self.assertEqual(len(lite.weight_files), 11)
        self.assertEqual(lite.weight_layers, 9)
        self.assertEqual(lite.total_layers, 30)
        self.assertEqual(lite.total_weight_bytes, 55_440_427_752)
        self.assertEqual(h3_profile.profile().name, "full")
        self.assertEqual(full.runtime_tag, "minimax-h3-runtime")
        self.assertEqual(lite.final_tag, "minimax-h3-lite-v1")
        self.assertEqual(verify_image.WEIGHT_FILES, full.weight_files)
        self.assertEqual(verify_weights.EXPECTED, full.weights)
        self.assertEqual(merge_mod.EXPECTED_TOTAL_LAYERS, 33)
        self.assertEqual(merge_mod.EXPECTED_WEIGHT_LAYERS, 12)
        self.assertEqual(len(cleanup.TEMP_TAGS), 7)

    def test_lite_profile_excludes_the_r2v_weights_and_workflows(self):
        lite = h3_profile.profile("lite")
        weights = set(lite.weights)
        self.assertNotIn(f"diffusion_models/{h3_profile.REF2VA}", weights)
        self.assertNotIn(f"loras/{h3_profile.LORA_REF2V_4}", weights)
        self.assertNotIn(f"loras/{h3_profile.LORA_REF2V_8}", weights)
        for kept in (
            f"diffusion_models/{h3_profile.FL2VA}",
            f"text_encoders/{h3_profile.TEXT_ENCODER}",
            f"vae/{h3_profile.VIDEO_VAE}",
            f"vae/{h3_profile.AUDIO_VAE}",
            f"loras/{h3_profile.LORA_FL2V_8}",
            f"loras/{h3_profile.LORA_FL2V_4}",
        ):
            self.assertIn(kept, weights)
        self.assertEqual(
            set(live for live in h3_profile.R2V_WORKFLOWS)
            & set(lite.workflows),
            set(),
        )

    def test_profile_common_workflows_are_single_copies_byte_for_byte(self):
        full = h3_profile.profile("full")
        lite = h3_profile.profile("lite")
        common = list(h3_profile.COMMON_WORKFLOWS)
        self.assertEqual(list(full.workflows)[:len(common)], common)
        self.assertEqual(list(lite.workflows), common)
        digests = {}
        for name in common:
            path = WORKFLOWS_DIR / name
            self.assertTrue(path.is_file(), name)
            self.assertFalse((R2V_WORKFLOWS_DIR / name).exists(), name)
            # A second copy anywhere under build/ would let the profiles drift.
            copies = sorted(
                candidate
                for candidate in (BUILD_DIR / "workflows").rglob(name)
            )
            self.assertEqual(copies, [path], name)
            digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(len(digests), 6)
        dockerfile = self.read("Dockerfile")
        self.assertEqual(
            dockerfile.count(
                "workflows/api/ /opt/h3/workflows/"
            ),
            1,
        )
        # Both profiles start from that one COPY; Full only adds the R2V
        # documents from their own directory, so the six common bytes are the
        # same files in both images.
        self.assertLess(
            dockerfile.index("workflows/api/ /opt/h3/workflows/"),
            dockerfile.index("workflows/api-r2v/ /opt/h3/workflows-r2v/"),
        )
        self.assertNotIn("workflows-lite", dockerfile)
        self.assertNotIn("workflows-full", dockerfile)
        self.assertEqual(
            len(list(WORKFLOWS_DIR.glob("*.json"))), 6
        )
        self.assertEqual(
            len(list(R2V_WORKFLOWS_DIR.glob("*.json"))), 3
        )

    def test_lite_profile_check_passes_on_the_six_workflow_set(self):
        self.assertEqual(
            verify_image.check_workflows(
                WORKFLOWS_DIR, h3_profile.profile("lite")
            ),
            [],
        )

    def test_lite_profile_check_rejects_the_nine_workflow_set(self):
        errors = verify_image.check_workflow_sources(
            [WORKFLOWS_DIR, R2V_WORKFLOWS_DIR],
            h3_profile.profile("lite"),
        )
        self.assertTrue(
            any("unexpected workflow files" in error for error in errors),
            errors,
        )
        self.assertTrue(
            any("r2v" in error for error in errors), errors
        )

    def test_full_profile_check_passes_across_the_split_sources(self):
        self.assertEqual(
            verify_image.check_workflow_sources(
                [WORKFLOWS_DIR, R2V_WORKFLOWS_DIR],
                h3_profile.profile("full"),
            ),
            [],
        )

    def test_full_profile_check_rejects_the_six_workflow_set(self):
        errors = verify_image.check_workflows(
            WORKFLOWS_DIR, h3_profile.profile("full")
        )
        self.assertTrue(
            any("missing workflow files" in error for error in errors),
            errors,
        )

    def test_lite_profile_rejects_foreign_weight_files(self):
        lite = h3_profile.profile("lite")
        full = h3_profile.profile("full")
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            foreign = [
                f"diffusion_models/{h3_profile.REF2VA}.part00",
                f"loras/{h3_profile.LORA_REF2V_4}",
                f"loras/{h3_profile.LORA_REF2V_8}",
            ]
            for relative in foreign:
                write(models / relative, b"x")
            errors = verify_weights.check_unexpected(models, lite.weights)
            self.assertEqual(len(errors), len(foreign), errors)
            self.assertTrue(
                all("unexpected weight file" in error for error in errors)
            )
            self.assertEqual(
                verify_weights.check_unexpected(models, full.weights), []
            )

    def test_profile_marker_and_label_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "profile"
            with self.assertRaises(h3_profile.ProfileError):
                h3_profile.resolve_profile(
                    "lite", marker_path=marker, require_marker=True
                )
            marker.write_text("lite\n")
            self.assertEqual(
                h3_profile.resolve_profile(
                    None, marker_path=marker, require_marker=True
                ).name,
                "lite",
            )
            with self.assertRaises(h3_profile.ProfileError):
                h3_profile.resolve_profile(
                    "full", marker_path=marker, require_marker=True
                )
            marker.write_text("unknown\n")
            with self.assertRaises(h3_profile.ProfileError):
                h3_profile.read_marker(marker)
        self.assertEqual(
            h3_profile.require_matching_label(
                None, h3_profile.profile("full")
            ).name,
            "full",
        )
        with self.assertRaises(h3_profile.ProfileError):
            h3_profile.require_matching_label(
                "lite", h3_profile.profile("full")
            )
        self.assertEqual(
            h3_profile.require_matching_label(
                "lite", h3_profile.profile("lite")
            ).name,
            "lite",
        )

    def test_lite_profile_merge_appends_only_its_nine_layers(self):
        registry, args = self.lite_registry()
        document = merge_mod.combined(registry, args)
        specs = merge_mod.group_specs(args)
        self.assertEqual(
            [spec.key for spec in specs], ["fl2va", "te", "vae", "loras"]
        )
        self.assertEqual(
            sum(len(group[0]) for group in document["groups"]), 9
        )
        self.assertEqual(len(document["layers"]), 30)
        labels = document["config"]["config"]["Labels"]
        self.assertEqual(labels[h3_profile.PROFILE_LABEL], "lite")
        self.assertNotIn("dev.slaid098.minimax-h3.ref2va", labels)
        merge_mod.merge_minimax(registry, args)
        args.expected_target_digest = registry.tags[args.target_tag]
        self.assertEqual(
            merge_mod.verify_published(registry, args),
            args.expected_target_digest,
        )

    def test_lite_profile_refuses_to_publish_the_full_final_tag(self):
        registry, args = self.lite_registry()
        args.target_tag = "minimax-h3-v1"
        with self.assertRaisesRegex(RuntimeError, "from the lite profile"):
            merge_mod.merge_minimax(registry, args)
        self.assertEqual(registry.published, [])

    def test_profile_cross_check_rejects_a_published_foreign_image(self):
        registry, args = self.published_lite()
        registry.add_image("minimax-h3-lite-ref2va", FL2VA_LAYERS)
        full_args = merge_args(
            profile="full",
            target_tag=args.target_tag,
            runtime_tag="minimax-h3-lite-runtime",
            fl2va_tag="minimax-h3-lite-fl2va",
            ref2va_tag="minimax-h3-lite-ref2va",
            ref2va_digest=registry.tags["minimax-h3-lite-ref2va"],
            te_tag="minimax-h3-lite-te",
            vae_tag="minimax-h3-lite-vae",
            loras_tag="minimax-h3-lite-loras",
        )
        for field in ("runtime", "fl2va", "te", "vae", "loras"):
            tag = getattr(full_args, f"{field}_tag")
            setattr(full_args, f"{field}_digest", registry.tags[tag])
        with self.assertRaisesRegex(RuntimeError, "contradicts"):
            merge_mod.verify_published(registry, full_args)
        with self.assertRaisesRegex(
            verify_published.VerificationError, "expected 33 for full"
        ):
            verify_published.load_published(
                registry, args.target_tag, profile="full"
            )
        full_test = VerifyPublishedManifestTest()
        full_registry, full_published = full_test.published_registry()
        lite_args = merge_args(
            profile="lite",
            target_tag=full_published.target_tag,
        )
        for field in ("runtime", "fl2va", "te", "vae", "loras"):
            tag = getattr(lite_args, f"{field}_tag")
            setattr(lite_args, f"{field}_digest", full_registry.tags[tag])
        with self.assertRaisesRegex(RuntimeError, "contradicts"):
            merge_mod.verify_published(full_registry, lite_args)
        with self.assertRaisesRegex(
            verify_published.VerificationError, "expected 30 for lite"
        ):
            verify_published.load_published(
                full_registry, full_published.target_tag, profile="lite"
            )

    def test_profile_regroup_slices_the_lite_weight_layers(self):
        registry, args = self.published_lite()
        source = registry.tags[args.target_tag]
        source_manifest = registry.manifest(source)
        source_config = registry.config(source_manifest)
        for spec in h3_profile.profile("lite").groups:
            registry.tags.pop(spec.tag, None)
        groups = regroup_published.publish_groups(
            registry, source, profile="lite"
        )
        self.assertEqual(
            sorted(groups), ["fl2va", "loras", "te", "vae"]
        )
        for spec in h3_profile.profile("lite").groups:
            self.assertEqual(registry.tags[spec.tag], groups[spec.key])
            setattr(args, f"{spec.key}_digest", groups[spec.key])
        document = merge_mod.combined(registry, args)
        self.assertEqual(len(document["layers"]), 30)
        self.assertEqual(
            document["layers"][-9:], source_manifest["layers"][-9:]
        )
        self.assertEqual(
            document["config"]["rootfs"]["diff_ids"][-9:],
            source_config["rootfs"]["diff_ids"][-9:],
        )
        with self.assertRaisesRegex(RuntimeError, "contradicts"):
            regroup_published.publish_groups(
                registry, source, profile="full"
            )

    def test_profile_cleanup_tags_never_satisfy_the_other_profile(self):
        lite = h3_profile.profile("lite")
        full = h3_profile.profile("full")
        with self.assertRaises(cleanup.CleanupError):
            cleanup.cleanup_tag(
                "minimax-h3-v1-candidate", selected=lite
            )
        with self.assertRaises(cleanup.CleanupError):
            cleanup.cleanup_tag(
                "minimax-h3-lite-v1-candidate", selected=full
            )
        full_versions = [
            version(1, "sha256:final", ["minimax-h3-v1"]),
            version(2, "sha256:ltx", [cleanup.PRESERVED_TAG]),
            version(3, "sha256:runtime", ["minimax-h3-runtime"]),
            version(4, "sha256:candidate", ["minimax-h3-v1-candidate"]),
        ]
        with mock.patch.object(
            cleanup, "load_versions", return_value=full_versions
        ):
            self.assertEqual(
                cleanup.cleanup(require_final=False, selected=lite), []
            )
        lite_versions = [
            version(10, "sha256:lite-final", ["minimax-h3-lite-v1"]),
            version(2, "sha256:ltx", [cleanup.PRESERVED_TAG]),
            version(11, "sha256:lite-runtime", ["minimax-h3-lite-runtime"]),
        ]
        with mock.patch.object(
            cleanup, "load_versions", return_value=lite_versions
        ):
            self.assertEqual(
                cleanup.cleanup(require_final=False, selected=full), []
            )
        state = cleanup.preconditions(
            lite_versions, require_final=False, selected=full
        )
        self.assertIsNone(state.final_id)
        with self.assertRaisesRegex(cleanup.CleanupError, "found 0"):
            cleanup.preconditions(
                lite_versions, require_final=True, selected=full
            )

    def test_profile_build_assets_select_the_baked_contract(self):
        dockerfile = self.read("Dockerfile")
        self.assertIn("ARG H3_PROFILE=full", dockerfile)
        self.assertIn(
            'LABEL dev.slaid098.minimax-h3.profile="$H3_PROFILE"',
            dockerfile,
        )
        self.assertIn("> /opt/h3/profile", dockerfile)
        self.assertIn(
            "full) cp /opt/h3/workflows-r2v/*.json /opt/h3/workflows/ ;;",
            dockerfile,
        )
        self.assertIn("lite) ;;", dockerfile)
        self.assertIn('--profile "$H3_PROFILE" --require-marker', dockerfile)
        loras = self.read("Dockerfile.loras")
        self.assertIn("ARG H3_PROFILE=full", loras)
        self.assertIn('if [ "$H3_PROFILE" = "full" ]', loras)
        self.assertIn(h3_profile.LORA_REF2V_4, loras)
        self.assertIn(h3_profile.LORA_REF2V_8, loras)
        for helper in (
            "verify_weights.py", "verify_image.py", "preflight.py",
            "validate_workflows.py", "regroup_published.py",
            "cleanup_package_versions.py", "verify_published.py",
        ):
            self.assertIn("--profile", self.read(helper), helper)

    def test_profile_workflow_dispatch_and_recovery_use_the_profile(self):
        workflow = WORKFLOW_FILE.read_text()
        self.assertIn("      profile:\n", workflow)
        self.assertIn("        default: full", workflow)
        self.assertIn("PROFILE: ${{ inputs.profile || 'full' }}", workflow)
        for needle in (
            "--profile \"$PROFILE\"",
            "--source-tag \"$FINAL_TAG\"",
            "--only-tag \"$CANDIDATE_TAG\"",
            "target_tag=$EXPECTED_CANDIDATE_TAG",
            "minimax-h3-lite-v1",
            "minimax-h3-lite-v1-candidate",
            "inputs.profile == 'lite'",
        ):
            self.assertIn(needle, workflow)
        self.assertIn("bash /opt/h3/boot.sh onstart", self.read("WORKFLOWS.md"))
        self.assertIn("exec /opt/h3/boot.sh", self.read("start.sh"))


class BuildAssetTest(unittest.TestCase):
    """The Dockerfiles, boot script and workflow must keep the hard contracts."""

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

    def test_loras_dockerfile_pins_all_four_turbo_loras(self):
        text = self.read("Dockerfile.loras")
        self.assertIn(f"H3_REVISION={self.REVISION}", text)
        self.assertIn(
            "TURBO_REVISION=30f485ed874aa44c8183348ad361c5eabad318da", text
        )
        self.assertIn("mkdir -p loras", text)
        self.assertIn("curl -fL --retry 5 --retry-all-errors", text)
        self.assertIn("sha256sum -c -", text)
        self.assertNotIn("aria2", text)
        for name, size, digest in (
            (
                "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
                1_956_193_000,
                "2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e",
            ),
            (
                "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                1_956_192_992,
                "c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc",
            ),
            (
                "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                1_956_193_000,
                "5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c",
            ),
            (
                "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
                1_956_193_000,
                "6a56f41ab4229c9dd845b9501bbd475ee57e112d846cf2e819d534a1ae928c5a",
            ),
        ):
            with self.subTest(name=name):
                self.assertIn(name, text)
                self.assertIn(f"-eq {size}", text)
                self.assertIn(digest, text)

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
        for asset in (
            "COPY build/video-gen-2-minimax-h3/boot.sh /opt/h3/boot.sh",
            "COPY build/video-gen-2-minimax-h3/preflight.py "
            "build/video-gen-2-minimax-h3/h3_profile.py /opt/h3/",
            "COPY build/video-gen-2-minimax-h3/validate_workflows.py "
            "/opt/h3/validate_workflows.py",
            "COPY build/video-gen-2-minimax-h3/verify_weights.py "
            "/opt/h3/verify_weights.py",
            "COPY build/video-gen-2-minimax-h3/verify_image.py "
            "/opt/h3/verify_image.py",
            "COPY build/video-gen-2-minimax-h3/workflows/api/ "
            "/opt/h3/workflows/",
            "COPY build/video-gen-2-minimax-h3/WORKFLOWS.md "
            "/opt/h3/WORKFLOWS.md",
        ):
            self.assertIn(asset, text)
        self.assertIn("ARG H3_PROFILE=full", text)
        self.assertIn("LABEL dev.slaid098.minimax-h3.profile=\"$H3_PROFILE\"", text)
        self.assertIn("> /opt/h3/profile", text)
        self.assertIn("--profile \"$H3_PROFILE\" --require-marker", text)
        self.assertIn("/workspace/ComfyUI/models/loras", text)
        self.assertNotIn("video_minimax_h3_t2v.json", text)
        self.assertNotIn("video_minimax_h3_i2v.json", text)
        self.assertNotIn("video_minimax_h3_r2v.json", text)

    def test_dockerignore_keeps_the_workflow_documentation(self):
        text = (REPO_ROOT / ".dockerignore").read_text()
        self.assertIn("**/*.md", text)
        self.assertIn(
            "!build/video-gen-2-minimax-h3/WORKFLOWS.md", text
        )

    def test_boot_script_verifies_and_joins_without_downloads(self):
        text = self.read("boot.sh")
        self.assertEqual(verify_image.check_script_contract(text), [])
        self.assertIn("set -uo pipefail", text)
        self.assertIn("onstart)", text)
        self.assertIn("verify)", text)
        self.assertIn("preflight)", text)
        subprocess.run(
            ["bash", "-n", str(BUILD_DIR / "boot.sh")], check=True
        )

    def test_start_script_is_only_a_boot_wrapper(self):
        text = self.read("start.sh")
        self.assertIn("exec /opt/h3/boot.sh", text)
        for needle in ("pip install", "uv pip", "curl ", "wget ",
                       "huggingface.co", "civitai"):
            self.assertNotIn(needle, text)
        self.assertLess(len(text.splitlines()), 10)
        subprocess.run(
            ["bash", "-n", str(BUILD_DIR / "start.sh")], check=True
        )

    def test_the_boot_documentation_covers_every_mode(self):
        text = self.read("WORKFLOWS.md")
        for marker in (
            "noise_seed", "filename_prefix", "prompt", "VAEDecodeAudio",
            "boot.sh onstart", "validate_workflows.py", "SaveVideo.format",
        ):
            self.assertIn(marker, text)

    def test_merge_helper_defaults_to_the_video_repository(self):
        text = self.read("merge_minimax_h3.py")
        self.assertIn('default="slaid099/video-gen-2"', text)
        self.assertIn('"--runtime-digest", default=None', text)
        self.assertIn('"--loras-digest", default=None', text)
        self.assertIn("--promote", text)
        self.assertIn("--expected-target-digest", text)
        self.assertIn("only --verify-published resolves them from the image ", text)
        self.assertIn("labels or the temporary tags", text)
        self.assertIn("refusing to publish the latest tag", text)

    def test_merge_helper_does_not_gate_on_raw_weight_bytes(self):
        text = self.read("merge_minimax_h3.py")
        self.assertNotIn("72_498_421_376", text)
        self.assertNotIn("80_323_193_368", text)
        self.assertNotIn("weight_bytes", text)
        self.assertIn("compressed registry blob size", text)

    def test_cleanup_helper_targets_user_package_versions(self):
        text = self.read("cleanup_package_versions.py")
        self.assertIn(
            'f"/users/{OWNER}/packages/container/{PACKAGE}/versions"', text
        )
        self.assertIn('PAGE_SIZE = 100', text)
        self.assertIn("--profile", text)
        self.assertIn("h3_profile.resolve_profile", text)
        self.assertIn("--only-tag", text)
        self.assertEqual(cleanup.TEMP_TAGS, h3_profile.profile("full").temp_tags)
        self.assertEqual(cleanup.FINAL_TAG, "minimax-h3-v1")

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
        self.assertIn("needs: package-access", sections["build"])
        self.assertIn("needs: [validate-inputs, test]", sections["package-access"])
        self.assertIn("--check", sections["package-access"])
        self.assertIn(
            "GH_TOKEN: ${{ github.token }}", sections["package-access"]
        )
        self.assertNotIn("GHCR_PAT", sections["package-access"])
        self.assertNotIn("GHCR_PAT", sections["test"])
        self.assertNotIn("GHCR_PAT", sections["cleanup-only"])
        self.assertNotIn("secrets.", sections["test"])

        pat_lines = [
            line
            for line in sections["build"].splitlines()
            if "GHCR_PAT: ${{ secrets.GHCR_PAT }}" in line
        ]
        self.assertGreaterEqual(len(pat_lines), 3)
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
            "Merge candidate manifest",
        ):
            self.assertIn("GHCR_PAT", build_steps[name])
        self.assertNotIn(
            "GHCR_PAT", build_steps["Capture candidate digest"]
        )
        self.assertNotIn(
            "GHCR_PAT",
            self.steps_of(sections["cleanup-only"])[
                "Delete leftover temporary package versions"
            ],
        )
        for section in ("promote", "cleanup-only"):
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

    def test_build_publishes_only_a_candidate_and_never_pulls_it(self):
        _text, sections = self.workflow_sections()
        build = sections["build"]
        self.assertIn("$CANDIDATE_TAG", build)
        self.assertIn("--check-only", build)
        self.assertIn("Merge candidate manifest", build)
        self.assertIn("CANDIDATE_IMAGE", build)
        self.assertNotIn("docker pull", build)
        self.assertNotIn("docker run", build)

    def test_candidate_verification_streams_and_runs_the_preflight(self):
        _text, sections = self.workflow_sections()
        steps = self.steps_of(sections["verify-candidate"])
        stream = steps["Stream candidate weight layers"]
        self.assertIn("verify_published.py", stream)
        self.assertIn('--profile "$PROFILE"', stream)
        self.assertIn('--target-tag "$CANDIDATE_TAG"', stream)
        self.assertIn("--expected-digest", stream)
        self.assertIn("GHCR_PAT", stream)
        pull = steps["Pull only the runtime image"]
        self.assertIn("runtime_digest", pull)
        self.assertIn("@${runtime_digest}", pull)
        self.assertNotIn("docker pull \"$CANDIDATE_IMAGE\"",
                         sections["verify-candidate"])
        self.assertNotIn("docker pull \"$FINAL_IMAGE\"",
                         sections["verify-candidate"])
        for name in (
            "Verify streamed weights",
            "Static composition check",
            "Offline ComfyUI quick test",
            "Offline node registration check",
        ):
            self.assertIn(":/workspace/ComfyUI/models", steps[name])
            for needle in ("--gpus", "VAEDecodeAudio("):
                self.assertNotIn(needle, steps[name])
        registration = steps["Offline node registration check"]
        self.assertIn(
            "/opt/h3/preflight.py \\\n            --profile \"$PROFILE\" --skip-models",
            registration,
        )
        self.assertIn("/opt/h3/validate_workflows.py", registration)
        self.assertIn('--profile "$PROFILE" --skip-filenames', registration)

    def test_promotion_deletes_the_candidate_then_moves_the_tag(self):
        _text, sections = self.workflow_sections()
        steps = self.steps_of(sections["promote"])
        delete = steps["Delete the candidate version"]
        self.assertIn('--only-tag "$CANDIDATE_TAG"', delete)
        self.assertIn("GH_TOKEN: ${{ github.token }}", delete)
        promote = steps["Promote the verified manifest"]
        self.assertIn("--promote", promote)
        self.assertIn("--expected-target-digest", promote)
        self.assertIn("GHCR_PAT", promote)
        confirm = steps["Confirm the promoted digest"]
        self.assertIn("CANDIDATE_DIGEST", confirm)
        cleanup_step = steps["Delete temporary package versions"]
        self.assertIn("--require-final", cleanup_step)
        final = steps["Confirm final state and unrelated tag"]
        self.assertIn("cleanup_package_versions.py", final)
        self.assertIn("--require-final", final)
        self.assertIn("CONFIRMED_FINAL_DIGEST", final)
        self.assertIn("ltx-2.5", final)
        self.assertIn("latest must stay absent", final)
        self.assertNotIn("docker pull", sections["promote"])

    def test_every_group_push_uses_the_bounded_retry(self):
        """A transient GHCR 400 must not throw away a 40-minute build."""
        _text, sections = self.workflow_sections()
        steps = self.steps_of(sections["build"])
        pairs = {
            "Build and push runtime": ("$RUNTIME_IMAGE", "Dockerfile"),
            "Build and push fl2va weights": (
                "$FL2VA_IMAGE", "Dockerfile.fl2va",
            ),
            "Build and push ref2va weights": (
                "$REF2VA_IMAGE", "Dockerfile.ref2va",
            ),
            "Build and push text encoder weights": (
                "$TE_IMAGE", "Dockerfile.text-encoder",
            ),
            "Build and push VAE weights": ("$VAE_IMAGE", "Dockerfile.vae"),
            "Build and push turbo LoRAs": (
                "$LORAS_IMAGE", "Dockerfile.loras",
            ),
        }
        for name, (image, dockerfile) in pairs.items():
            self.assertIn("push_image.sh", steps[name])
            self.assertIn(image, steps[name])
            self.assertIn(
                f"build/video-gen-2-minimax-h3/{dockerfile}", steps[name]
            )
            self.assertNotIn("buildx build", steps[name])
        helper = BUILD_DIR / "push_image.sh"
        text = helper.read_text()
        self.assertIn("attempts=3", text)
        self.assertIn("--provenance=false --sbom=false --push", text)
        subprocess.run(["bash", "-n", str(helper)], check=True)

    def test_cleanup_confirmation_trusts_the_package_api(self):
        """GHCR keeps a deleted tag resolving while its manifest is live."""
        _text, sections = self.workflow_sections()
        for name in ("promote", "promote-verified"):
            steps = self.steps_of(sections[name])
            confirm = steps["Confirm final state and unrelated tag"]
            self.assertIn("cleanup_package_versions.py", confirm)
            self.assertIn("--require-final", confirm)
            self.assertIn("CONFIRMED_FINAL_DIGEST", confirm)
            self.assertIn('summary["final_digest"] == expected', confirm)
        confirm = self.steps_of(sections["cleanup-only"])[
            "Confirm cleanup state and unrelated tag"
        ]
        self.assertIn('summary["verified"] is True', confirm)
        self.assertNotIn("imagetools inspect ghcr.io/slaid099/video-gen-2:minimax-h3", confirm)
        for name in ("promote", "promote-verified", "cleanup-only"):
            self.assertNotIn("still resolves", sections[name])
            self.assertNotIn("confirm_absent.sh", sections[name])

    def test_runtime_only_reuses_the_published_weight_groups(self):
        """A preset fix must not rebuild 80 GB of unchanged weights."""
        text, sections = self.workflow_sections()
        inputs = text[:text.index("permissions:")]
        self.assertIn("runtime_only:", inputs)
        self.assertIn("source_digest:", inputs)
        validation = sections["validate-inputs"]
        self.assertIn("runtime_only is exclusive", validation)
        self.assertIn("runtime_only needs source_digest", validation)
        build = self.steps_of(sections["build"])
        for name in (
            "Build and push fl2va weights",
            "Build and push ref2va weights",
            "Build and push text encoder weights",
            "Build and push VAE weights",
            "Build and push turbo LoRAs",
        ):
            self.assertIn("!inputs.runtime_only", build[name])
        self.assertNotIn("runtime_only", build["Build and push runtime"])
        regroup = build["Rebuild weight groups from the published image"]
        self.assertIn("inputs.runtime_only", regroup)
        self.assertIn("regroup_published.py", regroup)
        self.assertIn('--source-tag "$FINAL_TAG"', regroup)
        self.assertIn("--source-digest", regroup)
        self.assertNotIn("docker build", regroup)

    def test_candidate_replacement_is_guarded_by_the_package_api(self):
        """A promoted candidate stays resolvable, so tags cannot prove absence."""
        _text, sections = self.workflow_sections()
        steps = self.steps_of(sections["build"])
        guard = steps["Refuse leftover temporary versions and keep latest absent"]
        self.assertIn("cleanup_package_versions.py", guard)
        self.assertIn("--assert-absent", guard)
        self.assertIn("GH_TOKEN: ${{ github.token }}", guard)
        self.assertNotIn("imagetools inspect", guard)
        self.assertNotIn("refuse_absent", sections["build"])
        self.assertIn("--replace-tag", steps["Merge candidate manifest"])

    def test_promote_only_path_reruns_the_verification_first(self):
        text, sections = self.workflow_sections()
        self.assertIn("promote_digest:", text[:text.index("permissions:")])
        validation = sections["validate-inputs"]
        self.assertIn("Validate the promote request", validation)
        self.assertIn(
            "promote_digest needs verify_published=true", validation
        )
        self.assertIn("target_tag=$EXPECTED_CANDIDATE_TAG", validation)
        self.assertIn("expected_final_digest must equal promote_digest",
                      validation)
        job = sections["promote-verified"]
        self.assertIn("needs: [validate-inputs, verify-published]", job)
        self.assertIn("inputs.promote_digest != ''", job)
        steps = self.steps_of(job)
        guard = steps["Require the digest to be the current candidate"]
        self.assertIn("CANDIDATE_IMAGE", guard)
        self.assertIn("PROMOTE_DIGEST", guard)
        resolve = steps["Resolve the pinned group digests"]
        self.assertIn("--verify-published", resolve)
        self.assertIn("--expected-target-digest", resolve)
        promote = steps["Promote the verified manifest"]
        self.assertIn("--promote", promote)
        self.assertIn('--target-tag "$FINAL_TAG"', promote)
        self.assertIn('--expected-target-digest "$PROMOTE_DIGEST"', promote)
        self.assertIn('--only-tag "$CANDIDATE_TAG"',
                      steps["Delete the candidate version"])
        self.assertIn("--require-final",
                      steps["Delete temporary package versions"])
        self.assertNotIn("docker pull", job)
        self.assertNotIn("buildx build", job)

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
