"""Focused, offline tests for the published-image streaming verifier.

Every fixture is a small synthetic OCI tar.gz layer built in memory. Nothing
here needs Docker, a registry, GHCR credentials, network access or large files.
"""

import gzip
import hashlib
import io
import sys
import tarfile
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD_DIR))

import verify_published  # noqa: E402

PREFIX = "workspace/ComfyUI/models/"
VALID_DIGEST = "sha256:" + "a" * 64


def sha_bytes(data):
    """Return a sha256 digest for bytes."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def make_layer(files):
    """Build one synthetic OCI layer and return blob, descriptor and diff_id."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for name, data in files:
            info = tarfile.TarInfo(PREFIX + name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    uncompressed = raw.getvalue()
    blob = gzip.compress(uncompressed)
    descriptor = {
        "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
        "digest": sha_bytes(blob),
        "size": len(blob),
    }
    return blob, descriptor, sha_bytes(uncompressed)


def split_layers(content=b"hello world"):
    """Return two layers whose bytes join into one split model."""
    name = "diffusion_models/model.safetensors"
    return [
        make_layer([(f"{name}.part00", content[:6])]),
        make_layer([(f"{name}.part01", content[6:])]),
    ]


def split_contract(content=b"hello world"):
    """Return the pinned contract that matches ``split_layers``."""
    return {
        "diffusion_models/model.safetensors": (
            len(content),
            hashlib.sha256(content).hexdigest(),
            (6, len(content) - 6),
        ),
    }


def stream_layer(sink, layer):
    """Stream one synthetic layer into a sink."""
    blob, descriptor, diff_id = layer
    return verify_published.verify_layer(
        io.BytesIO(blob), descriptor, diff_id, sink
    )


class LayerStreamTest(unittest.TestCase):
    """A weight layer must be verified as a stream, never as a pulled image."""

    def test_streams_and_verifies_a_split_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            for layer in split_layers():
                stream_layer(sink, layer)
            report = sink.finish()
            self.assertEqual(report, {"files": 2, "raw_bytes": 11})
            root = Path(tmp) / "diffusion_models" / "model.safetensors"
            self.assertEqual(root.with_name("model.safetensors.part00")
                             .read_bytes(), b"hello ")
            self.assertEqual(root.with_name("model.safetensors.part01")
                             .read_bytes(), b"world")

    def test_rejects_wrong_bytes_through_the_joined_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            content = b"hello world"
            layers = split_layers(content)
            layers[1] = make_layer([
                ("diffusion_models/model.safetensors.part01", b"WORLD"),
            ])
            sink = verify_published.WeightSink(tmp, split_contract(content))
            stream_layer(sink, layers[0])
            stream_layer(sink, layers[1])
            with self.assertRaisesRegex(
                verify_published.VerificationError, "sha256:"
            ):
                sink.finish()

    def test_rejects_a_file_whose_size_differs_from_the_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            layer = make_layer([
                ("diffusion_models/model.safetensors.part00", b"hello"),
            ])
            with self.assertRaisesRegex(
                verify_published.VerificationError, "pinned"
            ):
                stream_layer(sink, layer)

    def test_rejects_a_truncated_layer_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            blob, descriptor, diff_id = split_layers()[0]
            with self.assertRaisesRegex(
                verify_published.VerificationError, "invalid layer stream"
            ):
                verify_published.verify_layer(
                    io.BytesIO(blob[:-8]), descriptor, diff_id, sink
                )

    def test_rejects_a_compressed_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            blob, descriptor, diff_id = split_layers()[0]
            broken = {**descriptor, "digest": sha_bytes(b"other")}
            with self.assertRaisesRegex(
                verify_published.VerificationError, "compressed digest"
            ):
                verify_published.verify_layer(
                    io.BytesIO(blob), broken, diff_id, sink
                )

    def test_rejects_a_compressed_size_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            blob, descriptor, diff_id = split_layers()[0]
            broken = {**descriptor, "size": descriptor["size"] + 1}
            with self.assertRaisesRegex(
                verify_published.VerificationError, "compressed size"
            ):
                verify_published.verify_layer(
                    io.BytesIO(blob), broken, diff_id, sink
                )

    def test_rejects_a_diff_id_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            blob, descriptor, _diff_id = split_layers()[0]
            with self.assertRaisesRegex(
                verify_published.VerificationError, "diff_id"
            ):
                verify_published.verify_layer(
                    io.BytesIO(blob), descriptor, sha_bytes(b"other"), sink
                )

    def test_rejects_an_unexpected_layer_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            layer = make_layer([
                ("diffusion_models/model.safetensors.part00", b"hello "),
                ("vae/extra.safetensors", b"extra"),
            ])
            with self.assertRaisesRegex(
                verify_published.VerificationError, "unexpected"
            ):
                stream_layer(sink, layer)

    def test_rejects_parts_out_of_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            first, second = split_layers()
            with self.assertRaisesRegex(
                verify_published.VerificationError, "part order"
            ):
                stream_layer(sink, second)
            stream_layer(sink, first)

    def test_rejects_a_missing_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, split_contract())
            stream_layer(sink, split_layers()[0])
            with self.assertRaisesRegex(
                verify_published.VerificationError, "missing weight files"
            ):
                sink.finish()


class CompressedSizeTest(unittest.TestCase):
    """The descriptor size is the compressed blob size, never the raw size."""

    def test_compressed_size_is_not_treated_as_the_raw_size(self):
        content = b"a" * 4096
        contract = {
            "vae/model.safetensors": (
                len(content), hashlib.sha256(content).hexdigest(), None,
            ),
        }
        layer = make_layer([("vae/model.safetensors", content)])
        blob, descriptor, _diff_id = layer
        self.assertNotEqual(descriptor["size"], len(content))
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, contract)
            stream_layer(sink, layer)
            self.assertEqual(sink.finish()["raw_bytes"], len(content))
            self.assertLess(descriptor["size"], len(content))

    def test_raw_size_in_the_descriptor_is_rejected_as_compressed(self):
        content = b"a" * 4096
        layer = make_layer([("vae/model.safetensors", content)])
        blob, descriptor, diff_id = layer
        contract = {
            "vae/model.safetensors": (
                len(content), hashlib.sha256(content).hexdigest(), None,
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            sink = verify_published.WeightSink(tmp, contract)
            broken = {**descriptor, "size": len(content)}
            with self.assertRaisesRegex(
                verify_published.VerificationError, "compressed size"
            ):
                verify_published.verify_layer(
                    io.BytesIO(blob), broken, diff_id, sink
                )


class WeightLayersTest(unittest.TestCase):
    """The full twelve-layer contract is checked before streaming."""

    def twelve_files(self):
        contract = {}
        layers = []
        for index in range(12):
            name = f"vae/model_{index}.safetensors"
            data = bytes([index]) * 32
            contract[name] = (len(data), hashlib.sha256(data).hexdigest(), None)
            layers.append(make_layer([(name, data)]))
        return contract, layers

    def test_streams_exactly_twelve_layers(self):
        contract, layers = self.twelve_files()
        blobs = {layer[1]["digest"]: layer[0] for layer in layers}

        @contextmanager
        def open_blob(digest):
            yield io.BytesIO(blobs[digest])

        with tempfile.TemporaryDirectory() as tmp:
            report = verify_published.verify_weight_layers(
                [layer[1] for layer in layers],
                [layer[2] for layer in layers],
                open_blob,
                tmp,
                expected=contract,
            )
        self.assertEqual(report["files"], 12)

    def test_rejects_an_unexpected_weight_layer_count(self):
        contract, layers = self.twelve_files()
        with self.assertRaisesRegex(
            verify_published.VerificationError, "12 weight layers"
        ):
            verify_published.verify_weight_layers(
                [layer[1] for layer in layers[:-1]],
                [layer[2] for layer in layers[:-1]],
                lambda digest: io.BytesIO(b""),
                tempfile.gettempdir(),
                expected=contract,
            )


class FakeRegistry:
    """Read-only registry double for manifest shape tests."""

    host = "ghcr.io"
    repository = "slaid099/video-gen-2"

    def __init__(self, layers=31):
        self.digest = sha_bytes(b"manifest")
        self.tags = {"minimax-h3-v1": self.digest}
        self.layer_list = [
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "digest": sha_bytes(f"layer-{index}".encode()),
                "size": index + 1,
            }
            for index in range(layers)
        ]
        self.manifest_document = {
            "schemaVersion": 2, "layers": self.layer_list,
        }
        self.config_document = {
            "rootfs": {
                "diff_ids": [sha_bytes(f"diff-{index}".encode())
                             for index in range(layers)],
            },
        }

    def _request(self, method, path, *, data=None, headers=None,
                 expected=(200,)):
        return 200, {"docker-content-digest": self.digest}, b""

    def manifest(self, reference):
        """Return the final manifest document."""
        return self.manifest_document

    def config(self, manifest):
        """Return the final config document."""
        return self.config_document


class PublishedManifestTest(unittest.TestCase):
    """The published tag must resolve to the exact expected shape."""

    def test_accepts_exactly_thirty_one_layers_and_twelve_weights(self):
        published = verify_published.load_published(
            FakeRegistry(), "minimax-h3-v1"
        )
        self.assertEqual(published.total_layers, 31)
        self.assertEqual(len(published.layers), 12)
        self.assertEqual(len(published.diff_ids), 12)

    def test_rejects_a_different_live_digest(self):
        with self.assertRaisesRegex(
            verify_published.VerificationError, "expected"
        ):
            verify_published.load_published(
                FakeRegistry(), "minimax-h3-v1", VALID_DIGEST
            )

    def test_rejects_a_manifest_without_thirty_one_layers(self):
        with self.assertRaisesRegex(
            verify_published.VerificationError, "expected 31"
        ):
            verify_published.load_published(FakeRegistry(layers=30),
                                            "minimax-h3-v1")

    def test_rejects_a_diff_id_count_that_does_not_match(self):
        registry = FakeRegistry()
        registry.config_document["rootfs"]["diff_ids"].pop()
        with self.assertRaisesRegex(
            verify_published.VerificationError, "diff_ids"
        ):
            verify_published.load_published(registry, "minimax-h3-v1")


if __name__ == "__main__":
    unittest.main()
