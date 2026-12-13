#!/usr/bin/env python3
"""The single image-profile contract for the MiniMax H3 video builds.

The runtime is shared by two baked profiles:

``full``
    T2V, I2V and R2V. Nine API workflows, sixteen weight entries (nine model
    files, three of them split), 80,323,193,368 raw bytes, twelve OCI weight
    layers and 33 manifest layers in total. Published as
    ``ghcr.io/slaid099/video-gen-2:minimax-h3-v1``.

``lite``
    T2V and I2V only. Six API workflows, eleven weight entries (six model
    files), 55,440,427,752 raw bytes, nine OCI weight layers and 30 manifest
    layers in total. Published as
    ``ghcr.io/slaid099/video-gen-2:minimax-h3-lite-v1``.

Every helper resolves its profile through this module. The image bakes the
chosen name into ``/opt/h3/profile`` and into the
``dev.slaid098.minimax-h3.profile`` label; a missing marker, an unknown name or
a marker/label that disagrees with the requested profile fails closed instead
of silently falling back to ``full``. The default profile everywhere stays
``full`` so the already-published Full image and its older recovery paths keep
working unchanged.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

DEFAULT_PROFILE = "full"
PROFILE_NAMES = ("full", "lite")
PROFILE_MARKER = Path("/opt/h3/profile")
PROFILE_LABEL = "dev.slaid098.minimax-h3.profile"

# Runtime layers stay 21 in both profiles: the profile only changes the baked
# marker, the label, the workflow set and the appended weight groups.
RUNTIME_LAYERS = 21

FL2VA = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
REF2VA = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
LORA_FL2V_8 = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
LORA_FL2V_4 = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
LORA_REF2V_4 = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
LORA_REF2V_8 = (
    "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
)

Weight = Tuple[int, str, Optional[Tuple[int, ...]]]

# relative path -> (size in bytes, sha256, expected part sizes or None)
#
# All non-LoRA files come from Comfy-Org/MiniMax-H3 at the pinned revision
# 4b53a35191437de05370da548e59aeabe2a5a09a. The ref2v 8-step LoRA only exists in
# lightx2v/Minimax-h3-Turbo at the pinned revision
# 30f485ed874aa44c8183348ad361c5eabad318da. Every digest below was read from
# the LFS pointer at that revision, not from a mutable main branch.
#
# The text encoder stays int8: NVFP4 needs Blackwell (sm_100) and A100 is
# Ampere, so the nvfp4 weights from the unbuilt fat spec cannot run there.
FL2VA_WEIGHT: Weight = (
    20_970_379_616,
    "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
    (8_589_934_592, 8_589_934_592, 3_790_510_432),
)
REF2VA_WEIGHT: Weight = (
    20_970_379_616,
    "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
    (8_589_934_592, 8_589_934_592, 3_790_510_432),
)
TEXT_ENCODER_WEIGHT: Weight = (
    27_141_342_152,
    "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
    (8_589_934_592, 8_589_934_592, 8_589_934_592, 1_371_538_376),
)
VIDEO_VAE_WEIGHT: Weight = (
    2_811_065_184,
    "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
    None,
)
AUDIO_VAE_WEIGHT: Weight = (
    605_254_808,
    "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
    None,
)
LORA_FL2V_8_WEIGHT: Weight = (
    1_956_193_000,
    "2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e",
    None,
)
LORA_FL2V_4_WEIGHT: Weight = (
    1_956_192_992,
    "c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc",
    None,
)
LORA_REF2V_4_WEIGHT: Weight = (
    1_956_193_000,
    "5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c",
    None,
)
LORA_REF2V_8_WEIGHT: Weight = (
    1_956_193_000,
    "6a56f41ab4229c9dd845b9501bbd475ee57e112d846cf2e819d534a1ae928c5a",
    None,
)

COMMON_WEIGHTS: Mapping[str, Weight] = {
    f"diffusion_models/{FL2VA}": FL2VA_WEIGHT,
    f"text_encoders/{TEXT_ENCODER}": TEXT_ENCODER_WEIGHT,
    f"vae/{VIDEO_VAE}": VIDEO_VAE_WEIGHT,
    f"vae/{AUDIO_VAE}": AUDIO_VAE_WEIGHT,
    f"loras/{LORA_FL2V_8}": LORA_FL2V_8_WEIGHT,
    f"loras/{LORA_FL2V_4}": LORA_FL2V_4_WEIGHT,
}

R2V_WEIGHTS: Mapping[str, Weight] = {
    f"diffusion_models/{REF2VA}": REF2VA_WEIGHT,
    f"loras/{LORA_REF2V_4}": LORA_REF2V_4_WEIGHT,
    f"loras/{LORA_REF2V_8}": LORA_REF2V_8_WEIGHT,
}

# The full set keeps the group order the merge appends. The lite set is the
# same contract without the ref2va DiT and the two ref2v LoRAs; the audio VAE,
# the FL2V DiT, the text encoder, the video VAE and both FL2V LoRAs stay.
FULL_WEIGHTS: Mapping[str, Weight] = {
    f"diffusion_models/{FL2VA}": FL2VA_WEIGHT,
    f"diffusion_models/{REF2VA}": REF2VA_WEIGHT,
    f"text_encoders/{TEXT_ENCODER}": TEXT_ENCODER_WEIGHT,
    f"vae/{VIDEO_VAE}": VIDEO_VAE_WEIGHT,
    f"vae/{AUDIO_VAE}": AUDIO_VAE_WEIGHT,
    f"loras/{LORA_FL2V_8}": LORA_FL2V_8_WEIGHT,
    f"loras/{LORA_FL2V_4}": LORA_FL2V_4_WEIGHT,
    f"loras/{LORA_REF2V_4}": LORA_REF2V_4_WEIGHT,
    f"loras/{LORA_REF2V_8}": LORA_REF2V_8_WEIGHT,
}
LITE_WEIGHTS: Mapping[str, Weight] = {
    f"diffusion_models/{FL2VA}": FL2VA_WEIGHT,
    f"text_encoders/{TEXT_ENCODER}": TEXT_ENCODER_WEIGHT,
    f"vae/{VIDEO_VAE}": VIDEO_VAE_WEIGHT,
    f"vae/{AUDIO_VAE}": AUDIO_VAE_WEIGHT,
    f"loras/{LORA_FL2V_8}": LORA_FL2V_8_WEIGHT,
    f"loras/{LORA_FL2V_4}": LORA_FL2V_4_WEIGHT,
}

COMMON_WORKFLOWS: Tuple[str, ...] = (
    "video_minimax_h3_t2v_20.json",
    "video_minimax_h3_t2v_8.json",
    "video_minimax_h3_t2v_4.json",
    "video_minimax_h3_i2v_20.json",
    "video_minimax_h3_i2v_8.json",
    "video_minimax_h3_i2v_4.json",
)
R2V_WORKFLOWS: Tuple[str, ...] = (
    "video_minimax_h3_r2v_20.json",
    "video_minimax_h3_r2v_8.json",
    "video_minimax_h3_r2v_4.json",
)

# The 20-step base preset runs without a LoRA on the 1344x768 audio
# baseline. The 8-step presets keep the proven 544x960 dating canvas, and the
# 4-step presets own dedicated turbo LoRAs trained for 768p, so their canvas
# uses 768 as the short edge.
WORKFLOW_RULES = {
    "video_minimax_h3_t2v_20.json": {
        "mode": "t2v", "steps": 20, "lora": None,
        "width": 1344, "height": 768, "length": 124,
        "prefix": "video/MiniMax_H3_T2V_20",
    },
    "video_minimax_h3_t2v_8.json": {
        "mode": "t2v", "steps": 8, "lora": LORA_FL2V_8,
        "width": 544, "height": 960, "length": 124,
        "prefix": "video/MiniMax_H3_T2V_8",
    },
    "video_minimax_h3_t2v_4.json": {
        "mode": "t2v", "steps": 4, "lora": LORA_FL2V_4,
        "width": 768, "height": 1344, "length": 124,
        "prefix": "video/MiniMax_H3_T2V_4",
    },
    "video_minimax_h3_i2v_20.json": {
        "mode": "i2v", "steps": 20, "lora": None,
        "width": 1344, "height": 768, "length": 124,
        "prefix": "video/MiniMax_H3_I2V_20",
    },
    "video_minimax_h3_i2v_8.json": {
        "mode": "i2v", "steps": 8, "lora": LORA_FL2V_8,
        "width": 544, "height": 960, "length": 124,
        "prefix": "video/MiniMax_H3_I2V_8",
    },
    "video_minimax_h3_i2v_4.json": {
        "mode": "i2v", "steps": 4, "lora": LORA_FL2V_4,
        "width": 768, "height": 1344, "length": 124,
        "prefix": "video/MiniMax_H3_I2V_4",
    },
    "video_minimax_h3_r2v_20.json": {
        "mode": "r2v", "steps": 20, "lora": None,
        "width": 1344, "height": 768, "length": 124,
        "prefix": "video/MiniMax_H3_R2V_20",
    },
    "video_minimax_h3_r2v_8.json": {
        "mode": "r2v", "steps": 8, "lora": LORA_REF2V_8,
        "width": 544, "height": 960, "length": 124,
        "prefix": "video/MiniMax_H3_R2V_8",
    },
    "video_minimax_h3_r2v_4.json": {
        "mode": "r2v", "steps": 4, "lora": LORA_REF2V_4,
        "width": 768, "height": 1344, "length": 124,
        "prefix": "video/MiniMax_H3_R2V_4",
    },
}


@dataclass(frozen=True)
class GroupSpec:
    """One weight group: its key, its final group tag and its layer count."""

    key: str
    tag: str
    layers: int


@dataclass(frozen=True)
class Profile:
    """The complete, immutable contract that one image profile bakes."""

    name: str
    prefix: str
    workflows: Tuple[str, ...]
    weights: Mapping[str, Weight]
    groups: Tuple[GroupSpec, ...]
    final_tag: str
    candidate_tag: str
    temp_tags: Tuple[str, ...]

    @property
    def runtime_tag(self) -> str:
        """Return the temporary runtime tag of this profile."""
        return f"{self.prefix}runtime"

    @property
    def group_tags(self) -> Mapping[str, str]:
        """Return weight-group keys mapped to their temporary tags."""
        return {group.key: group.tag for group in self.groups}

    def group_specs(self) -> Tuple[GroupSpec, ...]:
        """Return the weight groups in final layer order."""
        return self.groups

    @property
    def weight_files(self) -> Mapping[str, int]:
        """Return every baked layer file mapped to its raw byte size."""
        files = {}
        for relative, (size, _sha, parts) in self.weights.items():
            if parts is None:
                files[relative] = size
                continue
            for index, part_size in enumerate(parts):
                files[f"{relative}.part{index:02d}"] = part_size
        return files

    @property
    def total_weight_bytes(self) -> int:
        """Return the raw weight total of the selected set, never a constant."""
        return sum(size for size, _sha, _parts in self.weights.values())

    @property
    def weight_layers(self) -> int:
        """Return the number of OCI weight layers this profile appends."""
        return sum(group.layers for group in self.groups)

    @property
    def total_layers(self) -> int:
        """Return the expected merged manifest layer count."""
        return RUNTIME_LAYERS + self.weight_layers


def _group_specs(prefix, keys):
    """Build the profile's weight groups with its own tag prefix."""
    layers = {"fl2va": 3, "ref2va": 3, "te": 4, "vae": 1, "loras": 1}
    return tuple(
        GroupSpec(key, f"{prefix}{key}", layers[key]) for key in keys
    )


FULL_GROUPS = _group_specs(
    "minimax-h3-", ("fl2va", "ref2va", "te", "vae", "loras")
)
LITE_GROUPS = _group_specs("minimax-h3-lite-", ("fl2va", "te", "vae", "loras"))


def _temp_tags(prefix, groups):
    """Return the temporary tags in their existing deletion order."""
    return (
        f"{prefix}runtime",
        *(group.tag for group in groups),
        f"{prefix}v1-candidate",
    )


PROFILES = {
    "full": Profile(
        name="full",
        prefix="minimax-h3-",
        workflows=COMMON_WORKFLOWS + R2V_WORKFLOWS,
        weights=FULL_WEIGHTS,
        groups=FULL_GROUPS,
        final_tag="minimax-h3-v1",
        candidate_tag="minimax-h3-v1-candidate",
        temp_tags=_temp_tags("minimax-h3-", FULL_GROUPS),
    ),
    "lite": Profile(
        name="lite",
        prefix="minimax-h3-lite-",
        workflows=COMMON_WORKFLOWS,
        weights=LITE_WEIGHTS,
        groups=LITE_GROUPS,
        final_tag="minimax-h3-lite-v1",
        candidate_tag="minimax-h3-lite-v1-candidate",
        temp_tags=_temp_tags("minimax-h3-lite-", LITE_GROUPS),
    ),
}


class ProfileError(RuntimeError):
    """An unknown profile or a marker/label that contradicts the request."""


def normalize_profile(name: str) -> str:
    """Return a known profile name or fail closed."""
    value = (name or "").strip()
    if value not in PROFILES:
        raise ProfileError(
            f"unknown profile {name!r}; expected one of {list(PROFILE_NAMES)}"
        )
    return value


def profile(name: Optional[str] = None) -> Profile:
    """Return the contract of one profile, defaulting to full."""
    return PROFILES[normalize_profile(name or DEFAULT_PROFILE)]


def read_marker(path: Path = PROFILE_MARKER) -> Optional[str]:
    """Read the baked profile marker, or return None when it is absent.

    An existing but empty, unreadable or unknown marker is an error: it must
    never degrade into a silent Full fallback.
    """
    marker_path = Path(path)
    try:
        text = marker_path.read_text().strip()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ProfileError(
            f"cannot read profile marker {marker_path}: {exc}"
        ) from exc
    if not text:
        raise ProfileError(f"empty profile marker {marker_path}")
    try:
        return normalize_profile(text)
    except ProfileError as exc:
        raise ProfileError(
            f"profile marker {marker_path} is invalid: {exc}"
        ) from exc


def resolve_profile(
    name: Optional[str] = None,
    marker_path: Path = PROFILE_MARKER,
    require_marker: Optional[bool] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Profile:
    """Resolve the profile from the marker, an explicit name or the default.

    The baked marker wins over the environment. When a marker exists it must
    agree with an explicitly requested profile or the call fails. When
    ``require_marker`` is true a missing marker fails closed; when it is None
    the marker is required only if its ``/opt/h3`` parent exists, which is the
    case inside a built image but not in a repository checkout.
    """
    env = os.environ if environ is None else environ
    requested = name if name else env.get("H3_PROFILE") or None
    requested = normalize_profile(requested) if requested else None
    marker_path = Path(marker_path)
    marker = read_marker(marker_path)
    if require_marker is None:
        require_marker = marker_path.parent.is_dir()
    if marker is None and require_marker:
        raise ProfileError(
            f"missing profile marker {marker_path}; refusing to guess a profile"
        )
    if marker is not None and requested is not None and marker != requested:
        raise ProfileError(
            f"profile marker {marker_path} says {marker!r}, but "
            f"{requested!r} was requested"
        )
    return PROFILES[marker or requested or DEFAULT_PROFILE]


def require_matching_label(
    label: Optional[str], contract: Profile,
) -> Profile:
    """Fail when an image label names a different profile than the contract.

    An absent label is the backward-compatible case: the already-published
    Full image predates the label, and its recovery path keeps working through
    the ``full`` default.
    """
    if label is None or not str(label).strip():
        return contract
    actual = normalize_profile(str(label))
    if actual != contract.name:
        raise ProfileError(
            f"image label {PROFILE_LABEL}={actual!r} contradicts the "
            f"requested {contract.name!r} profile"
        )
    return contract


def profile_from_labels(
    labels: Optional[Mapping[str, str]], requested: Optional[str] = None,
) -> Profile:
    """Resolve a profile from an image config's labels and an optional request."""
    contract = resolve_profile(requested, require_marker=False)
    return require_matching_label((labels or {}).get(PROFILE_LABEL), contract)


def final_tag_owner(tag: str) -> Optional[str]:
    """Return the profile that publishes one final tag, or None."""
    return next(
        (name for name, item in PROFILES.items() if item.final_tag == tag),
        None,
    )


def candidate_tag_owner(tag: str) -> Optional[str]:
    """Return the profile that owns one candidate tag, or None."""
    return next(
        (name for name, item in PROFILES.items() if item.candidate_tag == tag),
        None,
    )


def foreign_final_tags(contract: Profile) -> Tuple[str, ...]:
    """Return the final tags of every other profile."""
    return tuple(
        item.final_tag for name, item in PROFILES.items() if name != contract.name
    )


def foreign_temp_tags(contract: Profile) -> Tuple[str, ...]:
    """Return the temporary tags of every other profile."""
    return tuple(
        tag
        for name, item in PROFILES.items()
        if name != contract.name
        for tag in item.temp_tags
    )


def weight_entries(contract: Profile) -> Sequence[str]:
    """Return the baked layer-file names of one profile in contract order."""
    return tuple(contract.weight_files)
