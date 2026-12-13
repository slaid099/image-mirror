# MiniMax H3 video workflows (API format)

Up to nine API-format workflows live in `/opt/h3/workflows` inside the image.
In the repository the six shared T2V/I2V presets are in
`build/video-gen-2-minimax-h3/workflows/api/` and the three R2V presets are in
`build/video-gen-2-minimax-h3/workflows/api-r2v/`, each file existing exactly
once. The `full` profile bakes all nine; the `lite` profile bakes the six
common ones and has no R2V workflow or ref2v weights. All are not UI documents:
each one is a `class_type`/`inputs` map that can be POSTed to ComfyUI's
`/prompt` endpoint unchanged.

## Presets

| File | Mode | Steps | LoRA | Canvas | Frames |
|---|---|---:|---|---|---|
| `video_minimax_h3_t2v_20.json` | text to video | 20 | none | 1344x768 | 124 |
| `video_minimax_h3_t2v_8.json` | text to video | 8 | fl2v 8-step | 544x960 | 124 |
| `video_minimax_h3_t2v_4.json` | text to video | 4 | fl2v 4-step 768p | 768x1344 | 124 |
| `video_minimax_h3_i2v_20.json` | first + last frame | 20 | none | 1344x768 | 124 |
| `video_minimax_h3_i2v_8.json` | first + last frame | 8 | fl2v 8-step | 544x960 | 124 |
| `video_minimax_h3_i2v_4.json` | first + last frame | 4 | fl2v 4-step 768p | 768x1344 | 124 |
| `video_minimax_h3_r2v_20.json` | reference image | 20 | none | 1344x768 | 124 |
| `video_minimax_h3_r2v_8.json` | reference image | 8 | ref2v 8-step 768p | 544x960 | 124 |
| `video_minimax_h3_r2v_4.json` | reference image | 4 | ref2v 4-step v0.1 | 768x1344 | 124 |

The three `r2v_*` presets ship in the `full` profile only.

The 20-step presets are the 1344x768 audio baseline: `res_multistep` with the
`simple` scheduler, 20 steps, native audio. The 8-step presets keep the proven
544x960 dating canvas. The 4-step FL2V LoRA is trained for 768p, so `t2v_4`
and `i2v_4` use a canvas whose short edge is 768. All presets run at 24 fps and
keep the H3 audio track.

## Node contract

| Value | Node | Input |
|---|---|---|
| Prompt | `MiniMaxH3ImageToVideo` or `MiniMaxH3ReferenceToVideo` | `prompt` |
| Seed | `RandomNoise` | `noise_seed` (integer, `0` placeholder) |
| Output name | `SaveVideo` | `filename_prefix` |
| Output format | `SaveVideo` | `format` (dynamic combo, see below) |
| First frame | `LoadImage` | `image`, linked to `first_frame` |
| Last frame | `LoadImage` | `image`, linked to `last_frame` |
| Reference image | `LoadImage` | `image`, linked to `ref_images.ref_image_0` |

The R2V prompt refers to the reference as `<Picture 1>`. `ref_image_size` is
`match` in every preset.

`SaveVideo.format` is a dynamic combo. The API prompt carries the selected
option and its nested option as two flat keys:

```json
"format": "auto",
"format.codec": "auto"
```

ComfyUI rebuilds the value the node receives:
`{"format": "auto", "codec": {"codec": "auto"}}`. That nested dict is the
execute-level value, not the prompt encoding; putting it under `format` never
matches the `auto` option and the queue call fails. A separate top-level
`codec` input is wrong for this ComfyUI version and the static verifier
rejects both mistakes.

## Audio

`VAEDecodeAudio` decodes the sampler's audio stream with the audio VAE and
`CreateVideo.audio` muxes it into the MP4. Do not remove the node, the link or
the `audio` input: the H3 model always produces a soundtrack and stripping it
would require an explicit post-process outside this image.

## Submit a job

```bash
python3 - <<'PY'
import json, urllib.request
document = json.load(open("/opt/h3/workflows/video_minimax_h3_r2v_8.json"))
document["6"]["inputs"]["prompt"] = "A calm close-up of the woman in <Picture 1>."
document["6"]["inputs"]["ref_images.ref_image_0"] = ["16", 0]
document["16"]["inputs"]["image"] = "ref_woman.png"   # /workspace/ComfyUI/input
document["10"]["inputs"]["noise_seed"] = 42
document["15"]["inputs"]["filename_prefix"] = "video/demo_r2v_8"
request = urllib.request.Request(
    "http://127.0.0.1:8188/prompt",
    data=json.dumps({"prompt": document}).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.loads(urllib.request.urlopen(request).read())["prompt_id"])
PY
```

Poll `GET /history/<prompt_id>` and download the result from `/view`.

## Vast.ai boot

The image entrypoint runs `/start.sh`, which execs `/opt/h3/boot.sh`. A Vast
template may replace the entrypoint with its own `/.launch` script, so set the
instance's onstart field explicitly:

```bash
bash /opt/h3/boot.sh onstart
```

`onstart` joins the baked weight parts, starts key-only SSH (non-fatal), starts
ComfyUI detached on 8188, waits for it, runs the preflight and returns. It is
idempotent: when 8188 already answers it only runs the preflight. The plain
`boot` mode is the foreground entrypoint variant.

## Cold-start smoke on Vast.ai

`smoke_vast.py` reproduces the Content Factory path against a pinned image: it
rents one Vast.ai instance, waits for SSH and the tunneled ComfyUI, POSTs an
API graph, downloads the MP4 through `/view`, decodes it fully with PyAV on
the instance and destroys the instance in `finally`. It never installs
packages, downloads weights, runs `boot.sh` by hand or edits the graph outside
the allowed prompt, seed, filename and reference-image substitutions.

```bash
export VAST_API_KEY=...          # environment only, never a file or the CLI
python3 build/video-gen-2-minimax-h3/smoke_vast.py \
  --scenario lite \
  --digest sha256:<full manifest digest> \
  --image ghcr.io/slaid099/video-gen-2:minimax-h3-lite-v1 \
  --ssh-key ~/.ssh/id_ed25519 \
  --out /tmp/h3-smoke-lite
```

`lite` runs `video_minimax_h3_t2v_8.json` with the `VAEDecodeAudio` branch and
`CreateVideo.audio` removed; the result must have exactly 124 frames and no
audio track. `full` runs `video_minimax_h3_r2v_8.json`, uploads a generated
544x960 gradient PNG through `/upload/image` and wires its name into
`LoadImage`; the result must have 124 frames and an audio track. The image
reference sent to Vast.ai is always `--image@--digest`, so a mutable tag alone
is never enough.

Artifacts in `--out`: the native MP4, `manifest.json`, `instance.json` (written
immediately after creation for emergency recovery) and diagnostics such as
`prompt_error.json`, `history_error.json` or `failure.json`. A busy local
`--http-port`, a live instance labelled `h3-smoke`, a malformed digest or a
disk below 200 GB are rejected before a new instance is created. The tool
destroys the instance on success, generation error, timeout, HTTP error, SSH
failure and interruption, and confirms its absence through
`GET /api/v1/instances/`; if it is still visible after six delete attempts the
run fails and prints the instance id.

The paid run is a separate release step. The offline suite only mocks Vast,
SSH, HTTP and subprocess:

```bash
python3 -m unittest discover -s build/video-gen-2-minimax-h3/tests \
  -p 'test_smoke_vast.py' -v
```

## Offline checks

```bash
/start.sh verify                              # weights + composition, no GPU
bash /opt/h3/boot.sh preflight                # live node and model schema
python3 /opt/h3/validate_workflows.py         # workflows against /object_info
python3 /opt/h3/validate_workflows.py --profile lite   # outside the image
```

Inside the image every helper reads `/opt/h3/profile`, so no flag is needed.
`--profile full|lite` exists only for checks run against a checkout or a
mounted directory, and it fails closed when it contradicts the baked marker.
