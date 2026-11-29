# SyncTile history

> These are early experiments. The first 4K outputs were upscaled, not native 4K. See [README](../README.md) for the current version.

Links to the first-version clips (release v0.1.0) are not listed here.

## Current and first version compared

This repository started in October 2026 with one script, `synctile_h3.py`. Since then the work moved on. The tile step is now a ComfyUI node, and a full pipeline, SyncTile Studio, is built around it. **If you want to use SyncTile today, use the current version.**

| | First version (0.1) | Current version (0.3.1) |
|---|---|---|
| How you use it | One script | The `SyncTileRefine` node with a ready workflow, or SyncTile Studio |
| What you give it | A text prompt | Your own video (node) or a JSON scene file (Studio) |
| Sizes | 4K | 1080, 2K and 4K. Studio also makes 720 |
| Tile step | Three steps with the 8-step turbo LoRA | One step, no LoRA |
| Time of the 4K pass, 5 s clip | About 9 minutes | About 3.5 minutes |
| Faces | No extra pass | Eye pass at 720 and 1080, face and motion pass at 2K and 4K |
| Last step at 4K | Unsharp mask | RTX Video Super Resolution quad pass (horizontal 4K, in Studio) |
| Length | One clip, tested at 5 seconds | Many shots with reference images, or one 30 second take. The node refines a 30 second clip in time windows |

The two times come from different clips on the same RTX 4090. Read them as a guide.

**You have an older copy?** If you cloned this repository before 17 November 2026, go to its folder and run `git pull`. Then you have the current version.

The first version is not gone. Its script, its clips and its measurements are in the sections below.

## Examples (release v0.2.0)

These videos come from the current version. The image at the top of this page is one frame from the 4K example. The videos are release files. Each video comes from one scene file in `examples/`, with no edit after the render.

| Video | Scene file | What it shows |
|---|---|---|
| [Pickle jar, 4K with RTX](https://github.com/alaintural/synctile-h3/releases/download/v0.2.0/pickle-jar-4k-rtx.mp4) (30 MB) | `examples/demo_pickle_4k.json` | One shot at 3840x2160: SyncTile, the face and motion pass, then the RTX quad pass. |
| [Pickle jar, 4K](https://github.com/alaintural/synctile-h3/releases/download/v0.2.0/pickle-jar-4k.mp4) (20 MB) | `examples/demo_pickle_4k.json` | The same run before the RTX quad pass. |
| [Pickle jar, 1080](https://github.com/alaintural/synctile-h3/releases/download/v0.2.0/pickle-jar-1080.mp4) (4 MB) | `examples/demo_pickle.json` | One shot at 1920x1080: SyncTile and the full-frame eye pass. |
| [Coffee, single take, 720](https://github.com/alaintural/synctile-h3/releases/download/v0.2.0/coffee-single-take-720.mp4) (20 MB) | `examples/demo_coffee_take.json` | One 30 second take from three blocks at 1280x720. No SyncTile and no eye pass. |

Download a video to see it at full quality. The browser player of GitHub can scale it down.

## SyncTile Studio

SyncTile Studio turns a JSON scene file into a MiniMax H3 video. It runs on a local ComfyUI.

The pipeline has these steps:

1. **Base.** The H3 Continuity extension renders all shots at 1344x768 (25 steps, with reference images).
2. **SyncTile.** For 1080, 2K and 4K, the base latent goes through the MiniMax H3 latent upscaler. Then synchronized tiles refine it in one step. The decode is one tiled VAE decode.
3. **Eye pass.** An optional second pass with the identity references at low denoise (0.2, 8 steps). At 720 and 1080 it runs on the full frame. At 2K and 4K it is a face and motion pass: each face and the box with the most motion are cropped, processed at 1280x1280 and laid back over the frame.
4. **Assembly.** Crop, cut, audio tail (L-cut) and concat with ffmpeg. Horizontal 4K also gets an RTX Video Super Resolution quad pass.

The example videos are in [Examples](#examples-release-v020).

### Use

```
python studio.py examples/single_shot.json --dry     # print the prompts only
python studio.py examples/single_shot.json           # render
```

Requirements, setup, the scene file, the modes and the limits are in [STUDIO.md](../STUDIO.md).

### Status

Studio is a research release. The code is the code we use on one Windows machine with one RTX GPU. We did not test it on Linux or macOS. Read "Limits" in `STUDIO.md` before you use it.

## What SyncTile adds

Tiled upscaling is not new. MultiDiffusion (Bar-Tal et al., 2023) showed that diffusion tiles stay coherent if they are fused at every denoising step, and the MiniMax H3 community already has tiled upscalers (MMH3 Split Upscale). What this repo adds:

1. **Per-step synchronization on MiniMax H3's joint audio-video latent.** Each tile runs one sampling step at a time through ComfyUI. After every step all tiles are blended with linear overlap weights in latent space and the next step starts from the shared result. The GPU only ever holds one tile.
2. **One shared noise image for the whole canvas**, cut per tile, so overlaps start identical.
3. **Latent upscaling instead of pixel upscaling as the input**, and **one decode of the full canvas**, so there is no pixel seam to hide.
4. **Measured, including what did not work** (below), plus a shimmer metric that matched what we saw in playback when a standard sharpness score did not.

The diagram shows the first version: three steps, from sigma 0.878. The current version does the same in one step, from sigma 0.45.

```
fast clip 1344x768 ──VAE──> latent ──MiniMax H3 latent upscaler──> 4K latent (3840x2160)
                                                                        │ + shared noise at sigma 0.878
        for step in 6..8:                                              ▼
            for each of 9 tiles (one at a time):  MiniMax H3, 1 step ──> tile latent
            blend all 9 tiles (overlap ramps) ──> canvas latent        (tiles agree before the next step)
                                                                        ▼
                                            decode once ──> 4K video ──> light unsharp mask (optional)
```

## Results of the first version

We made these measurements in October 2026 with the first version (`synctile_h3.py`). They show why the method works. All numbers on one RTX 4090, same prompts and seed. Details and caveats are in the [write-up](https://pixedi.com/lab/minimax-h3-4k-synctile).

### Speed (1344 x 768, 141 frames)

| Setup | Time | Speed-up | SSIM motion / face |
|---|---|---|---|
| 25 steps, no speed-up | 562 s | 1.00x | reference |
| EasyCache 0.20 | 325-369 s | 1.5-1.7x | 0.85 / 0.96 |
| LazyCache 0.20 | 346-391 s | 1.4-1.6x | 0.85 / 0.96 |
| TeaCache 0.25 | 195 s | 2.9x | 0.58 / 0.75 (composition drifts) |
| int8 attention | 304-307 s | 1.85x | 0.70 / 0.91 |
| 8-step LoRA | 199 s | 2.8x | own reference |
| **8-step LoRA + int8 attention** | **114-117 s** | **4.9x** | 0.69 / 0.92 vs 8 steps |
| SageAttention 2.2 | 1,127 s | 0.5x | bit-identical output |

![Same frame: 8 steps, 8 steps + int8, 8 steps + TeaCache](eight-steps-int8-teacache.webp)

### Holding tiles together (2688 x 1536, 5 s)

| Method | Time | Result |
|---|---|---|
| Four quarters generated separately | 406 s | Four different scenes |
| Four tiles, each finished on its own | 430-438 s | Moving objects shift, eyes can disagree |
| + fifth tile over the seams | 541-550 s | Fixes the center only, slowest |
| + frequency lock | 430-438 s | Double edges on moving objects |
| **SyncTile (per-step sync)** | **243-272 s** | No seam, eyes agree |

![Four quarters generated separately: four different scenes](naive-four-quadrants.webp)

![Four tiles finished separately: the eyes disagree](four-tiles-eye-drift.webp)

![Eye region: base, four tiles / SyncTile, four tiles + center tile](eye-region-methods.webp)

![Drone shot at the seam crossing: base, four tiles, SyncTile](drone-tiles-vs-sync.webp)

### 4K routes compared (same base clips, 5 s, café / drone)

| Route | Time | Fidelity to base (SSIM) | Shimmer (plain resize ≈ 1.5) |
|---|---|---|---|
| **SyncTile** | **542 / 549 s** | 0.87 / 0.81 | **1.62 / 1.60** |
| MMH3 Split Upscale | 605 / 601 s | 0.84 / 0.79 | 1.68 / 1.66 |
| SeedVR2 7B (block swap) | 2,097 / 2,085 s | 0.96 / 0.95 | 3.00 / 2.45 |

*Shimmer* = mean frame-to-frame change of the finest detail layer (frame minus Gaussian blur, sigma 2) on a full-resolution 1024 px center crop. SeedVR2 looked sharpest on single frames and scored highest on Laplacian sharpness, but its texture boiled in playback; the shimmer score caught that. Split Upscale gave more fine texture and shifted the face slightly. SeedVR2 ran out of memory at 4K with default settings on 24 GB.

![SyncTile vs MMH3 Split Upscale at 4K](synctile-vs-split-face.webp)

The optional last step, an unsharp mask (5 x 5, amount 1.0), was matched to a manual sharpening pass in an editor: fine detail +27%, shimmer 2.1.

## The first version (0.1)

This is how SyncTile looked in October 2026. We keep it because the measurements in "Results" come from it, and because the script still works.

![A MiniMax H3 clip taken to 4K with the first version](cover-4k-frame.webp)

- It was one script, `synctile_h3.py`, with two modes: `fast` (8-step LoRA and int8 attention, 562 s -> about 115 s) and `4k`.
- A 5 second 4K clip took about 11 minutes: about 2 for the fast clip and about 9 for the tile pass.
- It made one clip from a text prompt. It had no node, no pass for faces and no RTX step.

The current version changed all three points. For new work, use the node or Studio.

### Quick start with synctile_h3.py

Requirements:

- ComfyUI recent enough to include the MiniMax H3 nodes, `ModelAttentionBackend` ("comfy kitchen attention") and the LTXV audio-video latent nodes
- Custom node [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) and its 3D model in `models/latent_upscale_models`
- MiniMax H3 weights, text encoder, VAEs and the 8-step turbo LoRA (file names at the top of `synctile_h3.py`; edit them if yours differ)
- Python 3.10+ with `torch` and `safetensors` (`pip install -r requirements.txt`), and `ffmpeg`
- 24 GB VRAM for 4K (tested on an RTX 4090)

Start ComfyUI, then:

```bash
export COMFYUI_INPUT=/path/to/ComfyUI/input
export COMFYUI_OUTPUT=/path/to/ComfyUI/output    # ComfyUI's output folder (or its --output-directory)

python synctile_h3.py fast "A drone shot over a red-rock canyon at golden hour" --seconds 5
python synctile_h3.py 4k   "A drone shot over a red-rock canyon at golden hour" --seconds 5 --name canyon
python synctile_h3.py 4k   --prompt-file prompt.txt --sharpen 0      # no sharpening
python synctile_h3.py 4k   "A drone shot over a red-rock canyon at golden hour" --size 1920x1088   # 1080p
```

`--size WxH` sets the target of the SyncTile pass (default 3840x2160). Both sides must be multiples of 16. At 1920x1088 the canvas needs 4 tiles instead of 9: a 5 s clip took 200 s for the tile pass on an RTX 4090 (plus 104 s for the fast clip).

Output goes to `./synctile_output/`: the fast 1344 x 768 clip, the 4K clip, the sharpened 4K clip and a JSON log. Intermediate latents land in `<ComfyUI output>/synctile/_tmp/` and can be deleted.

### Limits of synctile_h3.py

- 4K was tested on 5-second clips (124 frames). Longer clips make every tile heavier and may not fit in 24 GB.
- MiniMax H3 length rule: 17n + 5 frames at 24 fps; `--seconds` is rounded.
- The 4K pass re-draws fine detail, so fast-moving objects can move a few pixels against the base clip. Fast water and mist stay as soft as in the base.
- Refining the last 4 of 8 steps instead of 3 took 2-4 minutes longer, added no visible detail and moved things slightly.
- `synctile_h3.py` is a script that drives ComfyUI's HTTP API. For a node, see "ComfyUI node and workflow" in the [README](../README.md).