# SyncTile for MiniMax H3

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23196934.svg)](https://doi.org/10.5281/zenodo.23196934)

## Empire of One | 4K showcase

[![Empire of One, 8 seconds from the 4K trailer](https://github.com/alaintural/synctile-h3/releases/download/empire-of-one/eo_preview.gif)](https://github.com/alaintural/synctile-h3/releases/download/empire-of-one/empire-of-one-4k.mp4)

**[Watch in 4K on YouTube](https://youtu.be/XJfSn6ZohYQ)** · [Download the 4K file](https://github.com/alaintural/synctile-h3/releases/download/empire-of-one/empire-of-one-4k.mp4) (166 MB) · [Release notes](https://github.com/alaintural/synctile-h3/releases/tag/empire-of-one)

An 87-second cinematic trailer. About 58 shots, generated locally on a single RTX 4090 with MiniMax H3 and SyncTile (version 0.3.1). No camera. No crew. No set.

## What is SyncTile

MiniMax H3 is an open-weights video model that also generates sound. On a 24 GB card it tops out around 1344 x 768. SyncTile takes that clip up to 1080p, 2K or 4K (3840 x 2160). The MiniMax H3 latent upscaler enlarges the latent. Then overlapping tiles refine it, and their latents are **blended after every sampling step**. One decode makes the video. You get no seams, and the eyes agree between tiles.

It comes as a ComfyUI node with a ready workflow. SyncTile Studio, a scene-file pipeline for full videos, is described in [STUDIO.md](STUDIO.md).

**Have an older copy?** Run `git pull` in its folder to get the current version.

## ComfyUI node and workflow

You give the workflow a video. It gives you the same video at 1080, 2K or 4K.

**Install**

1. Go to `ComfyUI/custom_nodes`.
2. Run `git clone https://github.com/alaintural/synctile-h3`.
3. Restart ComfyUI.

No git? Copy `comfy_node_synctile.py`, `comfy_node_stream_save.py`, `comfy_node_vae_settings.py` and `comfy_node_pipe_save.py` into `ComfyUI/custom_nodes`.

You get four nodes: `SyncTileRefine`, `SyncTileStreamSave`, `H3VAEAyar` and `H3BoruKaydet`. You also need the MiniMax H3 core nodes, `MinimaxH3LatentUpscaler3D` (Comfyui_Minimax_h3_latent_Upscaler) and these models: `minimax_h3_fl2va_pruned_int8_convrot` (20 GB), the text encoder, the video VAE, the audio VAE and the latent upscaler. The workflow uses our file names. Change them in the loader nodes if yours are different.

**Use the workflow**

1. Drag `workflow_synctile_upscale.json` into ComfyUI.
2. In "Load Video", select your video. It must have an audio track.
3. In the H3 prompt node, describe the video: the look, the place, the people and what they do.
4. In the latent upscaler node, set the size.
5. Run.

| size | width x height | tiles | time for a 5 s clip on our GPU |
| --- | --- | --- | --- |
| 1080 | 1920 x 1088 | 4 | about 2 minutes |
| 2K | 2560 x 1440 | 4 | about 2 minutes |
| 4K | 3840 x 2160 | 9 | about 3.5 minutes |

`workflow_synctile_upscale_api.json` is the same workflow in API format, for scripts.

**Inputs of `SyncTileRefine`**

| input | meaning |
| --- | --- |
| `guider` | `BasicGuider` with the H3 model and your prompt |
| `sampler` | `KSamplerSelect`, "euler" |
| `sigmas` | `ManualSigmas`, "0.45, 0". We use and tested one step |
| `video_latent` | the latent from the latent upscaler |
| `audio_latent` | the audio latent of the same clip. The audio is not changed |
| `tile_width`, `tile_height` | 1472 x 896 for horizontal video |
| `seed` | noise seed |
| `window_frames` | optional, for long clips: frames in one time window (124, 141 or 243). 0 = off |
| `window_overlap` | frames that two neighbour windows share (22, 39 or 56). 39 is the default |

**Good to know**

- Tested with 5 second clips (124 frames, 24 fps), horizontal. For vertical video, swap width and height in three nodes: the image scale (768 x 1344), the tiles (896 x 1472) and the upscaler size. We did not test this.
- The workflow has no eye pass, no face and motion pass and no RTX step. Those are in Studio.
- The int8 model and the bf16 model (38 GB) gave the same result in our test. The bf16 file took 26% to 60% more time and 10 to 28 GB more RAM.

## Long clips and less memory

- **Time windows.** Set `window_frames` (we use 124) and `window_overlap` (we use 39). The node also cuts the clip on the time axis and blends the windows after every step. VRAM use does not grow with the length of the clip. Use a clip of 17k+5 frames (for example 124, 362 or 719 frames at 24 fps).
- **Streamed save.** `SyncTileStreamSave` sends each decoded part to ffmpeg. RAM use does not grow with the length of the clip. The workflow uses this node.
- **Low VRAM.** With `--reserve-vram 14` and tiles of 768 x 448, a 15 s 1080 clip finished in 460 s and used about 11 GB of VRAM. We did not test this on a real 12 GB card.

## Results

All numbers are from one RTX 4090 (1920 x 1088, int8 model, version 0.3.1).

| test | frames | time | ComfyUI RAM |
| --- | --- | --- | --- |
| 15 s, windows 124 / 39, streamed save | 362 | 380 s | about 53 GB |
| 30 s, windows 124 / 39, streamed save | 719 | 580 s | about 62 GB, no growth during the decode |
| 30 s, windows 124 / 39, `VAEDecodeTiled` | 719 | 880 s (with model load) | 93 GB |

Most of the RAM here holds the models. Write-up: [pixedi.com/lab/minimax-h3-4k-synctile](https://pixedi.com/lab/minimax-h3-4k-synctile).

Earlier versions and their history: [docs/HISTORY.md](docs/HISTORY.md)

## Safety

- The `SyncTileRefine` node is plain Python. It reads no files, writes no files and uses no network.
- The two save nodes, `SyncTileStreamSave` and `H3BoruKaydet`, write only inside the ComfyUI output folder. Since 0.3.1 they refuse a drive letter, a root path, a network share and `..` in `filename_prefix`. If you have 0.3.0 or older, please update.
- Studio does more: it stops and starts ComfyUI, and it ships one ONNX file (the YuNet face detector).

## Model license

This repo contains no MiniMax H3 weights. The only model file here is the YuNet face detector (`face_detection_yunet_2023mar.onnx`, from the OpenCV Zoo, MIT license). Bring your own MiniMax H3 weights and check the MiniMax H3 license terms for your region and use case. The MIT license below covers this code, not the model.

## Credits

- MiniMax for releasing MiniMax H3
- ComfyUI and its MiniMax H3 / LTXV latent nodes
- MultiDiffusion: Bar-Tal, Yariv, Lipman, Dekel, *MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation*, ICML 2023
- [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) (latent upscaler, MMH3 Split Upscale)
- [ComfyUI-MiniMaxH3-TeaCache](https://github.com/Icyoung/ComfyUI-MiniMaxH3-TeaCache): in our tests the step counter was not reset when the same settings ran twice, so the second run used no caching; resetting `state` when `step_idx >= total_steps` fixed it
- [pepikir/minimax-h3-speedup](https://github.com/pepikir/minimax-h3-speedup) for the EasyCache notes
- ComfyUI-H3-Continuity-Studio and ComfyUI-H3-Multishot: Studio uses them for the base pass and for single-take scenes
- OpenCV YuNet: the face and motion pass of Studio finds faces with it
- FreeNoise: Qiu et al., *FreeNoise: Tuning-Free Longer Video Diffusion via Noise Rescheduling*, ICLR 2024. The time windows use the same idea of windows that overlap and are blended

## Used by

- [NyckM/Bruxosdovfx-SyncTile-MiniMax-H3-v5.4](https://github.com/NyckM/Bruxosdovfx-SyncTile-MiniMax-H3-v5.4)
- [zeroleloushe/H3ZeroStudio](https://github.com/zeroleloushe/H3ZeroStudio)

## Citation

If SyncTile helps your work, please cite it (see `CITATION.cff`):

```
Tural, A. (2026). SyncTile for MiniMax H3: synchronized-tile 4K refinement and speed benchmarks (Version 0.3.1). Pixedi AI Lab. Zenodo.
https://doi.org/10.5281/zenodo.23196934
```

## License

MIT. Copyright (c) 2026 Alain Tural, Pixedi. See `LICENSE` and `CITATION.cff`.

Made by [Alain Tural](https://github.com/alaintural) at [Pixedi AI Lab](https://pixedi.com/lab).
