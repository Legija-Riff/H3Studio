# H3 Studio

Initial native Windows Rust application foundation for MiniMax H3 FL2VA and Ref2VA.

## Current implementation

- Selects FL2VA / Ref2VA and original / pruned architecture identifiers.
- Inspects a `.safetensors` header without loading or executing tensor payloads.
- Dynamically probes the NVIDIA CUDA driver through `nvcuda.dll` (no CUDA SDK link-time dependency).
- Includes unit tests for architecture mapping and malformed checkpoint rejection.

**This milestone is not an inference engine and does not generate video yet.** The H3 transformer, Qwen3-VL text encoder, video/audio VAEs, latent packing, sampling and CUDA kernels remain to be ported and validated against WanGP.

## Build

Install Rust stable with the MSVC target and Visual Studio Build Tools (C++ workload), then run:

```powershell
cargo test
cargo build --release
```

The executable is `target\release\h3-studio.exe`.

## Source basis

Model architecture identifiers and checkpoint names are taken from WanGP's `defaults/minimax_h3_fl2va*.json` and `defaults/minimax_h3_ref2va*.json`. The source archive's model-specific notices and licenses must be reviewed and retained before redistribution.

## Source-derived model catalog

`model_catalog.json` records all four exact architecture IDs and checkpoint URLs from the corresponding WanGP default definitions. Shared component filenames are transcribed from `models/minimax_h3/constants.py`:

- `Qwen3-VL-32B-Instruct` text encoder directory
- `MiniMax-H3-video_vae_fp16.safetensors`
- `MiniMax-H3-audio_vae_fp32.safetensors`
- `minimax_h3_latent_upscaler_3d_bf16.safetensors`
- Additional video VAE variants listed in the catalog

The catalog intentionally does not claim that these files are loaded by the current executable.
