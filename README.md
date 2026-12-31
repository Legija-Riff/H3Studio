# H3 Studio

Native Windows Rust/egui front end for MiniMax H3 FL2VA and Ref2VA workflows.

## Current implementation

- Native GUI with FL2VA / Ref2VA and pruned 20B / original 33B model selection.
- Prompt, duration, FPS, output folder and reference-media selectors.
- Starts the WanGP runtime through its Python session API (shared.api.init, get_model_schema, merge_settings_with_defaults, submit_task).
- Streams WanGP status, progress, logs and generated file paths into the UI.
- Uses WanGP for model loading, CUDA execution, sampling, video/audio VAEs, decoding and memory management. H3Studio does not claim to implement those model internals in Rust.
- Reads and validates a .safetensors header without loading tensor payloads.
- Dynamically probes the NVIDIA CUDA driver for diagnostics.
- Uses the shared black-and-gold Legija branding in the application UI and Windows executable icon. CI fetches the assets from https://github.com/Legija-Riff/brand-assets.

## Requirements

1. Windows 10/11 x64 and a current NVIDIA driver.
2. A WanGP installation whose shared/api.py exposes the session API used by the bridge.
3. The Python interpreter from that WanGP environment, with all of WanGP's dependencies installed.
4. The matching H3 model and required component files installed in WanGP's expected model directories.

The GUI does not install WanGP, download model weights, or bypass model availability checks. The selected model type must exist in the configured WanGP checkout and its required weights must be installed.

## Configure the backend

In H3 Studio:

- WanGP folder: select the WanGP repository root (the directory containing shared/api.py).
- Python: select the Python executable from that same environment, not an unrelated system Python.
- Output: optionally select a generation output directory.
- Choose FL2VA or Ref2VA and the model variant.
- Enter a prompt and optionally provide first/last frames, reference images, a reference video or an audio guide.
- Press Generate video. Backend messages and progress are shown in the activity panel.

Example paths for a local WanGP environment:

- WanGP folder: H:\Tools\Wan2GP
- Python: H:\Tools\Wan2GP\.venv\Scripts\python.exe

These are examples; use the actual directory and interpreter on the target PC. Older WanGP releases that do not contain the documented session API are not compatible with this bridge.

## Build

The supported project build is GitHub Actions on Windows. The workflow checks out the source, retrieves the shared branding assets, runs cargo test, builds the release executable, and uploads it as an artifact. Rust/Cargo does not need to be installed on the target PC.

## Architecture notes

The H3 path in WanGP handles multimodal packed audio/video tokens, reference conditioning, keyframes, sliding windows, VAE decoding and memory offload. The GUI deliberately delegates those operations to WanGP instead of shipping an incomplete native rewrite.

The model catalog records the FL2VA / Ref2VA checkpoint families and shared submodel names used by the inspected WanGP source. Model availability is determined by the configured WanGP installation at runtime.
