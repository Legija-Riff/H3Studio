# H3 Studio

Native Windows application foundation for MiniMax H3 FL2VA and Ref2VA.

## Portable configuration\n\nH3 model configuration is embedded in the executable. On first launch, H3 Studio creates `conf/` beside the executable and writes the official FL2VA, Ref2VA, visual VAE, and audio VAE configuration files plus `conf/app.json`. Existing user-edited configuration files are preserved. No WanGP installation, Python runtime, Hugging Face configuration download, or network connection is required to initialize configuration. The portable application also creates `models/`, `outputs/`, `cache/`, and `logs/` beside the executable. Model weights are external: users can point H3 Studio at a local model directory; Hugging Face model download/catalog support is being built separately.\n\n## Current status

- Compact Rust/egui desktop UI for FL2VA and Ref2VA model inspection, with the shared Legija brand mark in the window and application header.
- Safetensors validation and memory mapping, including Hugging Face shard-index discovery, so selecting one indexed shard opens the complete transformer checkpoint without mapping unrelated files.
- Checkpoint detection recognizes WanGP pruned H3 key names (including wrapped prefixes), Diffusers H3 names, and partial H3 components. Official Hugging Face task-root layouts are resolved separately for FL2VA and Ref2VA, including `visual_vae` and `audio_vae` config paths.
- Diagnostic text is selectable and the complete report can be copied from one control.
- Windows CUDA loading explicitly registers the actual app-local DLL directory before resolving CUDA/cuBLAS dependencies. The release workflow checks required CUDA runtime DLLs and stages the matching MSVC runtime.
- Native CUDA execution: device enumeration, VRAM reporting, opaque device buffers, host/device transfer, FP32/BF16 GEMM, BF16 Linear, RMSNorm, SwiGLU, continuous three-axis RoPE, tiled BF16 attention, pruned AdaLN projection, transformer-block execution and layerwise stack APIs.
- Native text-conditioning path: Qwen3-VL text tokenization/embedding lookup, 50 language layers, H3 condition projection and two-block token refiner.
- Native H3 latent path: WanGP-compatible video/audio patch packing and FP32 input projections, text/audio/video packed-sequence assembly, 50-layer transformer execution, final modality heads, inverse latent packing and coupled video/audio Euler denoising loop.
- CUDA 12.8.1 build targets SM 80, 86, 89 and 90, including the RTX 3060.

**The full video/audio generator is not complete yet.** The core now contains a callable native FL2VA latent denoising loop, but the desktop UI does not yet drive it end-to-end. Visual/audio VAE execution, latent geometry and seeded initialization, output media muxing, reference-conditioned Ref2VA, and final UI wiring remain incomplete. Qwen3-VL visual input is not implemented; the current text path is text-only. The H3 tiled attention path accepts up to 32,768 packed tokens but is a correctness-first O(N²) implementation, not production FlashAttention. The older reference-attention API remains capped at 4,096 tokens. Compilation is not numerical parity: real-GPU comparison against WanGP and end-to-end validation remain release gates.

Numerical parity against upstream reference tensors and real-GPU end-to-end validation remain release gates.

## Architecture

- Rust GUI -> versioned C ABI -> native C++/CUDA DLL.
- CUDA C++ kernels for H3-specific operations; cuBLAS for matrix multiplication.
- Native safetensors/config/tokenizer/model loading.
- CPU/RAM weight residency and GPU offload for low-VRAM cards.
- Native video/audio decode, encode and mux.
- No WanGP, Python, PyTorch, Diffusers, ComfyUI or external inference server at runtime.

Diffusers is a design reference for modular pipeline orchestration, not a runtime dependency. See [docs/NATIVE_CUDA_RUNTIME.md](docs/NATIVE_CUDA_RUNTIME.md) and the verified [H3 component specification](docs/H3_MODEL_SPEC.md).

## Portable deployment boundary

The release will bundle only the redistributable CUDA/cuBLAS runtime DLLs required by the backend, built and packaged from one pinned CUDA Toolkit version. Users will not need the CUDA Toolkit or nvcc installed. The package also carries the matching app-local Microsoft Visual C++ runtime DLLs. Users need a compatible NVIDIA display driver only; the driver-provided `nvcuda.dll` must never be bundled.

The native backend is initially pinned to CUDA 12.8.1 and targets SM 80, 86, 89 and 90. The BF16 execution path requires Ampere or newer; SM 86 (RTX 3060) is included. Runtime DLL versions must not be mixed across toolkit releases.

## Build and CI

The Windows workflow runs on pushes to the portable CUDA branch, tests the Rust application, builds the native CUDA DLL, stages the required app-local CUDA/cuBLAS runtime DLLs, and assembles a single portable Windows package. Obsolete runs, artifacts and caches are pruned by the workflow.

GitHub-hosted Windows runners generally have no NVIDIA GPU. CI can prove compilation and linking, but GPU execution of the cuBLAS self-test must be validated on a real CUDA machine before a release is declared GPU-tested.

## Model catalog

`model_catalog.json` records FL2VA / Ref2VA original and pruned architecture identifiers and checkpoint sources. It is a catalog, not a claim that those weights are currently loaded by the executable.

Model weights and component files have their own licenses. NVIDIA runtime DLL redistribution must follow the license terms for the exact CUDA Toolkit/cuBLAS components shipped.
