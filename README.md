# H3 Studio

Native Windows application foundation for MiniMax H3 FL2VA and Ref2VA.

## Current status

- Rust/egui desktop UI with FL2VA / Ref2VA and original / pruned model selection.
- Safetensors metadata validation (dtype, shape, byte counts and non-overlapping contiguous ranges) without loading or executing tensor payloads.
- CUDA driver diagnostics.
- **New native CUDA backend foundation:** C++/CUDA DLL, stable C ABI, CUDA device enumeration, device tensor buffers, host/device transfer, cuBLAS SGEMM and a Windows CUDA 12.8.1 package workflow.
- App-local CUDA runtime packaging is being established; the NVIDIA display driver remains a required system prerequisite.

**This is not yet an H3 inference engine and does not generate video.** The native CUDA milestone proves only the GPU runtime and cuBLAS execution path. H3 model-component loading, Qwen3-VL text/vision encoding, Omni Transformer execution, video/audio VAEs, multimodal latent packing, scheduler-to-model integration and synchronized output remain to be implemented and validated.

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

The native backend is initially pinned to CUDA 12.8.1 and targets common NVIDIA architectures including SM 86 (RTX 3060). Runtime DLL versions must not be mixed across toolkit releases.

## Build and CI

The Windows workflow builds the Rust UI and native CUDA DLL together, stages the required app-local CUDA/cuBLAS runtime DLLs, and assembles a single portable ZIP package. GitHub Actions artifact storage is currently at quota, so the upload step is allowed to fail without hiding compilation failures.

GitHub-hosted Windows runners generally have no NVIDIA GPU. CI can prove compilation and linking, but GPU execution of the cuBLAS self-test must be validated on a real CUDA machine before a release is declared GPU-tested.

## Model catalog

`model_catalog.json` records FL2VA / Ref2VA original and pruned architecture identifiers and checkpoint sources. It is a catalog, not a claim that those weights are currently loaded by the executable.

Model weights and component files have their own licenses. NVIDIA runtime DLL redistribution must follow the license terms for the exact CUDA Toolkit/cuBLAS components shipped.
