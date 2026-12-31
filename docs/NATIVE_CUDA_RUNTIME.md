# H3Studio native CUDA runtime

## Deployment contract

H3Studio is a native Windows application. The Rust UI calls a versioned C ABI exported by `h3_cuda.dll`. The DLL is built from C++/CUDA and links to the CUDA Runtime and cuBLAS. The release package carries the redistributable CUDA DLL dependencies next to the application; it does not ask the user to install the CUDA Toolkit, nvcc, Python, PyTorch, Diffusers, ComfyUI, or a model server.

An NVIDIA display driver remains mandatory. CUDA applications communicate with the GPU through the installed driver (`nvcuda.dll` on Windows). A bundled CUDA Runtime does not and cannot replace that kernel-mode/user-mode driver stack. The release must report a clear minimum-driver requirement and fail with a useful diagnostic when the installed driver is too old.

## Build-time versus run-time

- Build-time only: CUDA Toolkit 12.8.1, MSVC, CMake, CUDA headers, nvcc, cuBLAS development import libraries.
- Bundled runtime: only the CUDA/cuBLAS DLLs actually required by the linked backend, copied from the matching toolkit distribution after checking NVIDIA redistribution terms.
- System prerequisite: a compatible NVIDIA display driver. The package stages the matching app-local Microsoft Visual C++ runtime DLLs.
- Never bundle `nvcuda.dll`; it belongs to the NVIDIA driver.
- Never search arbitrary CUDA Toolkit installations at runtime. Resolve the app-local runtime directory first and load the backend from the application directory.

CUDA 12.8.1 is the initial pinned build baseline. The BF16 execution path targets compute capability 8.0 and newer (Ampere+); the initial native binaries are compiled for SM 80, 86, 89 and 90. Do not silently mix DLLs from different CUDA toolkit releases. Revisit the baseline only as a deliberate release/driver compatibility change.

## Runtime layers

1. Rust/egui front end: project selection, task inputs, progress, logs, model catalog and device/memory view.
2. Stable C ABI: opaque runtime/session handles, version negotiation, structured errors, cancellation and progress callbacks.
3. Native model runtime: safe safetensors reader, JSON/config parser, tokenizer, tensor metadata, weight residency and CPU/GPU offload.
4. CUDA execution: CUDA C++ kernels for custom H3 operations; cuBLAS for GEMM; cuDNN only where a measured operation benefits from it. Keep TensorRT optional until its graph coverage and dynamic-shape support are proven for H3.
5. H3 pipeline: FL2VA and Ref2VA orchestration, Qwen3-VL text encoding, multimodal token/latent packing, Omni Transformer blocks, scheduler/sampler, visual VAE, audio VAE, and synchronized muxing.

Diffusers is used as a *conceptual pipeline reference*, not linked or embedded. H3's actual component graph and tensor semantics must be implemented from the model configuration and validated against known reference outputs.

## First native milestone

The initial DLL exposes device enumeration, opaque device buffers, FP32/BF16 GEMM, and BF16 RMSNorm/SwiGLU, H3 three-axis RoPE, correctness-first packed-sequence BF16 self-attention with additive masks (up to 4,096 tokens), PyTorch-layout BF16 Linear, and a native H3 transformer-block orchestration path; CUDA free-memory reporting, and a memory-mapped BF16 tensor upload path with a 256 MiB safety reserve. This proves:
- Rust can load a stable native ABI and resolve the native execution functions.
- The CUDA runtime can enumerate devices and allocate GPU memory.
- cuBLAS can execute a matrix multiplication and return a numerically checked result.

It does **not** load H3 weights or perform H3 inference. That claim is reserved for a later milestone after real model tensors have been parsed and an H3 component has been executed and numerically validated.

## RTX 3060 12 GB target

The RTX 3060 (SM 86) supports the BF16 execution path, but its 12 GB VRAM cannot hold the full H3 pipeline in BF16. The runtime must be designed around quantized transformer weights, CPU/RAM residency, asynchronous layer/block transfers, pinned host buffers, activation-aware memory budgeting, and selective GPU residency. Do not assume that quantizing the transformer alone makes the entire pipeline fit: text encoder, visual VAE, audio VAE, attention workspaces and output latents all consume memory.

Initial kernel support should prioritize the actual released H3 checkpoint dtypes and operations. Avoid inventing a generic quantization format; inspect tensor metadata and the reference implementation's exact packing/scales/zero-points before implementing an INT8 or low-bit loader.

## CI and validation

GitHub Actions can compile the DLL against a pinned CUDA Toolkit. Standard hosted Windows runners do not provide an NVIDIA GPU, so CI can validate compilation, linking, ABI exports and CPU-side tests, but cannot claim a successful GPU execution test. The cuBLAS self-test must be run on a real CUDA machine before publishing a release.

## Licensing and redistribution

The build must retain NVIDIA notices and comply with the CUDA Toolkit/cuBLAS redistribution terms for the exact libraries shipped. Model weights and model-specific dependencies have separate licenses; the application must not imply that model weights are included in the program binary.


## Concrete H3 port plan

The H3 implementation is a model-specific multimodal pipeline, not a generic UNet wrapper. The native pipeline must preserve the model's released component boundaries and exact tensor semantics:

1. Parse task config and inputs for FL2VA or Ref2VA.
2. Tokenize text and run the Qwen3-VL text encoder; process image/video/audio references through the corresponding input processors and encoders.
3. Encode visual/audio conditions into their model-specific latent representations.
4. Pack text, visual and audio tokens/latents into the H3 multimodal sequence with the correct modality masks and temporal/spatial position encoding.
5. Execute the H3 Omni Transformer and its exact attention/MLP/norm/residual blocks.
6. Apply the released distilled sampling schedule and update all modality latents.
7. Decode video latents with the H3 visual VAE and audio latents with the H3 audio VAE.
8. Synchronize timestamps, encode streams and mux the final video/audio output.

Tensor dimensions, RoPE variants, attention masks, packed quantization scales, layer ordering and sampler coefficients must be transcribed from the released model configs/checkpoint metadata and cross-checked against known reference tensors. Do not substitute a conventional Diffusers UNet or assume ordinary SD/Flux tensor layouts.

### Native library responsibilities

| Library | Role |
|---|---|
| CUDA Runtime | Device/context management, allocations, streams, events and async copies |
| cuBLAS / cuBLASLt | Dense GEMM, mixed precision and supported quantized matrix products |
| CUTLASS | Custom Tensor Core GEMM and fused kernels for H3-specific layouts/dtypes |
| CUB / CCCL | Reductions, scans and device-side utility primitives |
| cuDNN (optional) | Optimized 2D/3D convolutions and normalization where benchmarks justify it |
| cuFFT (optional) | Only if the audio path requires FFT-based transforms |
| Custom CUDA kernels | H3 RoPE, multimodal packing, attention masks, quantized dequantization and operations not covered efficiently by vendor libraries |

Compile the CUDA kernels into the DLL. Avoid runtime NVRTC compilation in the first release; it complicates deployment and adds another runtime dependency. CUDA Graph capture can be introduced later for stable repeated denoising shapes.

TensorRT is not the primary execution engine. It may accelerate isolated, well-supported subgraphs after correctness is established, but H3's multimodal sequence packing, dynamic reference inputs and custom attention behavior must not be forced into a TensorRT graph prematurely.

### Execution milestones

- **M0 — CUDA smoke test:** enumerate devices and pass cuBLAS SGEMM. This is the current backend target.
- **M1 — Tensor foundation:** map safetensors payloads, validate tensor shapes/dtypes/offsets, implement device buffers and host-pinned staging.
- **M2 — Numeric primitives:** compare CUDA implementations of RMSNorm, RoPE, SiLU/SwiGLU, reductions, BF16/FP16/FP8/INT8 conversions and GEMM against CPU reference vectors.
- **M3 — Text encoder:** load and execute the Qwen3-VL component block-by-block, including attention and tokenizer parity.
- **M4 — H3 transformer:** reproduce one Omni Transformer block, then the full stack, with deterministic latent/tensor comparisons.
- **M5 — VAEs and sampler:** validate visual/audio encode/decode and the exact distilled sampling loop.
- **M6 — End-to-end tasks:** FL2VA first, then Ref2VA, followed by output synchronization and packaging.

Each milestone must have numerical tests and a clear pass/fail criterion. UI controls must remain disabled until the corresponding backend capability exists.
