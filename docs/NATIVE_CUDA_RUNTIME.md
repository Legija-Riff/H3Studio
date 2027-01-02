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

## Current native source milestone

The current source defines a versioned C ABI 1.0.10 and implements:
- Device enumeration, VRAM reporting, opaque CUDA buffers and Safetensors-to-GPU BF16 uploads.
- Row-major FP32/BF16 GEMM, BF16 Linear, and FP32 Linear+bias projection paths that consume checkpoint weights in [out_features, in_features] layout. The FP32 path uses cuBLAS SGEMM followed by a native bias-add kernel and rejects mismatched devices, undersized buffers and all buffer aliasing.
- BF16 RMSNorm, SwiGLU, H3 three-axis RoPE and a correctness-first packed-sequence self-attention reference kernel with optional additive masks (maximum 4,096 tokens).
- An H3 transformer-block orchestration function: pre-RMSNorm, per-token AdaLN, Q/K/V projections, Q/K RMSNorm, RoPE, full self-attention, output projection and gated residual, followed by the second RMSNorm/AdaLN, SwiGLU FFN and gated residual.
- A native FP32 pruned AdaLN path: interpolate the checkpoint-wide `adaln_t_table` at each token timestep, gather video/text/audio modality rows, apply each block's FP32 low-rank projection and emit FP32 shifts/scales plus BF16 gates.
- Original fused QKV layouts are selected explicitly (per-head interleaved or stacked); original `[gate; value]` FFN weights are reordered to the native `[value; gate]` SwiGLU layout. Tensor-key prefix discovery is unique-match only, so ambiguous checkpoint names fail closed.
- A small zero-gate identity smoke test for the complete block path.
- A layerwise 1..50 block stack runner that loads one block's weights at a time, runs the pruned AdaLN + transformer block, releases that layer's weights, and ping-pongs the hidden-state buffers. Timestep and modality metadata are uploaded once and reused across all layers rather than retransferred for every block. The preferred `run_pruned_transformer_stack_from_checkpoint` entry point resolves and uploads the unique checkpoint-wide `adaln_t_table` automatically; the lower-level entry point accepts a reusable resident table. Stack preflight validates every layer's tensor inventory, shapes, dtypes and AdaLN rank before the first GPU weight upload or activation write.
- A CPU-side multimodal sequence packer that concatenates already-projected video, text and audio token segments in caller-specified order, preserving per-token timestep and (time,height,width) position metadata and assigning H3 modality IDs 0/1/2. A per-token scheduler-update mask distinguishes generated rows from fixed conditioning rows. It validates segment lengths, BF16 finiteness, timestep range, positions and the current 4,096-token reference-kernel limit.
- A typed upload bridge that transfers the packed BF16 hidden states and INT32 positions to the selected GPU, allocates the second ping-pong hidden buffer, and retains timestep, modality and scheduler-mask arrays for later pipeline stages. This is the transformer-input packing boundary only; it does not replace the Qwen3-VL encoder, visual/audio VAEs, or modality-specific input projections.
- A strict JSON parser for the official MiniMax-H3 transformer config reads the layer count, hidden/attention/FFN dimensions, patch layout, text/audio channels and numerical constants, and rejects unsupported architecture variants before CUDA stack execution. The config-backed stack entry point passes those validated dimensions and constants into the checkpoint runner.
- Strict readers for the official H3 visual and audio VAE configs validate their stage/rate layouts and preserve the per-channel latent mean/std vectors. Channel-first latent normalization and denormalization use the upstream `(latent - mean) / std` and `latent * std + mean` formulas, with batch-aware channel indexing. VAE geometry helpers validate the 16× spatial compression, the 17*n+5→5*n+2 video frame mapping, and the 800-sample audio hop. The model bundle cross-checks the transformer's 24-channel video and 32-channel audio inputs against the corresponding VAE latent channel counts. The desktop app detects an official model root or selected transformer component folder, maps the architecture-specific transformer shards, and displays config validation results. It separately reports whether the selected checkpoint has the WanGP pruned `blocks.*` + `adaln_t_table` layout required by the current stack runner; a structurally valid full Diffusers `transformer_blocks.*` checkpoint is explicitly reported as not yet executable by that loader. A separate metadata-only preflight now checks the WanGP-pruned checkpoint's non-block transformer components against the selected transformer config: video/audio patch projections, text condition projection, both token-refiner blocks, final RMSNorm, video/audio output heads, all per-block six-way AdaLN projections and the final-layer two-way AdaLN projection/table. It verifies unique suffix resolution, exact shapes and expected BF16/FP32 dtypes without reading tensor payloads into host arrays or allocating GPU buffers. A passing report means the checkpoint's component inventory is structurally compatible; these components are still not executed by the native inference path. These are configuration/loading groundwork only; no VAE encoder/decoder kernels are claimed by these readers.
- Tested FP32↔BF16 conversion helpers implement round-to-nearest, ties-to-even and preserve NaN classification. CUDA upload/download helpers expose FP32 views of BF16 activations for the reference CPU scheduler handoff.
- Validated generic matrix entry points now expose row-major BF16 linear projection, FP32 GEMM, and FP32 linear+bias projection for H3's FP32 video/audio input and output heads. The new FP32 linear path is wired through ABI 1.0.10 and has strict Rust/native shape, dtype, device, capacity and aliasing checks. They enforce exact tensor shapes, element types, GPU ordinals, capacities and non-aliasing before calling cuBLAS.
- Device buffers now retain explicit BF16/FP32/INT32 element-type metadata. Transformer and AdaLN entry points validate the expected element type, shape, device ordinal, capacity and non-aliasing requirements before passing handles across the C ABI.
- The H3 Euler scheduler follows the upstream convention: N sigma-grid points including terminal zero drive N-1 model evaluations. It applies the separate video/audio shifts, supports per-token masked updates on modality-specific latent rows after output projection/unpatchification so fixed conditioning rows remain unchanged, and rejects non-finite sample/velocity inputs and overflowed updates.

These are source-level implementation milestones, **not verified build or inference results**. The current Windows CI run must compile the Rust FFI and CUDA DLL before any build claim can be made. The zero-gate smoke test and a nontrivial single-layer/stack parity test must then be run on a real NVIDIA GPU. The attention implementation is a slow correctness baseline, not production FlashAttention.

The native source now has a checkpoint-backed 50-layer execution orchestration API, but this is not yet validated end-to-end against a real H3 checkpoint or upstream reference tensors. It also does **not** perform video/audio generation: token refinement, input/output projections, conditioning encoders, production attention, scheduler-to-transformer integration, both VAEs and synchronized output remain outstanding. The new packer accepts already-projected modality segments; it is not an encoder or a complete task-conditioning pipeline.

## RTX 3060 12 GB target

The RTX 3060 (SM 86) supports the BF16 execution path, but its 12 GB VRAM cannot hold the full H3 pipeline in BF16. The runtime must be designed around quantized transformer weights, CPU/RAM residency, asynchronous layer/block transfers, pinned host buffers, activation-aware memory budgeting, and selective GPU residency. Do not assume that quantizing the transformer alone makes the entire pipeline fit: text encoder, visual VAE, audio VAE, attention workspaces and output latents all consume memory.

Initial kernel support should prioritize the actual released H3 checkpoint dtypes and operations. Avoid inventing a generic quantization format; inspect tensor metadata and the reference implementation's exact packing/scales/zero-points before implementing an INT8 or low-bit loader.

## CI and validation

GitHub Actions can compile the DLL against a pinned CUDA Toolkit. Standard hosted Windows runners do not provide an NVIDIA GPU, so CI can validate compilation, linking, ABI exports and CPU-side tests, but cannot claim a successful GPU execution test. Automatic push-triggered Windows builds are temporarily disabled while artifact storage is blocked; the workflow remains available through manual dispatch. The cuBLAS self-test must be run on a real CUDA machine before publishing a release.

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

- **M0 — CUDA smoke test:** enumerate devices and pass cuBLAS SGEMM. The source path exists; Windows CI and real-GPU execution remain to be confirmed.
- **M1 — Tensor foundation:** map safetensors payloads, validate tensor shapes/dtypes/offsets, implement device buffers and host-pinned staging.
- **M2 — Numeric primitives:** BF16 RMSNorm, SwiGLU, three-axis RoPE, packed attention, row-major GEMM and PyTorch-layout Linear are implemented in source with small test paths; compile, GPU execution and full reference-vector coverage remain outstanding.
- **M3 — Text encoder:** load and execute the Qwen3-VL component block-by-block, including attention and tokenizer parity.
- **M4 — H3 transformer:** a native single-block execution path is wired in source, with a zero-gate smoke test; compile it, run it on GPU, then compare nontrivial intermediate and final tensors against upstream PyTorch before implementing the full stack.
- **M5 — VAEs and sampler:** validate visual/audio encode/decode and the exact distilled sampling loop.
- **M6 — End-to-end tasks:** FL2VA first, then Ref2VA, followed by output synchronization and packaging.

Each milestone must have numerical tests and a clear pass/fail criterion. UI controls must remain disabled until the corresponding backend capability exists.
