# H3 Studio

Native Windows application foundation for MiniMax H3 FL2VA and Ref2VA.

## Current status

- Rust/egui desktop UI with FL2VA / Ref2VA and original / pruned model selection.
- Safetensors metadata validation (dtype, shape, byte counts and non-overlapping contiguous ranges) without loading or executing tensor payloads.
- CUDA driver diagnostics.
- **Native CUDA backend foundation:** C++/CUDA DLL, versioned C ABI 1.0.10, CUDA device enumeration, device tensor buffers, host/device transfer, FP32/BF16 cuBLAS GEMM and FP32 Linear+bias, BF16 RMSNorm, BF16 SwiGLU, H3 three-axis BF16 RoPE and a correctness-first packed-sequence BF16 self-attention reference kernel (with additive masking), PyTorch-layout BF16 Linear projections, and a native H3 transformer-block execution path with FP32 pruned rank-N AdaLN table interpolation/projection and per-token modality routing, with numerical GPU tests in the UI; one BF16 tensor can be uploaded directly from the memory-mapped Safetensors file and kept resident on the GPU, with per-layer VRAM preflight and a 512 MiB safety reserve.
- CUDA 12.8.1 Windows packaging excludes Windows API-set DLLs from app-local staging and targets SM 80, 86, 89 and 90 (Ampere+), including the RTX 3060.
- App-local CUDA runtime packaging is being established; the NVIDIA display driver remains a required system prerequisite.

**This is not yet an H3 inference engine and does not generate video.** The attention implementation is deliberately a slow reference path limited to 4,096 packed tokens, not a production FlashAttention replacement. The native block path wires QKV projections, per-head Q/K RMSNorm, three-axis RoPE, packed self-attention, gated attention residual, second RMSNorm/AdaLN, SwiGLU FFN, and gated FFN residual. Original fused QKV layouts are selected explicitly, original gate/value FFN rows are reordered for the native SwiGLU kernel, and prefixed sharded checkpoints are indexed by unambiguous tensor suffix. Its first smoke test is a zero-gate identity check. A checkpoint-backed 1..50 layer stack orchestration API now loads and releases one layer at a time while ping-ponging hidden-state buffers; its preferred entry point loads the checkpoint-wide pruned AdaLN table automatically and validates timestep, modality, position, table and hidden-buffer inputs before layer upload. A CPU-side packer now assembles already-projected video, text and audio segments in caller-defined order, preserves per-token timesteps and 3-axis positions, carries a scheduler-update mask for fixed conditioning rows, and uploads the packed input plus ping-pong buffer to CUDA. The CPU scheduler also has a masked Euler path for modality-specific latent rows after output projection/unpatchification, leaving fixed conditioning rows untouched. A strict parser for the official H3 transformer config now validates model dimensions and numerical constants and feeds them into the checkpoint-backed stack entry point. BF16/FP32 conversion helpers provide a tested round-to-nearest-even CPU scheduler handoff, and validated BF16 linear, FP32 GEMM and FP32 Linear+bias wrappers are available for the next projection stages. Strict visual/audio VAE config readers also validate the published stage layouts and retain the exact per-channel latent normalization vectors and implement the upstream channel-first normalize/denormalize formulas and validate video/audio latent geometry (16× spatial, 17*n+5→5*n+2 temporal, 800-sample audio hop), with cross-checks that the transformer expects the same video/audio latent channel counts. Selecting an official H3 model root now maps the FL2VA or Ref2VA transformer component and displays validation status for the transformer and both VAE configs. A metadata-only pruned-component preflight additionally checks the retained video/audio/text input projections, both token-refiner blocks, final normalization/output heads, every per-block six-way AdaLN projection and the shared AdaLN table against the selected transformer config; this is a structural check, not proof that those stages execute. The UI also distinguishes the supported WanGP pruned block/table layout from the currently unsupported full Diffusers transformer layout instead of implying every structurally valid checkpoint can execute. Numerical parity on a real GPU and against upstream reference tensors remains outstanding. No new builds are being triggered while artifact storage is blocked. H3 model-component loading, Qwen3-VL text/vision encoding, modality-specific input projections, reference-validated full 50-layer Omni Transformer execution, video/audio VAEs, scheduler-to-model integration and synchronized output remain to be implemented and validated.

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

The Windows workflow builds the Rust UI and native CUDA DLL together, stages the required app-local CUDA/cuBLAS runtime DLLs, and assembles a single portable ZIP package. GitHub Actions artifact storage is currently at quota. Automatic push builds and artifact uploads are disabled; the Windows workflow remains available for a deliberate manual run after storage is available.

GitHub-hosted Windows runners generally have no NVIDIA GPU. CI can prove compilation and linking, but GPU execution of the cuBLAS self-test must be validated on a real CUDA machine before a release is declared GPU-tested.

## Model catalog

`model_catalog.json` records FL2VA / Ref2VA original and pruned architecture identifiers and checkpoint sources. It is a catalog, not a claim that those weights are currently loaded by the executable.

Model weights and component files have their own licenses. NVIDIA runtime DLL redistribution must follow the license terms for the exact CUDA Toolkit/cuBLAS components shipped.
