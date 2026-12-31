# H3Studio native CUDA runtime

## Deployment contract

H3Studio is a native Windows application. The Rust UI calls a versioned C ABI exported by `h3_cuda.dll`. The DLL is built from C++/CUDA and links to the CUDA Runtime and cuBLAS. The release package carries the redistributable CUDA DLL dependencies next to the application; it does not ask the user to install the CUDA Toolkit, nvcc, Python, PyTorch, Diffusers, ComfyUI, or a model server.

An NVIDIA display driver remains mandatory. CUDA applications communicate with the GPU through the installed driver (`nvcuda.dll` on Windows). A bundled CUDA Runtime does not and cannot replace that kernel-mode/user-mode driver stack. The release must report a clear minimum-driver requirement and fail with a useful diagnostic when the installed driver is too old.

## Build-time versus run-time

- Build-time only: CUDA Toolkit 12.8.1, MSVC, CMake, CUDA headers, nvcc, cuBLAS development import libraries.
- Bundled runtime: only the CUDA/cuBLAS DLLs actually required by the linked backend, copied from the matching toolkit distribution after checking NVIDIA redistribution terms.
- System prerequisite: compatible NVIDIA driver and the supported Microsoft Visual C++ runtime.
- Never bundle `nvcuda.dll`; it belongs to the NVIDIA driver.
- Never search arbitrary CUDA Toolkit installations at runtime. Resolve the app-local runtime directory first and load the backend from the application directory.

CUDA 12.8.1 is the initial pinned build baseline. Do not silently mix DLLs from different CUDA toolkit releases. Revisit the baseline only as a deliberate release/driver compatibility change.

## Runtime layers

1. Rust/egui front end: project selection, task inputs, progress, logs, model catalog and device/memory view.
2. Stable C ABI: opaque runtime/session handles, version negotiation, structured errors, cancellation and progress callbacks.
3. Native model runtime: safe safetensors reader, JSON/config parser, tokenizer, tensor metadata, weight residency and CPU/GPU offload.
4. CUDA execution: CUDA C++ kernels for custom H3 operations; cuBLAS for GEMM; cuDNN only where a measured operation benefits from it. Keep TensorRT optional until its graph coverage and dynamic-shape support are proven for H3.
5. H3 pipeline: FL2VA and Ref2VA orchestration, Qwen3-VL text encoding, multimodal token/latent packing, Omni Transformer blocks, scheduler/sampler, visual VAE, audio VAE, and synchronized muxing.

Diffusers is used as a *conceptual pipeline reference*, not linked or embedded. H3's actual component graph and tensor semantics must be implemented from the model configuration and validated against known reference outputs.

## First native milestone

The initial DLL exposes device enumeration and a cuBLAS SGEMM self-test. This proves:
- Rust can load a stable native ABI (next integration step).
- The CUDA runtime can enumerate devices and allocate GPU memory.
- cuBLAS can execute a matrix multiplication and return a numerically checked result.

It does **not** load H3 weights or perform H3 inference. That claim is reserved for a later milestone after real model tensors have been parsed and an H3 component has been executed and numerically validated.

## RTX 3060 12 GB target

The 12 GB card cannot hold the full H3 pipeline in BF16. The runtime must be designed around quantized transformer weights, CPU/RAM residency, asynchronous layer/block transfers, pinned host buffers, activation-aware memory budgeting, and selective GPU residency. Do not assume that quantizing the transformer alone makes the entire pipeline fit: text encoder, visual VAE, audio VAE, attention workspaces and output latents all consume memory.

Initial kernel support should prioritize the actual released H3 checkpoint dtypes and operations. Avoid inventing a generic quantization format; inspect tensor metadata and the reference implementation's exact packing/scales/zero-points before implementing an INT8 or low-bit loader.

## CI and validation

GitHub Actions can compile the DLL against a pinned CUDA Toolkit. Standard hosted Windows runners do not provide an NVIDIA GPU, so CI can validate compilation, linking, ABI exports and CPU-side tests, but cannot claim a successful GPU execution test. The cuBLAS self-test must be run on a real CUDA machine before publishing a release.

## Licensing and redistribution

The build must retain NVIDIA notices and comply with the CUDA Toolkit/cuBLAS redistribution terms for the exact libraries shipped. Model weights and model-specific dependencies have separate licenses; the application must not imply that model weights are included in the program binary.
