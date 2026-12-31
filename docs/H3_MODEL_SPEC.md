# MiniMax H3 model specification for the native port

This note records the upstream public configuration contracts used to implement H3Studio's native runtime. It is a specification reference, not an embedded Diffusers/Python runtime.

Upstream: https://github.com/MiniMax-AI/MiniMax-H3

## Pipeline components

The official modular pipeline declares these components:

- Qwen3-VL conditional text/vision encoder
- Qwen tokenizer and multimodal processor
- H3 visual VAE
- H3 audio VAE
- FL2VA transformer and Ref2VA transformer
- Video scheduler and separate audio scheduler

The model family is not a conventional latent-diffusion UNet. The transformer and both VAEs must be implemented as H3-specific components.

## Transformer configuration

The upstream transformer/config.json and transformer_ref/config.json currently declare:

| Parameter | Value |
|---|---:|
| Hidden size | 5,376 |
| Layers | 50 |
| Attention heads | 56 |
| Head dimension | 128 |
| FFN dimension | 14,336 |
| Refiner layers | 2 |
| Video input channels | 24 |
| Audio input channels | 32 |
| Text conditioning dimension | 5,120 |
| Frequency embedding dimension | 256 |
| Patch size | 1 × 2 × 2 |
| RoPE frequency dimension | 16 |
| RoPE theta | 10,000 |
| Norm epsilon | 1e-5 |

FL2VA and Ref2VA share these published transformer dimensions, but use task-specific transformer weights and conditioning behavior. Do not infer that their weight files are interchangeable.

The native implementation must reproduce the actual upstream block ordering, modality-specific normalization/AdaLN, projections, shared attention/FFN, rotary embeddings, masking and latent packing. The current source implements pruned timestep-table interpolation, modality routing and per-block FP32 low-rank AdaLN projection, plus a block ABI accepting the resulting per-row shift/scale/gate tensors. A checkpoint-backed layerwise stack API now loops over 1..50 blocks and releases each layer's static weights after execution. Earlier revisions of the orchestration compiled in CI, but the current source changes have not been built since artifact storage was paused; real-GPU numerical parity and end-to-end checkpoint validation remain outstanding.

## Text encoder configuration

The upstream text encoder is Qwen3-VL:

| Parameter | Value |
|---|---:|
| Text hidden size | 5,120 |
| Text layers | 64 |
| Text attention heads | 64 |
| KV heads | 8 |
| Head dimension | 128 |
| Text intermediate size | 25,600 |
| Vocabulary size | 151,936 |
| Vision tower depth | 27 |
| Vision hidden size | 1,152 |
| Vision output size | 5,120 |
| Vision patch size | 16 |
| Spatial merge size | 2 |
| Temporal patch size | 2 |

The upstream tokenizer and processor are part of the model contract. A generic Qwen tokenizer or a similarly named external encoder is not automatically compatible. Preserve the H3-specific special tokens and processor configuration.

## Visual VAE

The upstream visual VAE declares:

- 24 latent channels.
- Encoder/decoder channel stages: 128, 256, 256, 512, 512, 1024.
- Spatial downsampling stages: 2, 2, 2, 2, 1, 1 (overall factor 16).
- Temporal downsampling stages: 1, 2, 2, 1, 1, 1 (overall factor 4).
- Reflect spatial padding.
- H3-specific decoder with 36 layers and 32 attention heads.

Latent mean/std vectors in the upstream config are part of the numerical contract and must be loaded from the model configuration rather than approximated.

## Audio VAE

The upstream audio VAE declares:

- 32 latent channels and latent dimension 2,048.
- 32 kHz sampling rate.
- Encoder rates: 2, 4, 4, 5, 5.
- Decoder rates: 5, 5, 2, 2, 2, 2, 2.
- Eight attention heads.
- Stereo channel handling is part of the audio pipeline contract.
- H3-specific latent mean/std vectors.

The audio scheduler is separate from the video scheduler. The native sampler must keep their timesteps and update equations synchronized according to the upstream pipeline, rather than assuming one generic scheduler.

## Precision, quantization and RTX 3060 memory strategy

The official base weights are BF16. Third-party INT8 ConvRot, FP8 and other converted checkpoints are separate storage/execution formats; they are not interchangeable with ordinary INT8/FP8 tensors. The exact packing, scale metadata, matrix layouts and fused operations must be reverse-engineered from the selected format's published implementation and validated numerically before it is enabled.

A 12 GB GPU cannot hold the complete model stack in BF16. The native runtime therefore needs:

1. Memory-mapped or streamed model weights with bounded host RAM usage.
2. Pinned host staging buffers and asynchronous transfers.
3. Layer/block-wise GPU residency and eviction.
4. Activation/workspace budgeting, not just parameter-size accounting.
5. A supported low-memory weight format with a verified dequantization/GEMM path.
6. Clear preflight estimates for transformer, Qwen3-VL, both VAEs, attention workspaces and output latents.

Do not advertise RTX 3060 inference as supported until the complete model can execute within a measured memory budget and produce a validated audio/video result.

## Checkpoint tensor layouts and conversion requirements

The native checkpoint loader now supports the WanGP-style pruned H3 fused block naming scheme, discovers a unique common prefix for each layer (including prefixed keys such as `model.diffusion_model.blocks.*`), and loads BF16 block tensors plus FP32 pruned AdaLN projection tensors. It explicitly selects the source QKV layout and converts the FFN gate/value row order. A separate tensor-name-map loader remains available for already-normalized layouts. It does not silently guess the source checkpoint layout. For WanGP-pruned files, a metadata-only component preflight also validates the retained `video_patch_proj`, `audio_patch_proj`, `condition_proj`, two `token_refiner.blocks`, `token_refiner.final_norm`, `final_layer.norm`, `final_layer.video_out`, `final_layer.audio_out`, every `blocks.N.adaln_proj.linear` six-way projection, and the `final_layer.adaln_proj.linear` two-way projection tensor names, dtypes and dimensions. This catches incomplete or mismatched transformer components before GPU transfer, but it is not a loader or execution implementation for those stages.

The supported WanGP-style pruned checkpoint keeps fused block keys under `blocks.*`, including `attn.qkv_proj.weight`, and the loader requires an explicit fused QKV source layout:

- `InterleavedPerHead` means `[head0: Q, K, V; head1: Q, K, V; ...]`.
- `Stacked` means `[Q; K; V]` row blocks. The two layouts cannot be distinguished from shape alone, so the caller must select the source layout.
- The fused FFN projection stores `[gate; value]`, while the native SwiGLU kernel consumes `[value; gate]`; the loader swaps the two row halves before upload.
- The official Hugging Face Diffusers component uses `transformer_blocks.*` keys and separate `attn.to_q`, `attn.to_k` and `attn.to_v` matrices. Diffusers also remaps norm, FFN and input/output projection names. That full Diffusers layout is currently detected by the UI but is not accepted by the WanGP pruned block loader.

The original fused-checkpoint loader performs these QKV splitting and FFN row-reordering transformations during layer upload. The generic `TransformerBlockTensorNames` loader continues to accept separate Q/K/V matrices and a pre-reordered `[value; gate]` FFN input matrix. The QKV source layout must still be selected explicitly because shape alone cannot distinguish the two formats.

Reference conversion contract: https://github.com/huggingface/diffusers/blob/main/src/diffusers/loaders/single_file_utils.py
## Native implementation sequence

1. Safetensors metadata and memory-mapped payload access.
2. CUDA device buffers, pinned host buffers, streams and events.
3. Numerically tested BF16/FP16/FP8/INT8 GEMM and H3-specific fused operations.
4. Qwen3-VL tokenizer/processor parity and text/vision encoder.
5. Native BF16 H3 transformer-block orchestration and a checkpoint-backed layerwise 1..50 stack runner are wired: per-block FP32 pruned AdaLN table interpolation/projection, Q/K/V projections, Q/K RMSNorm, 3-axis RoPE, packed full self-attention, output projection and gated residual, then second RMSNorm/AdaLN, packed SwiGLU FFN, output projection and gated residual. The stack loads one layer at a time and ping-pongs hidden buffers. A CPU-side packer concatenates already-projected video, text and audio segments, preserves per-token timesteps and 3-axis positions, and carries a scheduler-update mask so fixed conditioning rows can be excluded from latent updates. The upload bridge transfers packed hidden states and positions to CUDA, and the stack reuses timestep/modality buffers across layers. The current smoke test checks the zero-gate identity path; next compare each intermediate and final tensor against upstream PyTorch on a real GPU. Replace the reference attention kernel with tiled/FlashAttention before long-sequence production use.
6. Full FL2VA transformer and its video/audio scheduler path.
7. Visual and audio VAE encode/decode parity.
8. FL2VA end-to-end video+audio.
9. Ref2VA reference conditioning and end-to-end output.

The native configuration layer now parses the official transformer, visual VAE and audio VAE JSON contracts, validates supported architecture layouts, and retains the VAE per-channel latent normalization statistics. These readers do not yet execute the VAEs or load the Qwen3-VL encoder.

No UI control should claim model loading or generation until the corresponding native milestone passes.

## Transformer execution semantics verified against the reference implementation

The upstream Diffusers transformer implementation at https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py establishes additional details that are essential for a correct port:

- It runs one packed 1-D sequence containing text, conditioning image/video rows, audio rows and generated video rows.
- It uses full self-attention over that packed sequence; there is no cross-attention.
- Each row carries a modality tag: 0 = video, 1 = text, 2 = audio.
- AdaLN modulation is selected by the pair (timestep, modality). Each transformer block has six modulation values: shift/scale/gate for attention and shift/scale/gate for the FFN.
- The block order is pre-RMSNorm, AdaLN-modulated self-attention plus gated residual, then pre-RMSNorm, AdaLN-modulated SwiGLU FFN plus gated residual.
- Q and K have per-head RMSNorm before rotary embedding.
- Rotary position encoding uses three axes (time, height, width) over the packed positions. The configured 16 frequency values per axis are concatenated and duplicated; 96 channels of each 128-channel attention head are rotary-encoded.
- The attention inner width is 56 × 128 = 7,168, which is larger than the 5,376-channel residual stream. Do not assume inner width equals hidden size.
- Text tokens pass through a two-layer token refiner before the multimodal sequence is assembled.
- Video and audio have distinct input projections and output heads; conditioning rows must be masked out of the scheduler update by the caller.

These semantics are the implementation contract. A generic transformer block with ordinary cross-attention is not equivalent.

## Scheduler semantics verified against the reference implementation

The upstream scheduler implementation is at https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_minimax_h3.py.

It is a dedicated rectified-flow Euler scheduler, not a drop-in FlowMatchEulerDiscreteScheduler:

- The transformer predicts a data-ward velocity. The clean estimate is x0 = xt + sigma × velocity (plus sign).
- H3 timesteps are t = 1 - sigma, with t = 1 representing clean data.
- The base sigma grid is linspace(1, 0, num_inference_steps), including terminal zero.
- The exponential shift is sigma' = shift × sigma / (1 + (shift - 1) × sigma).
- The video schedule uses shift 12.0; the audio schedule uses shift 3.0.
- Video and audio use separate scheduler instances and schedules.
- The Euler update is evaluated in float32 for half-precision latents to preserve numerical parity.

A scheduler port must be compared against reference vectors at every step. Reversing the velocity sign or using a conventional flow-matching timestep convention will produce incorrect output even if the transformer weights and tensor shapes are correct.
