#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
  #if defined(H3_CUDA_BUILD)
    #define H3_CUDA_API __declspec(dllexport)
  #else
    #define H3_CUDA_API __declspec(dllimport)
  #endif
#else
  #define H3_CUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct h3_cuda_device_info {
    char name[256];
    int compute_major;
    int compute_minor;
    int multiprocessor_count;
    size_t total_global_memory;
    int runtime_version;
    int driver_version;
} h3_cuda_device_info;

/* Returns 0 on success; nonzero values are CUDA/cuBLAS status codes. */
H3_CUDA_API int h3_cuda_get_device_count(int* count);
H3_CUDA_API int h3_cuda_get_device_info(int ordinal, h3_cuda_device_info* info);
H3_CUDA_API int h3_cuda_get_memory_info(int ordinal, size_t* free_bytes, size_t* total_bytes);

/* Executes a real cuBLAS SGEMM on the selected GPU and validates the result. */
H3_CUDA_API int h3_cuda_cublas_self_test(int ordinal, float* max_absolute_error);

/* Opaque device tensor buffers and column-major FP32 GEMM. */
H3_CUDA_API void* h3_cuda_buffer_create(int ordinal, size_t bytes);
H3_CUDA_API int h3_cuda_buffer_upload(void* buffer, const void* source, size_t bytes);
H3_CUDA_API int h3_cuda_buffer_download(void* buffer, void* destination, size_t bytes);
H3_CUDA_API int h3_cuda_buffer_destroy(void* buffer);
H3_CUDA_API int h3_cuda_sgemm_f32(void* a, void* b, void* c, int m, int n, int k);
H3_CUDA_API int h3_cuda_gemm_bf16(void* a, void* b, void* c, int m, int n, int k);
/* PyTorch Linear: input [rows,in], weight [out,in], output [rows,out], all row-major BF16. */
/* FP32 row-major Linear: input [rows,in], weight [out,in], bias [out], output [rows,out]. */
H3_CUDA_API int h3_cuda_linear_f32(void* input, void* weight, void* bias, void* output, int rows, int in_features, int out_features);
H3_CUDA_API int h3_cuda_linear_bf16(void* input, void* weight, void* output, int rows, int in_features, int out_features);
/* Quanto-style signed INT8 weights with scalar or per-output-row FP32 scales. */
H3_CUDA_API int h3_cuda_linear_int8_bf16(void* input, void* weight_i8, void* weight_scale_f32, void* output, int rows, int in_features, int out_features, int scale_count);
/* Native WanGP ConvRot: BF16 input, row-major INT8 [out,in] weights, FP32 per-row scales. */
H3_CUDA_API int h3_cuda_linear_convrot_bf16(void* input, void* weight_i8, void* weight_scale_f32, void* output, int rows, int in_features, int out_features, int group_size);

/* FP32 channel-first Conv1d and ConvTranspose1d. PyTorch weight layouts:
   Conv1d [out,in,k], ConvTranspose1d [in,out,k]. */
H3_CUDA_API int h3_cuda_conv1d_f32(void* input, void* weight, void* bias, void* output, int batch, int in_channels, int out_channels, int input_length, int kernel_size, int stride, int padding, int dilation);
H3_CUDA_API int h3_cuda_conv_transpose1d_f32(void* input, void* weight, void* bias, void* output, int batch, int in_channels, int out_channels, int input_length, int kernel_size, int stride, int padding, int dilation, int output_padding);

H3_CUDA_API int h3_cuda_add_scaled_f32(void* a, void* b, void* output, size_t elements, float scale);
H3_CUDA_API int h3_cuda_scale_f32(void* output, size_t elements, float scale);
H3_CUDA_API int h3_cuda_clamp_f32(void* output, size_t elements, float minimum, float maximum);

/* BigVGAN alias-free SnakeBeta: FP32 NCL tensors, alpha/beta [channels], filter [12]. */
H3_CUDA_API int h3_cuda_aliasfree_snake_beta_f32(void* input, void* alpha, void* beta, void* filter, void* output, int batch, int channels, int length);

/* BF16 RMSNorm over contiguous [rows, columns] with a shared [columns] scale. */
H3_CUDA_API int h3_cuda_rmsnorm_bf16(void* input, void* weight, void* output, int rows, int columns, float epsilon);
H3_CUDA_API int h3_cuda_add_bias_bf16(void* output, void* bias, int rows, int columns);
/* BF16 SwiGLU: input rows are packed as [value columns | gate columns]. */
H3_CUDA_API int h3_cuda_swiglu_bf16(void* input, void* output, int rows, int columns);
H3_CUDA_API int h3_cuda_swiglu_separate_bf16(void* gate, void* up, void* output, int rows, int columns);
H3_CUDA_API int h3_cuda_repeat_kv_bf16(void* input, void* output, int tokens, int heads, int kv_heads);
H3_CUDA_API int h3_cuda_rope_qwen_bf16(void* input, void* cosine_f32, void* sine_f32, void* output, int tokens, int heads, int head_dim);
/* H3 three-axis RoPE for contiguous [tokens, heads, 128] BF16 tensors and int32 [tokens, 3] (t,h,w) positions. */
H3_CUDA_API int h3_cuda_rope_3axis_bf16(void* input, void* positions, void* output, int tokens, int heads, float theta);
/* Correctness-first packed self-attention reference; optional float additive mask [tokens,tokens]. */
H3_CUDA_API int h3_cuda_attention_reference_bf16(void* query, void* key, void* value, void* additive_mask, void* output, int tokens, int heads, float scale);
H3_CUDA_API int h3_cuda_attention_tiled_bf16(void* query, void* key, void* value, void* additive_mask, void* output, int tokens, int heads, float scale);
H3_CUDA_API int h3_cuda_append_video_decoder_registers_bf16(void* patches, void* registers, void* output, int patch_tokens, int hidden, int register_tokens);
H3_CUDA_API int h3_cuda_rmsnorm_bf16_f32weight(void* input, void* weight_f32, void* output, int rows, int columns, float epsilon);
H3_CUDA_API int h3_cuda_swiglu_gate_value_bf16(void* input, void* output, int rows, int columns);
H3_CUDA_API int h3_cuda_layernorm_bf16(void* input, void* weight, void* bias, void* output, int rows, int columns, float epsilon);
H3_CUDA_API int h3_cuda_split_qkv_interleaved_hd_bf16(void* fused, void* query, void* key, void* value, int tokens, int heads, int head_dim);
H3_CUDA_API int h3_cuda_rope_tables_bf16(void* input, void* cosine_f32, void* sine_f32, void* output, int tokens, int heads, int head_dim, int rotary_dim);
H3_CUDA_API int h3_cuda_attention_tiled_hd64_bf16(void* query, void* key, void* value, void* additive_mask, void* output, int tokens, int heads, float scale);
H3_CUDA_API int h3_cuda_scaled_residual_bf16(void* residual, void* update, void* scale, void* output, int tokens, int hidden);
H3_CUDA_API int h3_cuda_split_qkv_interleaved_bf16(void* fused, void* query, void* key, void* value, int tokens, int heads);
H3_CUDA_API int h3_cuda_split_qkv_stacked_bf16(void* fused, void* query, void* key, void* value, int tokens, int heads);
H3_CUDA_API int h3_cuda_residual_add_bf16(void* residual, void* update, void* output, int elements);

typedef struct h3_cuda_transformer_block_args {
    void* hidden;
    void* norm1_weight;
    void* shift_msa;
    void* scale_msa;
    void* gate_msa;
    void* q_weight;
    void* k_weight;
    void* v_weight;
    void* q_weight_scale;
    void* k_weight_scale;
    void* v_weight_scale;
    void* out_weight_scale;
    void* ffn_in_weight_scale;
    void* ffn_out_weight_scale;
    unsigned int convrot_mask;
    void* q_norm_weight;
    void* k_norm_weight;
    void* positions;
    void* out_weight;
    void* norm2_weight;
    void* shift_mlp;
    void* scale_mlp;
    void* gate_mlp;
    void* ffn_in_weight;
    void* ffn_out_weight;
    void* output;
    int tokens;
    int hidden_size;
    int heads;
    int ffn_size;
    float epsilon;
    float rope_theta;
} h3_cuda_transformer_block_args;

/* Pruned H3 AdaLN: interpolate FP32 timestep table, project per modality, emit FP32 shift/scale and BF16 gates. */
H3_CUDA_API int h3_cuda_adaln_from_table_f32(void* table, void* timesteps, void* modality_tags, void* projection_weight, void* projection_bias, void* shift_msa, void* scale_msa, void* gate_msa, void* shift_mlp, void* scale_mlp, void* gate_mlp, int tokens, int hidden_size, int rank, int grid_size);

/* One native H3 block: RMSNorm/AdaLN, QKV, QK norm, 3-axis RoPE, full self-attention,
   gated attention residual, RMSNorm/AdaLN, SwiGLU FFN and gated FFN residual. */
H3_CUDA_API int h3_cuda_transformer_block_bf16(const h3_cuda_transformer_block_args* args);

/* Thread-local diagnostic for the last failed API call. */
H3_CUDA_API const char* h3_cuda_last_error(void);
H3_CUDA_API uint32_t h3_cuda_abi_version(void);

#ifdef __cplusplus
}
#endif
