#include "h3_cuda.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <mma.h>

#include <cmath>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstring>
#include <string>
#include <new>
#include <limits>
#include <vector>

namespace {
thread_local std::string last_error;

struct DeviceBuffer {
    void* data = nullptr;
    size_t bytes = 0;
    int ordinal = -1;
};

__global__ void add_bias_f32_kernel(float* output, const float* bias, size_t elements, int columns) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < elements) output[index] += bias[index % static_cast<size_t>(columns)];
}

__global__ void dequantize_int8_rows_bf16_kernel(const int8_t* source,const float* scales,__nv_bfloat16* output,size_t elements,int columns,int scale_count){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=elements)return;const size_t row=i/static_cast<size_t>(columns);const float scale=scales[scale_count==1?0:row];output[i]=__float2bfloat16_rn(static_cast<float>(source[i])*scale);}

__global__ void repeat_kv_bf16_kernel(const __nv_bfloat16* input,__nv_bfloat16* output,size_t elements,int tokens,int heads,int kv_heads){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=elements)return;const size_t channel=i%128,head=(i/128)%heads,token=i/(static_cast<size_t>(heads)*128);const size_t source=(token*kv_heads+head/(heads/kv_heads))*128+channel;output[i]=input[source];}
__global__ void rope_qwen_bf16_kernel(const __nv_bfloat16* input,const float* cosine,const float* sine,__nv_bfloat16* output,size_t elements,int tokens,int heads,int head_dim){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=elements)return;const int channel=static_cast<int>(i%head_dim),half=head_dim/2;if(channel>=half)return;const size_t token=i/(static_cast<size_t>(heads)*head_dim),pair_index=token*half+channel;const size_t partner=i+half;const float x=__bfloat162float(input[i]),y=__bfloat162float(input[partner]),c=cosine[pair_index],s=sine[pair_index];output[i]=__float2bfloat16_rn(x*c-y*s);output[partner]=__float2bfloat16_rn(y*c+x*s);}
__global__ void swiglu_separate_bf16_kernel(const __nv_bfloat16* gate,const __nv_bfloat16* up,__nv_bfloat16* output,size_t elements){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=elements)return;const float g=__bfloat162float(gate[i]),u=__bfloat162float(up[i]);const float sigmoid=1.0f/(1.0f+expf(-g));output[i]=__float2bfloat16_rn(g*sigmoid*u);}
__global__ void add_bias_bf16_kernel(__nv_bfloat16* output,const __nv_bfloat16* bias,size_t elements,int columns){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<elements)output[i]=__float2bfloat16_rn(__bfloat162float(output[i])+__bfloat162float(bias[i%static_cast<size_t>(columns)]));}


__global__ void append_video_decoder_registers_bf16_kernel(const __nv_bfloat16* patches,const __nv_bfloat16* registers,__nv_bfloat16* output,size_t patch_tokens,int hidden,int register_tokens){
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
 const size_t total=(patch_tokens+static_cast<size_t>(register_tokens)+1)*static_cast<size_t>(hidden);
 if(i>=total)return;
 const size_t row=i/static_cast<size_t>(hidden),col=i%static_cast<size_t>(hidden);
 if(row<patch_tokens)output[i]=patches[i];
 else if(row<patch_tokens+static_cast<size_t>(register_tokens))output[i]=registers[(row-patch_tokens)*static_cast<size_t>(hidden)+col];
 else output[i]=__float2bfloat16_rn(0.0f);
}

__global__ void layernorm_bf16_kernel(const __nv_bfloat16* input,const float* weight,const float* bias,__nv_bfloat16* output,int columns,float epsilon){
 const int row=blockIdx.x,tid=threadIdx.x;__shared__ float sums[256];__shared__ float squares[256];
 float sum=0.0f,square=0.0f;
 for(int c=tid;c<columns;c+=blockDim.x){const float x=__bfloat162float(input[static_cast<size_t>(row)*columns+c]);sum+=x;square+=x*x;}
 sums[tid]=sum;squares[tid]=square;__syncthreads();
 for(int stride=blockDim.x/2;stride>0;stride>>=1){if(tid<stride){sums[tid]+=sums[tid+stride];squares[tid]+=squares[tid+stride];}__syncthreads();}
 const float mean=sums[0]/columns;const float variance=fmaxf(squares[0]/columns-mean*mean,0.0f);const float inverse=rsqrtf(variance+epsilon);
 for(int c=tid;c<columns;c+=blockDim.x){const size_t i=static_cast<size_t>(row)*columns+c;const float x=__bfloat162float(input[i]);const float y=(x-mean)*inverse*weight[c]+bias[c];output[i]=__float2bfloat16_rn(y);}
}


__global__ void rmsnorm_bf16_f32weight_kernel(const __nv_bfloat16* input,const float* weight,__nv_bfloat16* output,int columns,float epsilon){
 const int row=blockIdx.x,tid=threadIdx.x;__shared__ float partial[256];float sum=0.0f;
 for(int c=tid;c<columns;c+=blockDim.x){const float x=__bfloat162float(input[static_cast<size_t>(row)*columns+c]);sum+=x*x;}
 partial[tid]=sum;__syncthreads();for(int stride=blockDim.x/2;stride>0;stride>>=1){if(tid<stride)partial[tid]+=partial[tid+stride];__syncthreads();}
 const float inverse=rsqrtf(partial[0]/columns+epsilon);
 for(int c=tid;c<columns;c+=blockDim.x){const size_t i=static_cast<size_t>(row)*columns+c;output[i]=__float2bfloat16_rn(__bfloat162float(input[i])*inverse*weight[c]);}
}

__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* input, const __nv_bfloat16* weight, __nv_bfloat16* output, int columns, float epsilon) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float partial[256];
    float sum = 0.0f;
    for (int col = tid; col < columns; col += blockDim.x) {
        const float value = __bfloat162float(input[static_cast<size_t>(row) * columns + col]);
        sum += value * value;
    }
    partial[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inverse_rms = rsqrtf(partial[0] / static_cast<float>(columns) + epsilon);
    for (int col = tid; col < columns; col += blockDim.x) {
        const size_t index = static_cast<size_t>(row) * columns + col;
        const float value = __bfloat162float(input[index]);
        const float scale = __bfloat162float(weight[col]);
        output[index] = __float2bfloat16_rn(value * inverse_rms * scale);
    }
}

__global__ void rope_3axis_bf16_kernel(const __nv_bfloat16* input, const float* positions, __nv_bfloat16* output, size_t elements, int heads, float theta) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const int channel = static_cast<int>(index % 128);
    if (channel >= 96) { output[index] = input[index]; return; }
    const size_t token = index / (static_cast<size_t>(heads) * 128);
    const int pair = channel < 48 ? channel : channel - 48;
    const int axis = pair / 16;
    const int frequency = pair % 16;
    const float inverse_frequency = powf(theta, -static_cast<float>(frequency) / 16.0f);
    const float angle = positions[token * 3 + axis] * inverse_frequency;
    const __nv_bfloat16 cosine = __float2bfloat16_rn(cosf(angle));
    const __nv_bfloat16 sine = __float2bfloat16_rn(sinf(angle));
    const size_t partner = channel < 48 ? index + 48 : index - 48;
    const float current = __bfloat162float(input[index]);
    const float other = __bfloat162float(input[partner]);
    const float cosine_product = current * __bfloat162float(cosine);
    const float sine_product = (channel < 48 ? -other : other) * __bfloat162float(sine);
    const __nv_bfloat16 rounded_cosine_product = __float2bfloat16_rn(cosine_product);
    const __nv_bfloat16 rounded_sine_product = __float2bfloat16_rn(sine_product);
    const float result = __bfloat162float(rounded_cosine_product) + __bfloat162float(rounded_sine_product);
    output[index] = __float2bfloat16_rn(result);
}

__global__ void attention_reference_bf16_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* key, const __nv_bfloat16* value,
    const float* additive_mask, __nv_bfloat16* output, int tokens, int heads, float scale) {
    extern __shared__ float scores[];
    const int query_token = static_cast<int>(blockIdx.x) / heads;
    const int head = static_cast<int>(blockIdx.x) % heads;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t head_offset = static_cast<size_t>(head) * 128;
    const size_t query_offset = (static_cast<size_t>(query_token) * heads * 128) + head_offset;

    for (int key_token = tid; key_token < tokens; key_token += blockDim.x) {
        const size_t key_offset = static_cast<size_t>(key_token) * heads * 128 + head_offset;
        float dot = 0.0f;
        #pragma unroll 4
        for (int channel = 0; channel < 128; ++channel) {
            dot += __bfloat162float(query[query_offset + channel]) *
                   __bfloat162float(key[key_offset + channel]);
        }
        float score = dot * scale;
        if (additive_mask) score += additive_mask[static_cast<size_t>(query_token) * tokens + key_token];
        scores[key_token] = score;
    }
    __syncthreads();

    if (tid == 0) {
        float maximum = -FLT_MAX;
        for (int i = 0; i < tokens; ++i) maximum = fmaxf(maximum, scores[i]);
        float denominator = 0.0f;
        for (int i = 0; i < tokens; ++i) {
            scores[i] = isinf(scores[i]) && scores[i] < 0.0f ? 0.0f : expf(scores[i] - maximum);
            denominator += scores[i];
        }
        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        for (int i = 0; i < tokens; ++i) scores[i] *= inverse;
    }
    __syncthreads();

    const int channel = tid;
    float accumulated = 0.0f;
    for (int key_token = 0; key_token < tokens; ++key_token) {
        const size_t value_offset = static_cast<size_t>(key_token) * heads * 128 + head_offset;
        accumulated += scores[key_token] * __bfloat162float(value[value_offset + channel]);
    }
    const size_t output_offset = query_offset + channel;
    output[output_offset] = __float2bfloat16_rn(accumulated);
}


__global__ void attention_tiled_bf16_kernel(const __nv_bfloat16* query,const __nv_bfloat16* key,const __nv_bfloat16* value,const float* additive_mask,__nv_bfloat16* output,int tokens,int heads,float scale){
 constexpr int TILE=128; __shared__ float scores[TILE]; __shared__ float running_max_shared,running_sum_shared,rescale_shared;
 const int qt=static_cast<int>(blockIdx.x)/heads,head=static_cast<int>(blockIdx.x)%heads,tid=static_cast<int>(threadIdx.x);
 const size_t ho=static_cast<size_t>(head)*128,qo=static_cast<size_t>(qt)*heads*128+ho; float accumulated=0.0f;
 if(tid==0){running_max_shared=-FLT_MAX;running_sum_shared=0.0f;} __syncthreads();
 for(int base=0;base<tokens;base+=TILE){
  const int kt=base+tid;
  if(kt<tokens){const size_t ko=static_cast<size_t>(kt)*heads*128+ho;float dot=0.0f;
   #pragma unroll 4
   for(int c=0;c<128;++c)dot=fmaf(__bfloat162float(query[qo+c]),__bfloat162float(key[ko+c]),dot);
   float score=dot*scale;if(additive_mask)score+=additive_mask[static_cast<size_t>(qt)*tokens+kt];scores[tid]=score;
  }else scores[tid]=-FLT_MAX;
  __syncthreads();
  if(tid==0){float tile_max=-FLT_MAX;for(int i=0;i<TILE;++i)tile_max=fmaxf(tile_max,scores[i]);
   if(tile_max==-FLT_MAX)rescale_shared=1.0f;
   else{const float next_max=fmaxf(running_max_shared,tile_max);const float old_scale=running_sum_shared>0.0f?expf(running_max_shared-next_max):0.0f;float tile_sum=0.0f;
    for(int i=0;i<TILE;++i){scores[i]=scores[i]==-FLT_MAX?0.0f:expf(scores[i]-next_max);tile_sum+=scores[i];}
    running_sum_shared=running_sum_shared*old_scale+tile_sum;running_max_shared=next_max;rescale_shared=old_scale;
   }
  }
  __syncthreads();float tile_value=0.0f;
  for(int i=0;i<TILE;++i){const int token=base+i;if(token<tokens&&scores[i]!=0.0f){const size_t vo=static_cast<size_t>(token)*heads*128+ho+tid;tile_value=fmaf(scores[i],__bfloat162float(value[vo]),tile_value);}}
  accumulated=accumulated*rescale_shared+tile_value;__syncthreads();
 }
 const float denominator=running_sum_shared;output[qo+tid]=__float2bfloat16_rn(denominator>0.0f?accumulated/denominator:0.0f);
}


__global__ void split_qkv_interleaved_hd_bf16_kernel(const __nv_bfloat16* fused,__nv_bfloat16* q,__nv_bfloat16* k,__nv_bfloat16* v,size_t n,int heads,int head_dim){
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
 const size_t token=i/(static_cast<size_t>(heads)*head_dim),within=i%(static_cast<size_t>(heads)*head_dim),head=within/head_dim,channel=within%head_dim;
 const size_t src=token*static_cast<size_t>(heads)*3*head_dim+head*3*head_dim+channel;
 q[i]=fused[src];k[i]=fused[src+head_dim];v[i]=fused[src+2*head_dim];
}
__global__ void rope_tables_bf16_kernel(const __nv_bfloat16* input,const float* cosine,const float* sine,__nv_bfloat16* output,size_t elements,int heads,int head_dim,int rotary_dim){
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=elements)return;
 const int channel=static_cast<int>(i%head_dim);const size_t token=i/(static_cast<size_t>(heads)*head_dim);
 if(channel>=rotary_dim){output[i]=input[i];return;}
 const int half=rotary_dim/2;if(channel>=half)return;
 const size_t table=token*rotary_dim+channel;const size_t partner=i+half;
 const float x=__bfloat162float(input[i]),y=__bfloat162float(input[partner]),c=cosine[table],s=sine[table];
 output[i]=__float2bfloat16_rn(x*c-y*s);output[partner]=__float2bfloat16_rn(y*c+x*s);
}
__global__ void attention_tiled_hd64_bf16_kernel(const __nv_bfloat16* query,const __nv_bfloat16* key,const __nv_bfloat16* value,const float* additive_mask,__nv_bfloat16* output,int tokens,int heads,float scale){
 constexpr int TILE=64;__shared__ float scores[TILE];__shared__ float running_max_shared,running_sum_shared,rescale_shared;
 const int qt=static_cast<int>(blockIdx.x)/heads,head=static_cast<int>(blockIdx.x)%heads,tid=static_cast<int>(threadIdx.x);
 const size_t ho=static_cast<size_t>(head)*64,qo=static_cast<size_t>(qt)*heads*64+ho;float accumulated=0.0f;
 if(tid==0){running_max_shared=-FLT_MAX;running_sum_shared=0.0f;}__syncthreads();
 for(int base=0;base<tokens;base+=TILE){
  const int kt=base+tid;
  if(kt<tokens){const size_t ko=static_cast<size_t>(kt)*heads*64+ho;float dot=0.0f;
   #pragma unroll 4
   for(int c=0;c<64;++c)dot=fmaf(__bfloat162float(query[qo+c]),__bfloat162float(key[ko+c]),dot);
   float score=dot*scale;if(additive_mask)score+=additive_mask[static_cast<size_t>(qt)*tokens+kt];scores[tid]=score;
  }else scores[tid]=-FLT_MAX;
  __syncthreads();
  if(tid==0){float tile_max=-FLT_MAX;for(int i=0;i<TILE;++i)tile_max=fmaxf(tile_max,scores[i]);
   if(tile_max==-FLT_MAX)rescale_shared=1.0f;
   else{const float next_max=fmaxf(running_max_shared,tile_max);const float old_scale=running_sum_shared>0.0f?expf(running_max_shared-next_max):0.0f;float tile_sum=0.0f;
    for(int i=0;i<TILE;++i){scores[i]=scores[i]==-FLT_MAX?0.0f:expf(scores[i]-next_max);tile_sum+=scores[i];}
    running_sum_shared=running_sum_shared*old_scale+tile_sum;running_max_shared=next_max;rescale_shared=old_scale;}
  }
  __syncthreads();float tile_value=0.0f;
  for(int i=0;i<TILE;++i){const int token=base+i;if(token<tokens&&scores[i]!=0.0f){const size_t vo=static_cast<size_t>(token)*heads*64+ho+tid;tile_value=fmaf(scores[i],__bfloat162float(value[vo]),tile_value);}}
  accumulated=accumulated*rescale_shared+tile_value;__syncthreads();
 }
 const float denominator=running_sum_shared;output[qo+tid]=__float2bfloat16_rn(denominator>0.0f?accumulated/denominator:0.0f);
}
__global__ void scaled_residual_bf16_kernel(const __nv_bfloat16* residual,const __nv_bfloat16* update,const float* scale,__nv_bfloat16* output,size_t elements,int hidden){
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<elements){const float a=__bfloat162float(residual[i]),b=__bfloat162float(update[i]),s=scale[i%hidden];const __nv_bfloat16 scaled=__float2bfloat16_rn(b*s);output[i]=__float2bfloat16_rn(a+__bfloat162float(scaled));}
}

__global__ void split_qkv_interleaved_bf16_kernel(const __nv_bfloat16* fused,__nv_bfloat16* q,__nv_bfloat16* k,__nv_bfloat16* v,size_t n,int heads){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;const size_t token=i/(static_cast<size_t>(heads)*128),within=i%(static_cast<size_t>(heads)*128),head=within/128,channel=within%128;const size_t src=token*static_cast<size_t>(heads)*384+head*384+channel;q[i]=fused[src];k[i]=fused[src+128];v[i]=fused[src+256];}
__global__ void split_qkv_stacked_bf16_kernel(const __nv_bfloat16* fused,__nv_bfloat16* q,__nv_bfloat16* k,__nv_bfloat16* v,size_t n,int heads){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;const size_t token=i/(static_cast<size_t>(heads)*128),within=i%(static_cast<size_t>(heads)*128),base=token*static_cast<size_t>(heads)*384+within;q[i]=fused[base];k[i]=fused[base+static_cast<size_t>(heads)*128];v[i]=fused[base+static_cast<size_t>(heads)*256];}
__global__ void residual_add_bf16_kernel(const __nv_bfloat16* a,const __nv_bfloat16* b,__nv_bfloat16* out,size_t n){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)out[i]=__float2bfloat16_rn(__bfloat162float(a[i])+__bfloat162float(b[i]));}

__global__ void swiglu_gate_value_bf16_kernel(const __nv_bfloat16* input,__nv_bfloat16* output,size_t elements,int columns){
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=elements)return;
 const size_t row=i/static_cast<size_t>(columns);const int channel=static_cast<int>(i%columns);
 const float gate=__bfloat162float(input[row*static_cast<size_t>(columns)*2+channel]);
 const float value=__bfloat162float(input[row*static_cast<size_t>(columns)*2+columns+channel]);
 const __nv_bfloat16 rounded_silu=__float2bfloat16_rn(gate/(1.0f+expf(-gate)));
 output[i]=__float2bfloat16_rn(__bfloat162float(rounded_silu)*value);
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16* input, __nv_bfloat16* output, size_t elements, int columns) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const size_t row = index / columns;
    const int column = static_cast<int>(index % columns);
    const float value = __bfloat162float(input[row * static_cast<size_t>(columns) * 2 + column]);
    const float gate = __bfloat162float(input[row * static_cast<size_t>(columns) * 2 + columns + column]);
    const __nv_bfloat16 silu = __float2bfloat16_rn(gate / (1.0f + expf(-gate)));
    output[index] = __float2bfloat16_rn(value * __bfloat162float(silu));
}

__global__ void adaln_bf16_kernel(const __nv_bfloat16* input, const float* scale,
    const float* shift, __nv_bfloat16* output, size_t elements) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const float value = __bfloat162float(input[index]);
    output[index] = __float2bfloat16_rn(value * (1.0f + scale[index]) + shift[index]);
}

__global__ void adaln_table_projection_f32_kernel(
    const float* table, const float* timesteps, const int32_t* modality_tags,
    const float* weight, const float* bias,
    float* shift_msa, float* scale_msa, __nv_bfloat16* gate_msa,
    float* shift_mlp, float* scale_mlp, __nv_bfloat16* gate_mlp,
    int tokens, int hidden, int rank, int grid_size) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t elements = static_cast<size_t>(tokens) * 6 * hidden;
    if (index >= elements) return;
    const int token = static_cast<int>(index / (static_cast<size_t>(6) * hidden));
    const int parameter = static_cast<int>((index / hidden) % 6);
    const int column = static_cast<int>(index % hidden);
    const int modality = modality_tags[token];
    const float position = fminf(1.0f, fmaxf(0.0f, timesteps[token])) * static_cast<float>(grid_size - 1);
    const int lower = min(static_cast<int>(floorf(position)), grid_size - 2);
    const float fraction = position - static_cast<float>(lower);
    const size_t row = (static_cast<size_t>(modality) * 6 + parameter) * hidden + column;
    float result = bias[row];
    for (int feature = 0; feature < rank; ++feature) {
        const float low = table[static_cast<size_t>(lower) * rank + feature];
        const float high = table[static_cast<size_t>(lower + 1) * rank + feature];
        const float coordinate = low + (high - low) * fraction;
        result += coordinate * weight[row * rank + feature];
    }
    const size_t output_index = static_cast<size_t>(token) * hidden + column;
    switch (parameter) {
        case 0: shift_msa[output_index] = result; break;
        case 1: scale_msa[output_index] = result; break;
        case 2: gate_msa[output_index] = __float2bfloat16_rn(result); break;
        case 3: shift_mlp[output_index] = result; break;
        case 4: scale_mlp[output_index] = result; break;
        case 5: gate_mlp[output_index] = __float2bfloat16_rn(result); break;
    }
}

__global__ void gated_residual_bf16_kernel(const __nv_bfloat16* residual, const __nv_bfloat16* update,
    const __nv_bfloat16* gate, __nv_bfloat16* output, size_t elements) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const __nv_bfloat16 gated = __float2bfloat16_rn(__bfloat162float(update[index]) * __bfloat162float(gate[index]));
    output[index] = __float2bfloat16_rn(__bfloat162float(residual[index]) + __bfloat162float(gated));
}


__global__ void convrot_rotate_bf16_kernel(const __nv_bfloat16* input, __nv_bfloat16* rotated, int rows, int columns, int group_size) {
    const int row = static_cast<int>(blockIdx.y), group = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    __shared__ float values[256];
    if (tid < group_size) values[tid] = __bfloat162float(input[static_cast<size_t>(row) * columns + group * group_size + tid]);
    __syncthreads();
    for (int stride = 1; stride < group_size; stride *= 4) {
        if (tid < group_size) {
            const int base = (tid / (4 * stride)) * (4 * stride) + (tid % stride);
            const int lane = (tid / stride) % 4;
            const float sum = ((values[base] + values[base + stride]) + values[base + 2 * stride]) + values[base + 3 * stride];
            const float next = sum - 2.0f * values[base + (3 - lane) * stride];
            __syncthreads();
            values[tid] = next;
        }
        __syncthreads();
    }
    if (tid < group_size) rotated[static_cast<size_t>(row) * columns + group * group_size + tid] =
        __float2bfloat16_rn(values[tid] * rsqrtf(static_cast<float>(group_size)));
}
// WanGP Community License 2.0: ConvRot is weight-only INT8. Activations remain BF16;
// apply the same normalized H4 rotation to activations, then accumulate against
// the already-rotated INT8 weight rows and apply each output row's FP32 scale.
// WanGP Community License 2.0: port of shared/kernels/native_int8/linear.cu.
// Weight-only INT8 MMA: BF16 activations are preserved, INT8 weight values are
// represented exactly as BF16 in a tile, accumulated in FP32, then row-scaled.
__global__ void convrot_int8_gemm_bf16_kernel(const __nv_bfloat16* activations,
    const int8_t* weights, const float* weight_scales, __nv_bfloat16* output,
    int rows, int columns, int out_features) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int TILE = 16;
    const int row0 = static_cast<int>(blockIdx.y) * TILE;
    const int col0 = static_cast<int>(blockIdx.x) * TILE;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ __align__(32) __nv_bfloat16 a[TILE * TILE];
    __shared__ __align__(32) __nv_bfloat16 b[TILE * TILE];
    __shared__ __align__(32) float accum[TILE * TILE];
    wmma::fragment<wmma::matrix_a, TILE, TILE, TILE, __nv_bfloat16, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, TILE, TILE, TILE, __nv_bfloat16, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, TILE, TILE, TILE, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    for (int base = 0; base < columns; base += TILE) {
        for (int i = tid; i < TILE * TILE; i += blockDim.x) {
            const int r = row0 + i / TILE;
            const int k = base + i % TILE;
            a[i] = (r < rows && k < columns)
                ? activations[static_cast<size_t>(r) * columns + k] : __float2bfloat16(0.0f);
            const int n = col0 + i % TILE;
            const int bk = base + i / TILE;
            b[i] = (n < out_features && bk < columns)
                ? __float2bfloat16(static_cast<float>(weights[static_cast<size_t>(n) * columns + bk]))
                : __float2bfloat16(0.0f);
        }
        __syncthreads();
        wmma::load_matrix_sync(fa, a, TILE);
        wmma::load_matrix_sync(fb, b, TILE);
        wmma::mma_sync(fc, fa, fb, fc);
        __syncthreads();
    }
    wmma::store_matrix_sync(accum, fc, TILE, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < TILE * TILE; i += blockDim.x) {
        const int r = row0 + i / TILE;
        const int n = col0 + i % TILE;
        if (r < rows && n < out_features) {
            output[static_cast<size_t>(r) * out_features + n] =
                __float2bfloat16_rn(accum[i] * weight_scales[n]);
        }
    }
#else
    const int row = static_cast<int>(blockIdx.y);
    const int out = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || out >= out_features) return;
    float sum = 0.0f;
    for (int k = 0; k < columns; ++k)
        sum = fmaf(__bfloat162float(activations[static_cast<size_t>(row) * columns + k]),
                   static_cast<float>(weights[static_cast<size_t>(out) * columns + k]), sum);
    output[static_cast<size_t>(row) * out_features + out] = __float2bfloat16_rn(sum * weight_scales[out]);
#endif
}

int fail_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return 0;
    last_error = std::string(operation) + ": " + cudaGetErrorString(status);
    return static_cast<int>(status);
}

int fail_cublas(cublasStatus_t status, const char* operation) {
    if (status == CUBLAS_STATUS_SUCCESS) return 0;
    last_error = std::string(operation) + ": cuBLAS status " + std::to_string(static_cast<int>(status));
    return 10000 + static_cast<int>(status);
}

__global__ void h3_conv1d_im2col_f32(const float* input, float* columns,int batch,int in_channels,int input_length,int output_length,int kernel_size,int stride,int padding,int dilation) {
 const size_t index=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
 const size_t reduction=static_cast<size_t>(in_channels)*kernel_size,positions=static_cast<size_t>(batch)*output_length,total=reduction*positions;
 if(index>=total)return;
 const size_t column=index/reduction,feature=index%reduction;
 const int channel=static_cast<int>(feature/kernel_size),tap=static_cast<int>(feature%kernel_size);
 const int b=static_cast<int>(column/output_length),op=static_cast<int>(column%output_length);
 const int ip=op*stride-padding+tap*dilation;
 columns[index]=(ip>=0&&ip<input_length)?input[(static_cast<size_t>(b)*in_channels+channel)*input_length+ip]:0.0f;
}
__global__ void h3_add_bias_channel_major_f32(float* output,const float* bias,size_t elements,int output_length,int out_channels) {
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<elements)output[i]+=bias[(i/output_length)%out_channels];
}
__global__ void h3_zero_f32(float* output,size_t elements) {
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<elements)output[i]=0.0f;
}
__global__ void h3_conv_transpose_scatter_f32(const float* columns,float* output,int batch,int out_channels,int input_length,int output_length,int kernel_size,int stride,int padding,int dilation) {
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
 const size_t features=static_cast<size_t>(out_channels)*kernel_size,positions=static_cast<size_t>(batch)*input_length,total=features*positions;
 if(i>=total)return;
 const size_t position=i/features,feature=i%features;
 const int channel=static_cast<int>(feature/kernel_size),tap=static_cast<int>(feature%kernel_size);
 const int b=static_cast<int>(position/input_length),ip=static_cast<int>(position%input_length);
 const int op=ip*stride-padding+tap*dilation;
 if(op>=0&&op<output_length)atomicAdd(&output[(static_cast<size_t>(b)*out_channels+channel)*output_length+op],columns[i]);
}


__global__ void h3_aa_upsample_f32(const float* input,const float* filter,float* output,int batch,int channels,int length) {
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
 const size_t out_length=static_cast<size_t>(length)*2,total=static_cast<size_t>(batch)*channels*out_length;
 if(i>=total)return;
 const int y=static_cast<int>(i%out_length),channel=static_cast<int>((i/out_length)%channels),b=static_cast<int>(i/(out_length*channels));
 const int full_y=y+15;float sum=0.0f;
 for(int p=0;p<12;++p){const int input_pad=(full_y-p);if((input_pad&1)!=0)continue;const int padded_pos=input_pad/2;if(padded_pos<0||padded_pos>=length+10)continue;const int source=max(0,min(length-1,padded_pos-5));sum=fmaf(input[(static_cast<size_t>(b)*channels+channel)*length+source],filter[p],sum);}
 output[i]=2.0f*sum;
}
__global__ void h3_snake_beta_f32(float* values,const float* alpha,const float* beta,size_t elements,int channels,int length) {
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=elements)return;
 const int channel=static_cast<int>((i/length)%channels);
 const float a=expf(alpha[channel]),b=expf(beta[channel]),x=values[i],s=sinf(a*x);
 values[i]=x+(s*s)/(b+1e-9f);
}
__global__ void h3_aa_downsample_f32(const float* input,const float* filter,float* output,int batch,int channels,int length) {
 const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
 const size_t total=static_cast<size_t>(batch)*channels*length;if(i>=total)return;
 const int y=static_cast<int>(i%length),channel=static_cast<int>((i/length)%channels),b=static_cast<int>(i/(static_cast<size_t>(length)*channels));
 const int up_length=length*2;float sum=0.0f;
 for(int k=0;k<12;++k){const int source=max(0,min(up_length-1,y*2+k-5));sum=fmaf(input[(static_cast<size_t>(b)*channels+channel)*up_length+source],filter[k],sum);}
 output[i]=sum;
}


__global__ void h3_add_scaled_f32_kernel(const float* a,const float* b,float* output,size_t elements,float scale){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<elements)output[i]=a[i]+scale*b[i];}
__global__ void h3_scale_f32_kernel(float* values,size_t elements,float scale){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<elements)values[i]*=scale;}
__global__ void h3_clamp_f32_kernel(float* values,size_t elements,float minimum,float maximum){const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<elements)values[i]=fminf(maximum,fmaxf(minimum,values[i]));}

}

extern "C" {

int h3_cuda_get_device_count(int* count) {
    if (!count) {
        last_error = "count pointer is null";
        return -1;
    }
    const auto status = cudaGetDeviceCount(count);
    if (const int error = fail_cuda(status, "cudaGetDeviceCount")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_get_device_info(int ordinal, h3_cuda_device_info* info) {
    if (!info || ordinal < 0) {
        last_error = "invalid device info arguments";
        return -1;
    }
    cudaDeviceProp properties{};
    if (const int error = fail_cuda(cudaGetDeviceProperties(&properties, ordinal), "cudaGetDeviceProperties")) return error;

    std::memset(info, 0, sizeof(*info));
    std::snprintf(info->name, sizeof(info->name), "%s", properties.name);
    info->compute_major = properties.major;
    info->compute_minor = properties.minor;
    info->multiprocessor_count = properties.multiProcessorCount;
    info->total_global_memory = properties.totalGlobalMem;

    if (const int error = fail_cuda(cudaRuntimeGetVersion(&info->runtime_version), "cudaRuntimeGetVersion")) return error;
    if (const int error = fail_cuda(cudaDriverGetVersion(&info->driver_version), "cudaDriverGetVersion")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_get_memory_info(int ordinal, size_t* free_bytes, size_t* total_bytes) {
    if (ordinal < 0 || !free_bytes || !total_bytes) { last_error = "invalid CUDA memory query arguments"; return -1; }
    if (const int error = fail_cuda(cudaSetDevice(ordinal), "cudaSetDevice")) return error;
    if (const int error = fail_cuda(cudaMemGetInfo(free_bytes, total_bytes), "cudaMemGetInfo")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_cublas_self_test(int ordinal, float* max_absolute_error) {
    if (!max_absolute_error || ordinal < 0) {
        last_error = "invalid self-test arguments";
        return -1;
    }

    cublasHandle_t handle = nullptr;
    float *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
    const float a[4] = {1.f, 2.f, 3.f, 4.f};
    const float b[4] = {5.f, 6.f, 7.f, 8.f};
    const float expected[4] = {19.f, 22.f, 43.f, 50.f};
    float actual[4] = {};

    auto cleanup = [&]() {
        if (device_c) cudaFree(device_c);
        if (device_b) cudaFree(device_b);
        if (device_a) cudaFree(device_a);
        if (handle) cublasDestroy(handle);
    };

    if (const int error = fail_cuda(cudaSetDevice(ordinal), "cudaSetDevice")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMalloc(&device_a, sizeof(a)), "cudaMalloc(A)")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMalloc(&device_b, sizeof(b)), "cudaMalloc(B)")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMalloc(&device_c, sizeof(actual)), "cudaMalloc(C)")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMemcpy(device_a, a, sizeof(a), cudaMemcpyHostToDevice), "cudaMemcpy(A)")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMemcpy(device_b, b, sizeof(b), cudaMemcpyHostToDevice), "cudaMemcpy(B)")) { cleanup(); return error; }
    if (const int error = fail_cublas(cublasCreate(&handle), "cublasCreate")) { cleanup(); return error; }

    const float alpha = 1.f, beta = 0.f;
    const auto gemm_status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        2, 2, 2, &alpha, device_b, 2, device_a, 2, &beta, device_c, 2);
    if (const int error = fail_cublas(gemm_status, "cublasSgemm")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) { cleanup(); return error; }
    if (const int error = fail_cuda(cudaMemcpy(actual, device_c, sizeof(actual), cudaMemcpyDeviceToHost), "cudaMemcpy(C)")) { cleanup(); return error; }

    float max_error = 0.f;
    for (int i = 0; i < 4; ++i) max_error = fmaxf(max_error, fabsf(actual[i] - expected[i]));
    *max_absolute_error = max_error;
    cleanup();

    if (max_error > 1e-4f) {
        last_error = "cuBLAS GEMM produced an incorrect result";
        return -2;
    }
    last_error.clear();
    return 0;
}

void* h3_cuda_buffer_create(int ordinal, size_t bytes) {
    if (ordinal < 0 || bytes == 0) {
        last_error = "invalid device buffer allocation arguments";
        return nullptr;
    }
    auto* buffer = new (std::nothrow) DeviceBuffer{};
    if (!buffer) {
        last_error = "host allocation for device buffer handle failed";
        return nullptr;
    }
    if (const int error = fail_cuda(cudaSetDevice(ordinal), "cudaSetDevice")) {
        delete buffer;
        return nullptr;
    }
    if (const int error = fail_cuda(cudaMalloc(&buffer->data, bytes), "cudaMalloc(device tensor)")) {
        delete buffer;
        return nullptr;
    }
    buffer->bytes = bytes;
    buffer->ordinal = ordinal;
    last_error.clear();
    return buffer;
}

int h3_cuda_buffer_upload(void* opaque, const void* source, size_t bytes) {
    auto* buffer = static_cast<DeviceBuffer*>(opaque);
    if (!buffer || !source || bytes == 0 || bytes > buffer->bytes) {
        last_error = "invalid device buffer upload arguments or size";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(buffer->ordinal), "cudaSetDevice")) return error;
    if (const int error = fail_cuda(cudaMemcpy(buffer->data, source, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(host to device)")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_buffer_download(void* opaque, void* destination, size_t bytes) {
    auto* buffer = static_cast<DeviceBuffer*>(opaque);
    if (!buffer || !destination || bytes == 0 || bytes > buffer->bytes) {
        last_error = "invalid device buffer download arguments or size";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(buffer->ordinal), "cudaSetDevice")) return error;
    if (const int error = fail_cuda(cudaMemcpy(destination, buffer->data, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(device to host)")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_buffer_destroy(void* opaque) {
    auto* buffer = static_cast<DeviceBuffer*>(opaque);
    if (!buffer) return 0;
    int result = 0;
    if (buffer->data) {
        if (const int error = fail_cuda(cudaSetDevice(buffer->ordinal), "cudaSetDevice")) result = error;
        else result = fail_cuda(cudaFree(buffer->data), "cudaFree(device tensor)");
    }
    delete buffer;
    if (result == 0) last_error.clear();
    return result;
}

int h3_cuda_sgemm_f32(void* opaque_a, void* opaque_b, void* opaque_c, int m, int n, int k) {
    auto* a = static_cast<DeviceBuffer*>(opaque_a);
    auto* b = static_cast<DeviceBuffer*>(opaque_b);
    auto* c = static_cast<DeviceBuffer*>(opaque_c);
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) {
        last_error = "invalid SGEMM arguments";
        return -1;
    }
    const auto required_a = static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(float);
    const auto required_b = static_cast<size_t>(k) * static_cast<size_t>(n) * sizeof(float);
    const auto required_c = static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float);
    if (a->ordinal != b->ordinal || a->ordinal != c->ordinal ||
        a->bytes < required_a || b->bytes < required_b || c->bytes < required_c) {
        last_error = "SGEMM device buffers have mismatched devices or insufficient capacity";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(a->ordinal), "cudaSetDevice")) return error;

    cublasHandle_t handle = nullptr;
    if (const int error = fail_cublas(cublasCreate(&handle), "cublasCreate")) return error;
    const float alpha = 1.0f, beta = 0.0f;
    const auto status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        n, m, k, &alpha, static_cast<const float*>(b->data), n,
        static_cast<const float*>(a->data), k, &beta, static_cast<float*>(c->data), n);
    int result = fail_cublas(status, "cublasSgemm");
    if (result == 0) result = fail_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    const auto destroy_status = cublasDestroy(handle);
    if (result == 0) result = fail_cublas(destroy_status, "cublasDestroy");
    if (result == 0) last_error.clear();
    return result;
}

int h3_cuda_gemm_bf16(void* opaque_a, void* opaque_b, void* opaque_c, int m, int n, int k) {
    auto* a = static_cast<DeviceBuffer*>(opaque_a);
    auto* b = static_cast<DeviceBuffer*>(opaque_b);
    auto* c = static_cast<DeviceBuffer*>(opaque_c);
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) { last_error = "invalid BF16 GEMM arguments"; return -1; }
    const auto required_a = static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(uint16_t);
    const auto required_b = static_cast<size_t>(k) * static_cast<size_t>(n) * sizeof(uint16_t);
    const auto required_c = static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(uint16_t);
    if (a->ordinal != b->ordinal || a->ordinal != c->ordinal || a->bytes < required_a || b->bytes < required_b || c->bytes < required_c) {
        last_error = "BF16 GEMM device buffers have mismatched devices or insufficient capacity"; return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(a->ordinal), "cudaSetDevice")) return error;
    cublasHandle_t handle = nullptr;
    if (const int error = fail_cublas(cublasCreate(&handle), "cublasCreate")) return error;
    const float alpha = 1.0f, beta = 0.0f;
    const auto status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
        b->data, CUDA_R_16BF, n, a->data, CUDA_R_16BF, k, &beta, c->data, CUDA_R_16BF, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    int result = fail_cublas(status, "cublasGemmEx(BF16)");
    if (result == 0) result = fail_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    const auto destroy_status = cublasDestroy(handle);
    if (result == 0) result = fail_cublas(destroy_status, "cublasDestroy");
    if (result == 0) last_error.clear();
    return result;
}

int h3_cuda_linear_f32(void* opaque_input, void* opaque_weight, void* opaque_bias, void* opaque_output,
    int rows, int in_features, int out_features) {
    auto* input = static_cast<DeviceBuffer*>(opaque_input);
    auto* weight = static_cast<DeviceBuffer*>(opaque_weight);
    auto* bias = static_cast<DeviceBuffer*>(opaque_bias);
    auto* output = static_cast<DeviceBuffer*>(opaque_output);
    if (!input || !weight || !bias || !output || rows <= 0 || in_features <= 0 || out_features <= 0) {
        last_error = "invalid FP32 linear projection arguments";
        return -1;
    }
    const size_t input_bytes = static_cast<size_t>(rows) * static_cast<size_t>(in_features) * sizeof(float);
    const size_t weight_bytes = static_cast<size_t>(out_features) * static_cast<size_t>(in_features) * sizeof(float);
    const size_t bias_bytes = static_cast<size_t>(out_features) * sizeof(float);
    const size_t output_bytes = static_cast<size_t>(rows) * static_cast<size_t>(out_features) * sizeof(float);
    if (input->ordinal != weight->ordinal || input->ordinal != bias->ordinal || input->ordinal != output->ordinal ||
        input->bytes < input_bytes || weight->bytes < weight_bytes || bias->bytes < bias_bytes || output->bytes < output_bytes ||
        input == output || weight == output || bias == output || input == weight || input == bias || weight == bias) {
        last_error = "FP32 linear buffers have mismatched devices, aliasing, or insufficient capacity";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(input->ordinal), "cudaSetDevice")) return error;
    cublasHandle_t handle = nullptr;
    if (const int error = fail_cublas(cublasCreate(&handle), "cublasCreate")) return error;
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major X @ W^T is column-major W @ X^T; Safetensors stores W as [out,in].
    const auto status = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        out_features, rows, in_features, &alpha,
        static_cast<const float*>(weight->data), in_features,
        static_cast<const float*>(input->data), in_features,
        &beta, static_cast<float*>(output->data), out_features);
    int result = fail_cublas(status, "cublasSgemm(FP32 Linear)");
    if (result == 0) {
        constexpr int threads = 256;
        const size_t elements = static_cast<size_t>(rows) * static_cast<size_t>(out_features);
        const int blocks = static_cast<int>((elements + threads - 1) / threads);
        add_bias_f32_kernel<<<blocks, threads>>>(static_cast<float*>(output->data),
            static_cast<const float*>(bias->data), elements, out_features);
        result = fail_cuda(cudaGetLastError(), "FP32 linear bias kernel launch");
    }
    if (result == 0) result = fail_cuda(cudaDeviceSynchronize(), "FP32 linear synchronize");
    const auto destroy_status = cublasDestroy(handle);
    if (result == 0) result = fail_cublas(destroy_status, "cublasDestroy");
    if (result == 0) last_error.clear();
    return result;
}

int h3_cuda_linear_int8_bf16(void* opaque_input,void* opaque_weight,void* opaque_scale,void* opaque_output,int rows,int in_features,int out_features,int scale_count){
 auto*input=static_cast<DeviceBuffer*>(opaque_input);auto*weight=static_cast<DeviceBuffer*>(opaque_weight);auto*scale=static_cast<DeviceBuffer*>(opaque_scale);auto*output=static_cast<DeviceBuffer*>(opaque_output);
 if(!input||!weight||!scale||!output||rows<=0||in_features<=0||out_features<=0||(scale_count!=1&&scale_count!=out_features)){last_error="invalid INT8-to-BF16 linear arguments";return -1;}
 const size_t ib=static_cast<size_t>(rows)*in_features*sizeof(uint16_t),wb=static_cast<size_t>(out_features)*in_features, sb=static_cast<size_t>(scale_count)*sizeof(float),ob=static_cast<size_t>(rows)*out_features*sizeof(uint16_t),db=static_cast<size_t>(out_features)*in_features*sizeof(uint16_t);
 if(input->ordinal!=weight->ordinal||input->ordinal!=scale->ordinal||input->ordinal!=output->ordinal||input->bytes<ib||weight->bytes<wb||scale->bytes<sb||output->bytes<ob||input==output||weight==output||scale==output){last_error="INT8 linear buffers have mismatched devices, aliasing or insufficient capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(input->ordinal),"cudaSetDevice"))return e;
 __nv_bfloat16* dense=nullptr;if(const int e=fail_cuda(cudaMalloc(reinterpret_cast<void**>(&dense),db),"cudaMalloc(INT8 dequantized weight)"))return e;
 constexpr int threads=256;const size_t elements=static_cast<size_t>(out_features)*in_features;const int blocks=static_cast<int>((elements+threads-1)/threads);
 dequantize_int8_rows_bf16_kernel<<<blocks,threads>>>(static_cast<const int8_t*>(weight->data),static_cast<const float*>(scale->data),dense,elements,in_features,scale_count);
 int result=fail_cuda(cudaGetLastError(),"INT8 weight dequantization launch");
 cublasHandle_t handle=nullptr;if(result==0)result=fail_cublas(cublasCreate(&handle),"cublasCreate(INT8 linear)");
 if(result==0){const float alpha=1.0f,beta=0.0f;const auto status=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,out_features,rows,in_features,&alpha,dense,CUDA_R_16BF,in_features,input->data,CUDA_R_16BF,in_features,&beta,output->data,CUDA_R_16BF,out_features,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);result=fail_cublas(status,"cublasGemmEx(dequantized INT8 Linear)");}
 if(handle){const auto e=cublasDestroy(handle);if(result==0)result=fail_cublas(e,"cublasDestroy(INT8 linear)");}
 const auto free_status=cudaFree(dense);if(result==0)result=fail_cuda(free_status,"cudaFree(INT8 dequantized weight)");
 if(result==0)last_error.clear();return result;
}

int h3_cuda_linear_bf16(void* opaque_input, void* opaque_weight, void* opaque_output,
    int rows, int in_features, int out_features) {
    auto* input = static_cast<DeviceBuffer*>(opaque_input);
    auto* weight = static_cast<DeviceBuffer*>(opaque_weight);
    auto* output = static_cast<DeviceBuffer*>(opaque_output);
    if (!input || !weight || !output || rows <= 0 || in_features <= 0 || out_features <= 0) {
        last_error = "invalid BF16 linear projection arguments";
        return -1;
    }
    const size_t input_bytes = static_cast<size_t>(rows) * static_cast<size_t>(in_features) * sizeof(uint16_t);
    const size_t weight_bytes = static_cast<size_t>(out_features) * static_cast<size_t>(in_features) * sizeof(uint16_t);
    const size_t output_bytes = static_cast<size_t>(rows) * static_cast<size_t>(out_features) * sizeof(uint16_t);
    if (input->ordinal != weight->ordinal || input->ordinal != output->ordinal ||
        input->bytes < input_bytes || weight->bytes < weight_bytes || output->bytes < output_bytes) {
        last_error = "BF16 linear buffers have mismatched devices or insufficient capacity";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(input->ordinal), "cudaSetDevice")) return error;
    cublasHandle_t handle = nullptr;
    if (const int error = fail_cublas(cublasCreate(&handle), "cublasCreate")) return error;
    const float alpha = 1.0f, beta = 0.0f;
    // Safetensors stores nn.Linear.weight as [out_features, in_features].
    // Row-major X @ W^T is column-major W @ X^T.
    const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        out_features, rows, in_features, &alpha,
        weight->data, CUDA_R_16BF, in_features,
        input->data, CUDA_R_16BF, in_features,
        &beta, output->data, CUDA_R_16BF, out_features,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    int result = fail_cublas(status, "cublasGemmEx(BF16 Linear)");
    if (result == 0) result = fail_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    const auto destroy_status = cublasDestroy(handle);
    if (result == 0) result = fail_cublas(destroy_status, "cublasDestroy");
    if (result == 0) last_error.clear();
    return result;
}

const char* h3_cuda_last_error(void) {
    return last_error.c_str();
}

uint32_t h3_cuda_abi_version(void) {
    return 0x00010018u;
}

int h3_cuda_rope_3axis_bf16(void* opaque_input, void* opaque_positions, void* opaque_output, int tokens, int heads, float theta) {
    auto* input = static_cast<DeviceBuffer*>(opaque_input);
    auto* positions = static_cast<DeviceBuffer*>(opaque_positions);
    auto* output = static_cast<DeviceBuffer*>(opaque_output);
    if (!input || !positions || !output || tokens <= 0 || heads <= 0 || !std::isfinite(theta) || theta <= 0.0f) {
        last_error = "invalid three-axis BF16 RoPE arguments"; return -1;
    }
    const size_t elements = static_cast<size_t>(tokens) * static_cast<size_t>(heads) * 128;
    const size_t tensor_bytes = elements * sizeof(uint16_t);
    const size_t position_bytes = static_cast<size_t>(tokens) * 3 * sizeof(int32_t);
    if (input->ordinal != positions->ordinal || input->ordinal != output->ordinal || input->bytes < tensor_bytes || output->bytes < tensor_bytes || positions->bytes < position_bytes) {
        last_error = "three-axis BF16 RoPE buffers have mismatched devices or insufficient capacity"; return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(input->ordinal), "cudaSetDevice")) return error;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((elements + threads - 1) / threads);
    rope_3axis_bf16_kernel<<<blocks, threads>>>(static_cast<const __nv_bfloat16*>(input->data), static_cast<const float*>(positions->data), static_cast<__nv_bfloat16*>(output->data), elements, heads, theta);
    if (const int error = fail_cuda(cudaGetLastError(), "three-axis RoPE kernel launch")) return error;
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "three-axis RoPE kernel synchronize")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_swiglu_bf16(void* opaque_input, void* opaque_output, int rows, int columns) {
    auto* input = static_cast<DeviceBuffer*>(opaque_input);
    auto* output = static_cast<DeviceBuffer*>(opaque_output);
    if (!input || !output || rows <= 0 || columns <= 0) { last_error = "invalid BF16 SwiGLU arguments"; return -1; }
    const size_t elements = static_cast<size_t>(rows) * static_cast<size_t>(columns);
    const size_t input_bytes = elements * 2 * sizeof(uint16_t);
    const size_t output_bytes = elements * sizeof(uint16_t);
    if (input->ordinal != output->ordinal || input->bytes < input_bytes || output->bytes < output_bytes) {
        last_error = "BF16 SwiGLU buffers have mismatched devices or insufficient capacity"; return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(input->ordinal), "cudaSetDevice")) return error;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((elements + threads - 1) / threads);
    swiglu_bf16_kernel<<<blocks, threads>>>(static_cast<const __nv_bfloat16*>(input->data), static_cast<__nv_bfloat16*>(output->data), elements, columns);
    if (const int error = fail_cuda(cudaGetLastError(), "SwiGLU kernel launch")) return error;
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "SwiGLU kernel synchronize")) return error;
    last_error.clear();
    return 0;
}


int h3_cuda_repeat_kv_bf16(void* oi,void* oo,int tokens,int heads,int kv_heads){auto*in=static_cast<DeviceBuffer*>(oi);auto*out=static_cast<DeviceBuffer*>(oo);if(!in||!out||tokens<=0||heads<=0||kv_heads<=0||heads%kv_heads!=0||heads>256||kv_heads>heads){last_error="invalid BF16 repeat-KV dimensions";return -1;}const size_t ib=static_cast<size_t>(tokens)*kv_heads*128*2,ob=static_cast<size_t>(tokens)*heads*128*2;if(in->ordinal!=out->ordinal||in->bytes<ib||out->bytes<ob||in==out){last_error="repeat-KV buffers have mismatched devices, aliasing or insufficient capacity";return -1;}if(const int e=fail_cuda(cudaSetDevice(in->ordinal),"cudaSetDevice"))return e;constexpr int threads=256;const size_t elements=static_cast<size_t>(tokens)*heads*128;repeat_kv_bf16_kernel<<<static_cast<int>((elements+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(in->data),static_cast<__nv_bfloat16*>(out->data),elements,tokens,heads,kv_heads);if(const int e=fail_cuda(cudaGetLastError(),"repeat-KV launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"repeat-KV synchronize"))return e;last_error.clear();return 0;}
int h3_cuda_rope_qwen_bf16(void* oi,void* oc,void* os,void* oo,int tokens,int heads,int head_dim){auto*in=static_cast<DeviceBuffer*>(oi);auto*c=static_cast<DeviceBuffer*>(oc);auto*s=static_cast<DeviceBuffer*>(os);auto*out=static_cast<DeviceBuffer*>(oo);if(!in||!c||!s||!out||tokens<=0||heads<=0||head_dim<=0||head_dim%2!=0||head_dim>256){last_error="invalid Qwen RoPE dimensions";return -1;}const size_t elems=static_cast<size_t>(tokens)*heads*head_dim,ib=elems*2,cb=static_cast<size_t>(tokens)*(head_dim/2)*4;if(in->ordinal!=c->ordinal||in->ordinal!=s->ordinal||in->ordinal!=out->ordinal||in->bytes<ib||out->bytes<ib||c->bytes<cb||s->bytes<cb||in==out){last_error="Qwen RoPE buffers have mismatched devices or insufficient capacity";return -1;}if(const int e=fail_cuda(cudaSetDevice(in->ordinal),"cudaSetDevice"))return e;constexpr int threads=256;rope_qwen_bf16_kernel<<<static_cast<int>((elems+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(in->data),static_cast<const float*>(c->data),static_cast<const float*>(s->data),static_cast<__nv_bfloat16*>(out->data),elems,tokens,heads,head_dim);if(const int e=fail_cuda(cudaGetLastError(),"Qwen RoPE launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"Qwen RoPE synchronize"))return e;last_error.clear();return 0;}
int h3_cuda_swiglu_separate_bf16(void* og,void* ou,void* oo,int rows,int columns){auto*g=static_cast<DeviceBuffer*>(og);auto*u=static_cast<DeviceBuffer*>(ou);auto*out=static_cast<DeviceBuffer*>(oo);if(!g||!u||!out||rows<=0||columns<=0){last_error="invalid separate SwiGLU arguments";return -1;}const size_t bytes=static_cast<size_t>(rows)*columns*2;if(g->ordinal!=u->ordinal||g->ordinal!=out->ordinal||g->bytes<bytes||u->bytes<bytes||out->bytes<bytes||g==out||u==out){last_error="separate SwiGLU buffers have mismatched devices, aliasing or insufficient capacity";return -1;}if(const int e=fail_cuda(cudaSetDevice(g->ordinal),"cudaSetDevice"))return e;constexpr int threads=256;const size_t elements=static_cast<size_t>(rows)*columns;swiglu_separate_bf16_kernel<<<static_cast<int>((elements+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(g->data),static_cast<const __nv_bfloat16*>(u->data),static_cast<__nv_bfloat16*>(out->data),elements);if(const int e=fail_cuda(cudaGetLastError(),"separate SwiGLU launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"separate SwiGLU synchronize"))return e;last_error.clear();return 0;}

int h3_cuda_add_bias_bf16(void* opaque_output,void* opaque_bias,int rows,int columns){auto*out=static_cast<DeviceBuffer*>(opaque_output);auto*bias=static_cast<DeviceBuffer*>(opaque_bias);if(!out||!bias||rows<=0||columns<=0){last_error="invalid BF16 bias arguments";return -1;}const size_t elements=static_cast<size_t>(rows)*static_cast<size_t>(columns),out_bytes=elements*sizeof(uint16_t),bias_bytes=static_cast<size_t>(columns)*sizeof(uint16_t);if(out->ordinal!=bias->ordinal||out->bytes<out_bytes||bias->bytes<bias_bytes||out==bias){last_error="BF16 bias buffers have mismatched devices, aliasing or insufficient capacity";return -1;}if(const int e=fail_cuda(cudaSetDevice(out->ordinal),"cudaSetDevice"))return e;constexpr int threads=256;const int blocks=static_cast<int>((elements+threads-1)/threads);add_bias_bf16_kernel<<<blocks,threads>>>(static_cast<__nv_bfloat16*>(out->data),static_cast<const __nv_bfloat16*>(bias->data),elements,columns);if(const int e=fail_cuda(cudaGetLastError(),"BF16 bias kernel launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"BF16 bias kernel synchronize"))return e;last_error.clear();return 0;}

int h3_cuda_rmsnorm_bf16(void* opaque_input, void* opaque_weight, void* opaque_output, int rows, int columns, float epsilon) {
    auto* input = static_cast<DeviceBuffer*>(opaque_input);
    auto* weight = static_cast<DeviceBuffer*>(opaque_weight);
    auto* output = static_cast<DeviceBuffer*>(opaque_output);
    if (!input || !weight || !output || rows <= 0 || columns <= 0 || !std::isfinite(epsilon) || epsilon <= 0.0f) {
        last_error = "invalid BF16 RMSNorm arguments"; return -1;
    }
    const size_t matrix_bytes = static_cast<size_t>(rows) * static_cast<size_t>(columns) * sizeof(uint16_t);
    const size_t weight_bytes = static_cast<size_t>(columns) * sizeof(uint16_t);
    if (input->ordinal != weight->ordinal || input->ordinal != output->ordinal || input->bytes < matrix_bytes || output->bytes < matrix_bytes || weight->bytes < weight_bytes) {
        last_error = "BF16 RMSNorm buffers have mismatched devices or insufficient capacity"; return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(input->ordinal), "cudaSetDevice")) return error;
    rmsnorm_bf16_kernel<<<rows, 256>>>(static_cast<const __nv_bfloat16*>(input->data), static_cast<const __nv_bfloat16*>(weight->data), static_cast<__nv_bfloat16*>(output->data), columns, epsilon);
    if (const int error = fail_cuda(cudaGetLastError(), "RMSNorm kernel launch")) return error;
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "RMSNorm kernel synchronize")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_attention_reference_bf16(void* opaque_query, void* opaque_key, void* opaque_value,
    void* opaque_mask, void* opaque_output, int tokens, int heads, float scale) {
    auto* query = static_cast<DeviceBuffer*>(opaque_query);
    auto* key = static_cast<DeviceBuffer*>(opaque_key);
    auto* value = static_cast<DeviceBuffer*>(opaque_value);
    auto* mask = static_cast<DeviceBuffer*>(opaque_mask);
    auto* output = static_cast<DeviceBuffer*>(opaque_output);
    if (!query || !key || !value || !output || tokens <= 0 || tokens > 4096 || heads <= 0 || heads > 256 ||
        !std::isfinite(scale) || scale <= 0.0f) {
        last_error = "invalid BF16 reference attention arguments (tokens must be 1..4096)";
        return -1;
    }
    const size_t tensor_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(heads) * 128 * sizeof(uint16_t);
    const size_t mask_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(tokens) * sizeof(float);
    if (query->ordinal != key->ordinal || query->ordinal != value->ordinal || query->ordinal != output->ordinal ||
        query->bytes < tensor_bytes || key->bytes < tensor_bytes || value->bytes < tensor_bytes || output->bytes < tensor_bytes ||
        (mask && (mask->ordinal != query->ordinal || mask->bytes < mask_bytes))) {
        last_error = "BF16 reference attention buffers have mismatched devices or insufficient capacity";
        return -1;
    }
    if (const int error = fail_cuda(cudaSetDevice(query->ordinal), "cudaSetDevice")) return error;
    constexpr int threads = 128;
    const dim3 grid(static_cast<unsigned int>(tokens * heads));
    attention_reference_bf16_kernel<<<grid, threads, static_cast<size_t>(tokens) * sizeof(float)>>>(
        static_cast<const __nv_bfloat16*>(query->data), static_cast<const __nv_bfloat16*>(key->data),
        static_cast<const __nv_bfloat16*>(value->data), mask ? static_cast<const float*>(mask->data) : nullptr,
        static_cast<__nv_bfloat16*>(output->data), tokens, heads, scale);
    if (const int error = fail_cuda(cudaGetLastError(), "reference attention kernel launch")) return error;
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "reference attention kernel synchronize")) return error;
    last_error.clear();
    return 0;
}





int h3_cuda_attention_tiled_bf16(void* oq,void* ok,void* ov,void* om,void* oo,int tokens,int heads,float scale){
 auto*q=static_cast<DeviceBuffer*>(oq);auto*k=static_cast<DeviceBuffer*>(ok);auto*v=static_cast<DeviceBuffer*>(ov);auto*m=static_cast<DeviceBuffer*>(om);auto*out=static_cast<DeviceBuffer*>(oo);
 if(!q||!k||!v||!out||tokens<=0||heads<=0||heads>256||static_cast<int64_t>(tokens)*heads>INT_MAX||!std::isfinite(scale)||scale<=0.0f){last_error="invalid BF16 tiled attention arguments";return -1;}
 const size_t bytes=static_cast<size_t>(tokens)*static_cast<size_t>(heads)*128*sizeof(uint16_t);
 if(q->ordinal!=k->ordinal||q->ordinal!=v->ordinal||q->ordinal!=out->ordinal||q->bytes<bytes||k->bytes<bytes||v->bytes<bytes||out->bytes<bytes||(m&&(m->ordinal!=q->ordinal||m->bytes<static_cast<size_t>(tokens)*static_cast<size_t>(tokens)*sizeof(float)))){last_error="BF16 tiled attention buffers have mismatched devices or insufficient capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(q->ordinal),"cudaSetDevice"))return e;
 attention_tiled_bf16_kernel<<<static_cast<unsigned int>(tokens*heads),128>>>(static_cast<const __nv_bfloat16*>(q->data),static_cast<const __nv_bfloat16*>(k->data),static_cast<const __nv_bfloat16*>(v->data),m?static_cast<const float*>(m->data):nullptr,static_cast<__nv_bfloat16*>(out->data),tokens,heads,scale);
 if(const int e=fail_cuda(cudaGetLastError(),"tiled attention kernel launch"))return e;
 if(const int e=fail_cuda(cudaDeviceSynchronize(),"tiled attention kernel synchronize"))return e;last_error.clear();return 0;
}

int h3_cuda_adaln_from_table_f32(void* opaque_table, void* opaque_timesteps, void* opaque_tags,
    void* opaque_weight, void* opaque_bias, void* opaque_shift_msa, void* opaque_scale_msa,
    void* opaque_gate_msa, void* opaque_shift_mlp, void* opaque_scale_mlp, void* opaque_gate_mlp,
    int tokens, int hidden, int rank, int grid_size) {
    auto* table = static_cast<DeviceBuffer*>(opaque_table);
    auto* timesteps = static_cast<DeviceBuffer*>(opaque_timesteps);
    auto* tags = static_cast<DeviceBuffer*>(opaque_tags);
    auto* weight = static_cast<DeviceBuffer*>(opaque_weight);
    auto* bias = static_cast<DeviceBuffer*>(opaque_bias);
    auto* shift_msa = static_cast<DeviceBuffer*>(opaque_shift_msa);
    auto* scale_msa = static_cast<DeviceBuffer*>(opaque_scale_msa);
    auto* gate_msa = static_cast<DeviceBuffer*>(opaque_gate_msa);
    auto* shift_mlp = static_cast<DeviceBuffer*>(opaque_shift_mlp);
    auto* scale_mlp = static_cast<DeviceBuffer*>(opaque_scale_mlp);
    auto* gate_mlp = static_cast<DeviceBuffer*>(opaque_gate_mlp);
    if (!table || !timesteps || !tags || !weight || !bias || !shift_msa || !scale_msa || !gate_msa ||
        !shift_mlp || !scale_mlp || !gate_mlp || tokens <= 0 || tokens > 32768 || hidden <= 0 ||
        hidden > 8192 || rank <= 0 || rank > 64 || grid_size < 2 || grid_size > 4097) {
        last_error = "invalid pruned H3 AdaLN table projection arguments";
        return -1;
    }
    const int ordinal = table->ordinal;
    const size_t rows = static_cast<size_t>(3) * 6 * hidden;
    const size_t output_elements = static_cast<size_t>(tokens) * hidden;
    const size_t table_bytes = static_cast<size_t>(grid_size) * rank * sizeof(float);
    const size_t timestep_bytes = static_cast<size_t>(tokens) * sizeof(float);
    const size_t tag_bytes = static_cast<size_t>(tokens) * sizeof(int32_t);
    const size_t weight_bytes = rows * rank * sizeof(float);
    const size_t bias_bytes = rows * sizeof(float);
    const size_t float_output_bytes = output_elements * sizeof(float);
    const size_t gate_output_bytes = output_elements * sizeof(uint16_t);
    DeviceBuffer* buffers[] = {table, timesteps, tags, weight, bias, shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp};
    const size_t sizes[] = {table_bytes, timestep_bytes, tag_bytes, weight_bytes, bias_bytes,
        float_output_bytes, float_output_bytes, gate_output_bytes, float_output_bytes, float_output_bytes, gate_output_bytes};
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i) {
        if (buffers[i]->ordinal != ordinal || buffers[i]->bytes < sizes[i]) {
            last_error = "pruned H3 AdaLN buffers have mismatched devices or insufficient capacity";
            return -1;
        }
    }
    if (const int error = fail_cuda(cudaSetDevice(ordinal), "cudaSetDevice")) return error;
    const size_t elements = output_elements * 6;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((elements + threads - 1) / threads);
    adaln_table_projection_f32_kernel<<<blocks, threads>>>(
        static_cast<const float*>(table->data), static_cast<const float*>(timesteps->data),
        static_cast<const int32_t*>(tags->data), static_cast<const float*>(weight->data),
        static_cast<const float*>(bias->data), static_cast<float*>(shift_msa->data),
        static_cast<float*>(scale_msa->data), static_cast<__nv_bfloat16*>(gate_msa->data),
        static_cast<float*>(shift_mlp->data), static_cast<float*>(scale_mlp->data),
        static_cast<__nv_bfloat16*>(gate_mlp->data), tokens, hidden, rank, grid_size);
    if (const int error = fail_cuda(cudaGetLastError(), "pruned H3 AdaLN kernel launch")) return error;
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "pruned H3 AdaLN kernel synchronize")) return error;
    last_error.clear();
    return 0;
}

int h3_cuda_transformer_block_bf16(const h3_cuda_transformer_block_args* args) {
    if (!args) { last_error = "transformer block argument struct is null"; return -1; }
    const int tokens = args->tokens;
    const int hidden = args->hidden_size;
    const int heads = args->heads;
    const int ffn = args->ffn_size;
    if (tokens <= 0 || tokens > 32768 || hidden <= 0 || hidden > 8192 || heads <= 0 || heads > 56 ||
        ffn <= 0 || ffn > 14336 || !std::isfinite(args->epsilon) || args->epsilon <= 0.0f ||
        !std::isfinite(args->rope_theta) || args->rope_theta <= 0.0f) {
        last_error = "invalid H3 block dimensions or numeric parameters";
        return -1;
    }

    auto* hidden_buffer = static_cast<DeviceBuffer*>(args->hidden);
    if (!hidden_buffer) { last_error = "H3 block hidden-state buffer is null"; return -1; }
    const int ordinal = hidden_buffer->ordinal;
    const size_t token_hidden_bytes = static_cast<size_t>(tokens) * hidden * sizeof(uint16_t);
    const size_t inner = static_cast<size_t>(heads) * 128;
    const size_t token_inner_bytes = static_cast<size_t>(tokens) * inner * sizeof(uint16_t);
    const size_t norm_bytes = static_cast<size_t>(hidden) * sizeof(uint16_t);
    const size_t qk_norm_bytes = 128 * sizeof(uint16_t);
    const size_t position_bytes = static_cast<size_t>(tokens) * 3 * sizeof(int32_t);
    const size_t ffn_packed_bytes = static_cast<size_t>(tokens) * 2 * static_cast<size_t>(ffn) * sizeof(uint16_t);
    const size_t ffn_activation_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(ffn) * sizeof(uint16_t);
    const size_t qkv_weight_bytes = static_cast<size_t>(hidden) * inner * sizeof(uint16_t);
    const size_t output_weight_bytes = inner * static_cast<size_t>(hidden) * sizeof(uint16_t);
    const size_t ffn_in_weight_bytes = 2 * static_cast<size_t>(ffn) * hidden * sizeof(uint16_t);
    const size_t ffn_out_weight_bytes = static_cast<size_t>(hidden) * ffn * sizeof(uint16_t);

    const void* external_ptrs[] = {
        args->hidden, args->norm1_weight, args->shift_msa, args->scale_msa, args->gate_msa,
        args->q_norm_weight, args->k_norm_weight, args->positions, args->norm2_weight,
        args->shift_mlp, args->scale_mlp, args->gate_mlp, args->output
    };
    const size_t float_modulation_bytes = static_cast<size_t>(tokens) * hidden * sizeof(float);
    const size_t external_sizes[] = {
        token_hidden_bytes, norm_bytes, float_modulation_bytes, float_modulation_bytes, token_hidden_bytes,
        qk_norm_bytes, qk_norm_bytes, position_bytes, norm_bytes, float_modulation_bytes,
        float_modulation_bytes, token_hidden_bytes, token_hidden_bytes
    };
    for (size_t i = 0; i < sizeof(external_ptrs) / sizeof(external_ptrs[0]); ++i) {
        auto* buffer = static_cast<DeviceBuffer*>(const_cast<void*>(external_ptrs[i]));
        if (!buffer || buffer->ordinal != ordinal || buffer->bytes < external_sizes[i]) {
            last_error = "H3 transformer block has a null, wrong-device, or undersized non-projection buffer";
            return -1;
        }
    }
    const size_t projection_bytes[] = {
        qkv_weight_bytes, qkv_weight_bytes, qkv_weight_bytes, output_weight_bytes,
        ffn_in_weight_bytes, ffn_out_weight_bytes
    };
    void* projection_weights[] = {args->q_weight, args->k_weight, args->v_weight,
        args->out_weight, args->ffn_in_weight, args->ffn_out_weight};
    void* projection_scales[] = {args->q_weight_scale, args->k_weight_scale, args->v_weight_scale,
        args->out_weight_scale, args->ffn_in_weight_scale, args->ffn_out_weight_scale};
    const unsigned int projection_bits[] = {1u, 2u, 4u, 8u, 16u, 32u};
    for (int i = 0; i < 6; ++i) {
        auto* weight = static_cast<DeviceBuffer*>(projection_weights[i]);
        const bool quantized = (args->convrot_mask & projection_bits[i]) != 0;
        const size_t required = quantized ? projection_bytes[i] / 2 : projection_bytes[i];
        if (!weight || weight->ordinal != ordinal || weight->bytes < required) {
            last_error = "H3 transformer projection weight has invalid device or capacity";
            return -1;
        }
        if (quantized) {
            auto* scale = static_cast<DeviceBuffer*>(projection_scales[i]);
            const size_t rows = (i == 0 || i == 1 || i == 2) ? inner :
                (i == 3 || i == 5) ? hidden : 2 * static_cast<size_t>(ffn);
            if (!scale || scale->ordinal != ordinal || scale->bytes < rows * sizeof(float)) {
                last_error = "H3 ConvRot projection is missing its per-row FP32 scales";
                return -1;
            }
        }
    }

    std::vector<void*> scratch;
    auto allocate = [&](size_t bytes) -> void* {
        void* buffer = h3_cuda_buffer_create(ordinal, bytes);
        if (buffer) scratch.push_back(buffer);
        return buffer;
    };
    auto cleanup = [&]() {
        for (void* buffer : scratch) h3_cuda_buffer_destroy(buffer);
        scratch.clear();
    };
    auto fail = [&](int status) {
        const std::string diagnostic = last_error;
        cleanup();
        last_error = diagnostic;
        return status;
    };

    void* norm_work = allocate(token_hidden_bytes);
    void* q = allocate(token_inner_bytes);
    void* k = allocate(token_inner_bytes);
    void* v = allocate(token_inner_bytes);
    void* q_rot = allocate(token_inner_bytes);
    void* k_rot = allocate(token_inner_bytes);
    void* attention_projection = allocate(token_hidden_bytes);
    void* ffn_packed = allocate(ffn_packed_bytes);
    void* ffn_projection = allocate(token_hidden_bytes);
    if (!norm_work || !q || !k || !v || !q_rot || !k_rot || !attention_projection || !ffn_packed || !ffn_projection) {
        last_error = "allocating H3 transformer block scratch buffers failed";
        return fail(-1);
    }

    auto project = [&](void* input, void* weight, void* scale, void* output,
                        int rows, int in_features, int out_features, unsigned int bit) -> int {
        if ((args->convrot_mask & bit) == 0)
            return h3_cuda_linear_bf16(input, weight, output, rows, in_features, out_features);
        const int group = (in_features % 256 == 0) ? 256 : (in_features % 64 == 0) ? 64 :
                          (in_features % 16 == 0) ? 16 : 0;
        if (group == 0) { last_error = "ConvRot projection input width has no supported H4 group"; return -1; }
        return h3_cuda_linear_convrot_bf16(input, weight, scale, output, rows, in_features, out_features, group);
    };

    const int norm1_status = h3_cuda_rmsnorm_bf16(args->hidden, args->norm1_weight, norm_work, tokens, hidden, args->epsilon);
    if (norm1_status) return fail(norm1_status);
    const size_t hidden_elements = static_cast<size_t>(tokens) * hidden;
    constexpr int threads = 256;
    const int hidden_blocks = static_cast<int>((hidden_elements + threads - 1) / threads);
    adaln_bf16_kernel<<<hidden_blocks, threads>>>(static_cast<const __nv_bfloat16*>(norm_work),
        static_cast<const float*>(args->scale_msa), static_cast<const float*>(args->shift_msa),
        static_cast<__nv_bfloat16*>(norm_work), hidden_elements);
    if (const int error = fail_cuda(cudaGetLastError(), "H3 attention AdaLN launch")) return fail(error);
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "H3 attention AdaLN synchronize")) return fail(error);

    int status = project(norm_work, args->q_weight, args->q_weight_scale, q, tokens, hidden, static_cast<int>(inner), 1u);
    if (status) return fail(status);
    status = project(norm_work, args->k_weight, args->k_weight_scale, k, tokens, hidden, static_cast<int>(inner), 2u);
    if (status) return fail(status);
    status = project(norm_work, args->v_weight, args->v_weight_scale, v, tokens, hidden, static_cast<int>(inner), 4u);
    if (status) return fail(status);

    status = h3_cuda_rmsnorm_bf16(q, args->q_norm_weight, q, tokens * heads, 128, args->epsilon);
    if (status) return fail(status);
    status = h3_cuda_rmsnorm_bf16(k, args->k_norm_weight, k, tokens * heads, 128, args->epsilon);
    if (status) return fail(status);
    status = h3_cuda_rope_3axis_bf16(q, args->positions, q_rot, tokens, heads, args->rope_theta);
    if (status) return fail(status);
    status = h3_cuda_rope_3axis_bf16(k, args->positions, k_rot, tokens, heads, args->rope_theta);
    if (status) return fail(status);
    status = h3_cuda_attention_tiled_bf16(q_rot, k_rot, v, nullptr, q, tokens, heads, 1.0f / sqrtf(128.0f));
    if (status) return fail(status);
    status = project(q, args->out_weight, args->out_weight_scale, attention_projection, tokens, static_cast<int>(inner), hidden, 8u);
    if (status) return fail(status);

    gated_residual_bf16_kernel<<<hidden_blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(args->hidden), static_cast<const __nv_bfloat16*>(attention_projection),
        static_cast<const __nv_bfloat16*>(args->gate_msa), static_cast<__nv_bfloat16*>(args->output), hidden_elements);
    if (const int error = fail_cuda(cudaGetLastError(), "H3 attention residual launch")) return fail(error);
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "H3 attention residual synchronize")) return fail(error);

    status = h3_cuda_rmsnorm_bf16(args->output, args->norm2_weight, norm_work, tokens, hidden, args->epsilon);
    if (status) return fail(status);
    adaln_bf16_kernel<<<hidden_blocks, threads>>>(static_cast<const __nv_bfloat16*>(norm_work),
        static_cast<const float*>(args->scale_mlp), static_cast<const float*>(args->shift_mlp),
        static_cast<__nv_bfloat16*>(norm_work), hidden_elements);
    if (const int error = fail_cuda(cudaGetLastError(), "H3 FFN AdaLN launch")) return fail(error);
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "H3 FFN AdaLN synchronize")) return fail(error);

    status = project(norm_work, args->ffn_in_weight, args->ffn_in_weight_scale, ffn_packed, tokens, hidden, 2 * ffn, 16u);
    if (status) return fail(status);
    status = h3_cuda_swiglu_bf16(ffn_packed, ffn_packed, tokens, ffn);
    if (status) return fail(status);
    status = project(ffn_packed, args->ffn_out_weight, args->ffn_out_weight_scale, ffn_projection, tokens, ffn, hidden, 32u);
    if (status) return fail(status);

    gated_residual_bf16_kernel<<<hidden_blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(args->output), static_cast<const __nv_bfloat16*>(ffn_projection),
        static_cast<const __nv_bfloat16*>(args->gate_mlp), static_cast<__nv_bfloat16*>(args->output), hidden_elements);
    if (const int error = fail_cuda(cudaGetLastError(), "H3 FFN residual launch")) return fail(error);
    if (const int error = fail_cuda(cudaDeviceSynchronize(), "H3 FFN residual synchronize")) return fail(error);

    cleanup();
    last_error.clear();
    return 0;
}






int h3_cuda_append_video_decoder_registers_bf16(void* ip,void* ir,void* io,int patch_tokens,int hidden,int register_tokens){
 auto*p=static_cast<DeviceBuffer*>(ip);auto*r=static_cast<DeviceBuffer*>(ir);auto*out=static_cast<DeviceBuffer*>(io);
 if(!p||!r||!out||patch_tokens<=0||hidden<=0||register_tokens<=0){last_error="invalid video decoder suffix arguments";return -1;}
 const size_t patch_bytes=static_cast<size_t>(patch_tokens)*hidden*sizeof(uint16_t),register_bytes=static_cast<size_t>(register_tokens)*hidden*sizeof(uint16_t),output_bytes=(static_cast<size_t>(patch_tokens)+register_tokens+1)*hidden*sizeof(uint16_t);
 if(p->ordinal!=r->ordinal||p->ordinal!=out->ordinal||p->bytes<patch_bytes||r->bytes<register_bytes||out->bytes<output_bytes){last_error="video decoder suffix buffers have invalid device or capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(p->ordinal),"cudaSetDevice(video decoder suffix)"))return e;
 const size_t elements=output_bytes/sizeof(uint16_t);constexpr int threads=256;
 append_video_decoder_registers_bf16_kernel<<<static_cast<unsigned int>((elements+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(p->data),static_cast<const __nv_bfloat16*>(r->data),static_cast<__nv_bfloat16*>(out->data),patch_tokens,hidden,register_tokens);
 if(const int e=fail_cuda(cudaGetLastError(),"video decoder suffix launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"video decoder suffix synchronize"))return e;last_error.clear();return 0;
}

int h3_cuda_rmsnorm_bf16_f32weight(void* oi,void* ow,void* oo,int rows,int columns,float epsilon){
 auto*in=static_cast<DeviceBuffer*>(oi);auto*w=static_cast<DeviceBuffer*>(ow);auto*out=static_cast<DeviceBuffer*>(oo);
 if(!in||!w||!out||rows<=0||columns<=0||!std::isfinite(epsilon)||epsilon<=0.0f){last_error="invalid BF16 RMSNorm F32-weight arguments";return -1;}
 const size_t bytes=static_cast<size_t>(rows)*columns*sizeof(uint16_t),weight_bytes=static_cast<size_t>(columns)*sizeof(float);
 if(in->ordinal!=w->ordinal||in->ordinal!=out->ordinal||in->bytes<bytes||w->bytes<weight_bytes||out->bytes<bytes){last_error="BF16 RMSNorm F32-weight buffers have invalid device or capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(in->ordinal),"cudaSetDevice(RMSNorm F32 weight)"))return e;rmsnorm_bf16_f32weight_kernel<<<rows,256>>>(static_cast<const __nv_bfloat16*>(in->data),static_cast<const float*>(w->data),static_cast<__nv_bfloat16*>(out->data),columns,epsilon);
 if(const int e=fail_cuda(cudaGetLastError(),"RMSNorm F32-weight launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"RMSNorm F32-weight synchronize"))return e;last_error.clear();return 0;
}

int h3_cuda_swiglu_gate_value_bf16(void* oi,void* oo,int rows,int columns){
 auto*in=static_cast<DeviceBuffer*>(oi);auto*out=static_cast<DeviceBuffer*>(oo);
 if(!in||!out||rows<=0||columns<=0){last_error="invalid gate-value SwiGLU arguments";return -1;}
 const size_t elements=static_cast<size_t>(rows)*columns,bytes=elements*sizeof(uint16_t);
 if(in->ordinal!=out->ordinal||in->bytes<bytes*2||out->bytes<bytes){last_error="gate-value SwiGLU buffers have invalid device or capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(in->ordinal),"cudaSetDevice(gate-value SwiGLU)"))return e;constexpr int threads=256;
 swiglu_gate_value_bf16_kernel<<<static_cast<unsigned int>((elements+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(in->data),static_cast<__nv_bfloat16*>(out->data),elements,columns);
 if(const int e=fail_cuda(cudaGetLastError(),"gate-value SwiGLU launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"gate-value SwiGLU synchronize"))return e;last_error.clear();return 0;
}

int h3_cuda_layernorm_bf16(void* oi,void* ow,void* ob,void* oo,int rows,int columns,float epsilon){
 auto*in=static_cast<DeviceBuffer*>(oi);auto*w=static_cast<DeviceBuffer*>(ow);auto*b=static_cast<DeviceBuffer*>(ob);auto*out=static_cast<DeviceBuffer*>(oo);
 if(!in||!w||!b||!out||rows<=0||columns<=0||!std::isfinite(epsilon)||epsilon<=0.0f){last_error="invalid BF16 LayerNorm arguments";return -1;}
 const size_t bytes=static_cast<size_t>(rows)*columns*sizeof(uint16_t),vector_bytes=static_cast<size_t>(columns)*sizeof(uint16_t);
 if(in->ordinal!=w->ordinal||in->ordinal!=b->ordinal||in->ordinal!=out->ordinal||in->bytes<bytes||out->bytes<bytes||w->bytes<static_cast<size_t>(columns)*sizeof(float)||b->bytes<static_cast<size_t>(columns)*sizeof(float)){last_error="BF16 LayerNorm buffers have invalid device or capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(in->ordinal),"cudaSetDevice(LayerNorm)"))return e;layernorm_bf16_kernel<<<rows,256>>>(static_cast<const __nv_bfloat16*>(in->data),static_cast<const float*>(w->data),static_cast<const float*>(b->data),static_cast<__nv_bfloat16*>(out->data),columns,epsilon);
 if(const int e=fail_cuda(cudaGetLastError(),"LayerNorm launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"LayerNorm synchronize"))return e;last_error.clear();return 0;
}

int h3_cuda_split_qkv_interleaved_hd_bf16(void* of,void* oq,void* ok,void* ov,int tokens,int heads,int head_dim){
 auto*f=static_cast<DeviceBuffer*>(of);auto*q=static_cast<DeviceBuffer*>(oq);auto*k=static_cast<DeviceBuffer*>(ok);auto*v=static_cast<DeviceBuffer*>(ov);
 if(!f||!q||!k||!v||tokens<=0||heads<=0||head_dim<=0||head_dim>128){last_error="invalid variable-width interleaved QKV arguments";return -1;}
 const size_t n=static_cast<size_t>(tokens)*heads*head_dim,bytes=n*sizeof(uint16_t);
 if(f->ordinal!=q->ordinal||f->ordinal!=k->ordinal||f->ordinal!=v->ordinal||f->bytes<3*bytes||q->bytes<bytes||k->bytes<bytes||v->bytes<bytes){last_error="variable-width QKV buffers have invalid device or capacity";return -1;}
 if(f->data==q->data||f->data==k->data||f->data==v->data||q->data==k->data||q->data==v->data||k->data==v->data){last_error="variable-width QKV buffers must not alias";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(f->ordinal),"cudaSetDevice"))return e;constexpr int threads=256;
 split_qkv_interleaved_hd_bf16_kernel<<<static_cast<unsigned int>((n+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(f->data),static_cast<__nv_bfloat16*>(q->data),static_cast<__nv_bfloat16*>(k->data),static_cast<__nv_bfloat16*>(v->data),n,heads,head_dim);
 if(const int e=fail_cuda(cudaGetLastError(),"variable-width QKV launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"variable-width QKV synchronize"))return e;last_error.clear();return 0;
}
int h3_cuda_rope_tables_bf16(void* oi,void* oc,void* os,void* oo,int tokens,int heads,int head_dim,int rotary_dim){
 auto*in=static_cast<DeviceBuffer*>(oi);auto*c=static_cast<DeviceBuffer*>(oc);auto*s=static_cast<DeviceBuffer*>(os);auto*out=static_cast<DeviceBuffer*>(oo);
 if(!in||!c||!s||!out||tokens<=0||heads<=0||head_dim<=0||rotary_dim<=0||rotary_dim>head_dim||(rotary_dim&1)){last_error="invalid table RoPE arguments";return -1;}
 const size_t elements=static_cast<size_t>(tokens)*heads*head_dim,bytes=elements*sizeof(uint16_t),table_bytes=static_cast<size_t>(tokens)*rotary_dim*sizeof(float);
 if(in->ordinal!=c->ordinal||in->ordinal!=s->ordinal||in->ordinal!=out->ordinal||in->bytes<bytes||out->bytes<bytes||c->bytes<table_bytes||s->bytes<table_bytes||in->data==out->data){last_error="table RoPE buffers have invalid device, capacity or aliasing";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(in->ordinal),"cudaSetDevice(RoPE tables)"))return e;constexpr int threads=256;
 rope_tables_bf16_kernel<<<static_cast<unsigned int>((elements+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(in->data),static_cast<const float*>(c->data),static_cast<const float*>(s->data),static_cast<__nv_bfloat16*>(out->data),elements,heads,head_dim,rotary_dim);
 if(const int e=fail_cuda(cudaGetLastError(),"table RoPE launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"table RoPE synchronize"))return e;last_error.clear();return 0;
}
int h3_cuda_attention_tiled_hd64_bf16(void* oq,void* ok,void* ov,void* om,void* oo,int tokens,int heads,float scale){
 auto*q=static_cast<DeviceBuffer*>(oq);auto*k=static_cast<DeviceBuffer*>(ok);auto*v=static_cast<DeviceBuffer*>(ov);auto*m=static_cast<DeviceBuffer*>(om);auto*out=static_cast<DeviceBuffer*>(oo);
 if(!q||!k||!v||!out||tokens<=0||heads<=0||!std::isfinite(scale)||scale<=0.0f){last_error="invalid head-dim-64 attention arguments";return -1;}
 const size_t bytes=static_cast<size_t>(tokens)*heads*64*sizeof(uint16_t),mask_bytes=static_cast<size_t>(tokens)*tokens*sizeof(float);
 if(q->ordinal!=k->ordinal||q->ordinal!=v->ordinal||q->ordinal!=out->ordinal||(m&&m->ordinal!=q->ordinal)||q->bytes<bytes||k->bytes<bytes||v->bytes<bytes||out->bytes<bytes||(m&&m->bytes<mask_bytes)){last_error="head-dim-64 attention buffers have invalid device or capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(q->ordinal),"cudaSetDevice(attention64)"))return e;
 attention_tiled_hd64_bf16_kernel<<<static_cast<unsigned int>(tokens*heads),64>>>(static_cast<const __nv_bfloat16*>(q->data),static_cast<const __nv_bfloat16*>(k->data),static_cast<const __nv_bfloat16*>(v->data),m?static_cast<const float*>(m->data):nullptr,static_cast<__nv_bfloat16*>(out->data),tokens,heads,scale);
 if(const int e=fail_cuda(cudaGetLastError(),"head-dim-64 attention launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"head-dim-64 attention synchronize"))return e;last_error.clear();return 0;
}
int h3_cuda_scaled_residual_bf16(void* orr,void* ou,void* os,void* oo,int tokens,int hidden){
 auto*r=static_cast<DeviceBuffer*>(orr);auto*u=static_cast<DeviceBuffer*>(ou);auto*s=static_cast<DeviceBuffer*>(os);auto*out=static_cast<DeviceBuffer*>(oo);
 if(!r||!u||!s||!out||tokens<=0||hidden<=0){last_error="invalid scaled residual arguments";return -1;}
 const size_t elements=static_cast<size_t>(tokens)*hidden,bytes=elements*sizeof(uint16_t);
 if(r->ordinal!=u->ordinal||r->ordinal!=s->ordinal||r->ordinal!=out->ordinal||r->bytes<bytes||u->bytes<bytes||s->bytes<static_cast<size_t>(hidden)*sizeof(float)||out->bytes<bytes){last_error="scaled residual buffers have invalid device or capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(r->ordinal),"cudaSetDevice(scaled residual)"))return e;constexpr int threads=256;
 scaled_residual_bf16_kernel<<<static_cast<unsigned int>((elements+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(r->data),static_cast<const __nv_bfloat16*>(u->data),static_cast<const float*>(s->data),static_cast<__nv_bfloat16*>(out->data),elements,hidden);
 if(const int e=fail_cuda(cudaGetLastError(),"scaled residual launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"scaled residual synchronize"))return e;last_error.clear();return 0;
}

int h3_cuda_split_qkv_interleaved_bf16(void* of,void* oq,void* ok,void* ov,int tokens,int heads){
 auto*f=static_cast<DeviceBuffer*>(of);auto*q=static_cast<DeviceBuffer*>(oq);auto*k=static_cast<DeviceBuffer*>(ok);auto*v=static_cast<DeviceBuffer*>(ov);
 if(!f||!q||!k||!v||tokens<=0||heads<=0||heads>56){last_error="invalid interleaved QKV arguments";return -1;}
 const size_t n=static_cast<size_t>(tokens)*heads*128,bytes=n*sizeof(uint16_t);
 if(f->ordinal!=q->ordinal||f->ordinal!=k->ordinal||f->ordinal!=v->ordinal||f->bytes<3*bytes||q->bytes<bytes||k->bytes<bytes||v->bytes<bytes){last_error="interleaved QKV buffers have invalid device or capacity";return -1;}
 if(f->data==q->data||f->data==k->data||f->data==v->data||q->data==k->data||q->data==v->data||k->data==v->data){last_error="interleaved QKV buffers must not alias";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(f->ordinal),"cudaSetDevice"))return e;constexpr int threads=256;const int blocks=static_cast<int>((n+threads-1)/threads);
 split_qkv_interleaved_bf16_kernel<<<blocks,threads>>>(static_cast<const __nv_bfloat16*>(f->data),static_cast<__nv_bfloat16*>(q->data),static_cast<__nv_bfloat16*>(k->data),static_cast<__nv_bfloat16*>(v->data),n,heads);
 if(const int e=fail_cuda(cudaGetLastError(),"QKV split launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"QKV split synchronize"))return e;last_error.clear();return 0;
}
int h3_cuda_split_qkv_stacked_bf16(void* of,void* oq,void* ok,void* ov,int tokens,int heads){auto*f=static_cast<DeviceBuffer*>(of);auto*q=static_cast<DeviceBuffer*>(oq);auto*k=static_cast<DeviceBuffer*>(ok);auto*v=static_cast<DeviceBuffer*>(ov);if(!f||!q||!k||!v||tokens<=0||heads<=0||heads>256){last_error="invalid stacked QKV split arguments";return -1;}const size_t one=static_cast<size_t>(tokens)*heads*128*sizeof(uint16_t);if(f->ordinal!=q->ordinal||f->ordinal!=k->ordinal||f->ordinal!=v->ordinal||f->bytes<one*3||q->bytes<one||k->bytes<one||v->bytes<one){last_error="stacked QKV buffers have mismatched devices or insufficient capacity";return -1;}if(const int e=fail_cuda(cudaSetDevice(f->ordinal),"cudaSetDevice"))return e;constexpr int threads=256;split_qkv_stacked_bf16_kernel<<<static_cast<unsigned int>((static_cast<size_t>(tokens)*heads*128+threads-1)/threads),threads>>>(static_cast<const __nv_bfloat16*>(f->data),static_cast<__nv_bfloat16*>(q->data),static_cast<__nv_bfloat16*>(k->data),static_cast<__nv_bfloat16*>(v->data),static_cast<size_t>(tokens)*heads*128,heads);if(const int e=fail_cuda(cudaGetLastError(),"stacked QKV split launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"stacked QKV split synchronize"))return e;last_error.clear();return 0;}

int h3_cuda_residual_add_bf16(void* oa,void* ob,void* oo,int elements){
 auto*a=static_cast<DeviceBuffer*>(oa);auto*b=static_cast<DeviceBuffer*>(ob);auto*o=static_cast<DeviceBuffer*>(oo);
 if(!a||!b||!o||elements<=0){last_error="invalid residual-add arguments";return -1;}const size_t bytes=static_cast<size_t>(elements)*sizeof(uint16_t);
 if(a->ordinal!=b->ordinal||a->ordinal!=o->ordinal||a->bytes<bytes||b->bytes<bytes||o->bytes<bytes||o->data==a->data||o->data==b->data){last_error="residual-add buffers have invalid device, capacity or aliasing";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(a->ordinal),"cudaSetDevice"))return e;constexpr int threads=256;const int blocks=(elements+threads-1)/threads;
 residual_add_bf16_kernel<<<blocks,threads>>>(static_cast<const __nv_bfloat16*>(a->data),static_cast<const __nv_bfloat16*>(b->data),static_cast<__nv_bfloat16*>(o->data),static_cast<size_t>(elements));
 if(const int e=fail_cuda(cudaGetLastError(),"residual-add launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"residual-add synchronize"))return e;last_error.clear();return 0;
}

int h3_cuda_linear_convrot_bf16(void* opaque_input, void* opaque_weight, void* opaque_scale, void* opaque_output,
    int rows, int in_features, int out_features, int group_size) {
    auto* input = static_cast<DeviceBuffer*>(opaque_input); auto* weight = static_cast<DeviceBuffer*>(opaque_weight);
    auto* scale = static_cast<DeviceBuffer*>(opaque_scale); auto* output = static_cast<DeviceBuffer*>(opaque_output);
    if (!input || !weight || !scale || !output || rows <= 0 || in_features <= 0 || out_features <= 0 ||
        (group_size != 16 && group_size != 64 && group_size != 256) || in_features % group_size || in_features % 64) {
        last_error = "invalid ConvRot INT8 linear arguments or dimensions"; return -1;
    }
    const size_t input_bytes = static_cast<size_t>(rows) * in_features * sizeof(uint16_t);
    const size_t weight_bytes = static_cast<size_t>(out_features) * in_features;
    const size_t scale_bytes = static_cast<size_t>(out_features) * sizeof(float);
    const size_t output_bytes = static_cast<size_t>(rows) * out_features * sizeof(uint16_t);
    if (input->ordinal != weight->ordinal || input->ordinal != scale->ordinal || input->ordinal != output->ordinal ||
        input->bytes < input_bytes || weight->bytes < weight_bytes || scale->bytes < scale_bytes || output->bytes < output_bytes) {
        last_error = "ConvRot INT8 buffers have mismatched devices or insufficient capacity"; return -1;
    }
    const int ordinal = input->ordinal;
    if (const int error = fail_cuda(cudaSetDevice(ordinal), "cudaSetDevice")) return error;
    DeviceBuffer rotated{};
    auto cleanup = [&]() { if (rotated.data) cudaFree(rotated.data); };
    if (const int error = fail_cuda(cudaMalloc(&rotated.data, input_bytes), "ConvRot rotated activation allocation")) { cleanup(); return error; }
    convrot_rotate_bf16_kernel<<<dim3(in_features / group_size, rows), group_size>>>(
        static_cast<const __nv_bfloat16*>(input->data), static_cast<__nv_bfloat16*>(rotated.data), rows, in_features, group_size);
    if (const int error = fail_cuda(cudaGetLastError(), "ConvRot rotation launch")) { cleanup(); return error; }
    convrot_int8_gemm_bf16_kernel<<<dim3((out_features + 15) / 16, (rows + 15) / 16), 32>>>(
        static_cast<const __nv_bfloat16*>(rotated.data), static_cast<const int8_t*>(weight->data),
        static_cast<const float*>(scale->data), static_cast<__nv_bfloat16*>(output->data),
        rows, in_features, out_features);
    if (const int error = fail_cuda(cudaGetLastError(), "ConvRot INT8 GEMM launch")) { cleanup(); return error; }
    const int sync_error = fail_cuda(cudaDeviceSynchronize(), "ConvRot INT8 GEMM synchronize");
    cleanup(); if (sync_error) return sync_error; last_error.clear(); return 0;
}

int h3_cuda_conv1d_f32(void* oi,void* ow,void* ob,void* oo,int batch,int in_channels,int out_channels,int input_length,int kernel_size,int stride,int padding,int dilation) {
 auto* input=static_cast<DeviceBuffer*>(oi);auto* weight=static_cast<DeviceBuffer*>(ow);auto* bias=static_cast<DeviceBuffer*>(ob);auto* output=static_cast<DeviceBuffer*>(oo);
 if(!input||!weight||!output||batch<=0||in_channels<=0||out_channels<=0||input_length<=0||kernel_size<=0||stride<=0||padding<0||dilation<=0){last_error="invalid FP32 Conv1d arguments";return -1;}
 const int effective=dilation*(kernel_size-1)+1,out_length=(input_length+2*padding-effective)/stride+1;
 if(out_length<=0){last_error="FP32 Conv1d output length is not positive";return -1;}
 const size_t positions=static_cast<size_t>(batch)*out_length,reduction=static_cast<size_t>(in_channels)*kernel_size;
 const size_t ie=static_cast<size_t>(batch)*in_channels*input_length,we=static_cast<size_t>(out_channels)*reduction,oe=static_cast<size_t>(batch)*out_channels*out_length;
 if(positions>INT_MAX||reduction>INT_MAX||input->ordinal!=weight->ordinal||input->ordinal!=output->ordinal||(bias&&bias->ordinal!=input->ordinal)||input->bytes<ie*4||weight->bytes<we*4||output->bytes<oe*4||(bias&&bias->bytes<static_cast<size_t>(out_channels)*4)){last_error="FP32 Conv1d buffers have mismatched devices or insufficient capacity";return -1;}
 if(input->data==output->data||weight->data==output->data||(bias&&bias->data==output->data)){last_error="FP32 Conv1d output must not alias input, weight or bias";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(input->ordinal),"cudaSetDevice(Conv1d)"))return e;
 float* columns=nullptr;cublasHandle_t handle=nullptr;int result=fail_cuda(cudaMalloc(reinterpret_cast<void**>(&columns),reduction*positions*4),"cudaMalloc(Conv1d im2col)");
 if(result==0)result=fail_cublas(cublasCreate(&handle),"cublasCreate(Conv1d)");
 if(result==0){constexpr int t=256;const size_t count=reduction*positions;h3_conv1d_im2col_f32<<<static_cast<unsigned int>((count+t-1)/t),t>>>(static_cast<const float*>(input->data),columns,batch,in_channels,input_length,out_length,kernel_size,stride,padding,dilation);result=fail_cuda(cudaGetLastError(),"Conv1d im2col launch");}
 if(result==0){const float a=1.0f,b=0.0f;result=fail_cublas(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,out_channels,static_cast<int>(positions),static_cast<int>(reduction),&a,static_cast<const float*>(weight->data),static_cast<int>(reduction),columns,static_cast<int>(reduction),&b,static_cast<float*>(output->data),out_channels),"cublasSgemm(Conv1d)");}
 if(result==0&&bias){constexpr int t=256;h3_add_bias_channel_major_f32<<<static_cast<unsigned int>((oe+t-1)/t),t>>>(static_cast<float*>(output->data),static_cast<const float*>(bias->data),oe,out_length,out_channels);result=fail_cuda(cudaGetLastError(),"Conv1d bias launch");}
 if(result==0)result=fail_cuda(cudaDeviceSynchronize(),"Conv1d synchronize");
 if(handle){const int e=fail_cublas(cublasDestroy(handle),"cublasDestroy(Conv1d)");if(result==0)result=e;}
 if(columns){const int e=fail_cuda(cudaFree(columns),"cudaFree(Conv1d im2col)");if(result==0)result=e;}
 if(result==0)last_error.clear();return result;
}
int h3_cuda_conv_transpose1d_f32(void* oi,void* ow,void* ob,void* oo,int batch,int in_channels,int out_channels,int input_length,int kernel_size,int stride,int padding,int dilation,int output_padding) {
 auto* input=static_cast<DeviceBuffer*>(oi);auto* weight=static_cast<DeviceBuffer*>(ow);auto* bias=static_cast<DeviceBuffer*>(ob);auto* output=static_cast<DeviceBuffer*>(oo);
 if(!input||!weight||!output||batch<=0||in_channels<=0||out_channels<=0||input_length<=0||kernel_size<=0||stride<=0||padding<0||dilation<=0||output_padding<0||output_padding>=stride){last_error="invalid FP32 ConvTranspose1d arguments";return -1;}
 const int output_length=(input_length-1)*stride-2*padding+dilation*(kernel_size-1)+output_padding+1;
 if(output_length<=0){last_error="FP32 ConvTranspose1d output length is not positive";return -1;}
 const size_t positions=static_cast<size_t>(batch)*input_length,reduction=static_cast<size_t>(out_channels)*kernel_size;
 const size_t ie=static_cast<size_t>(batch)*in_channels*input_length,we=static_cast<size_t>(in_channels)*reduction,oe=static_cast<size_t>(batch)*out_channels*output_length;
 if(positions>INT_MAX||reduction>INT_MAX||input->ordinal!=weight->ordinal||input->ordinal!=output->ordinal||(bias&&bias->ordinal!=input->ordinal)||input->bytes<ie*4||weight->bytes<we*4||output->bytes<oe*4||(bias&&bias->bytes<static_cast<size_t>(out_channels)*4)){last_error="FP32 ConvTranspose1d buffers have mismatched devices or insufficient capacity";return -1;}
 if(input->data==output->data||weight->data==output->data||(bias&&bias->data==output->data)){last_error="FP32 ConvTranspose1d output must not alias input, weight or bias";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(input->ordinal),"cudaSetDevice(ConvTranspose1d)"))return e;
 float* columns=nullptr;cublasHandle_t handle=nullptr;int result=fail_cuda(cudaMalloc(reinterpret_cast<void**>(&columns),reduction*positions*4),"cudaMalloc(ConvTranspose1d columns)");
 if(result==0)result=fail_cublas(cublasCreate(&handle),"cublasCreate(ConvTranspose1d)");
 if(result==0){const float a=1.0f,b=0.0f;result=fail_cublas(cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,static_cast<int>(reduction),static_cast<int>(positions),in_channels,&a,static_cast<const float*>(weight->data),static_cast<int>(reduction),static_cast<const float*>(input->data),in_channels,&b,columns,static_cast<int>(reduction)),"cublasSgemm(ConvTranspose1d)");}
 if(result==0){constexpr int t=256;h3_zero_f32<<<static_cast<unsigned int>((oe+t-1)/t),t>>>(static_cast<float*>(output->data),oe);result=fail_cuda(cudaGetLastError(),"ConvTranspose1d output clear");}
 if(result==0){constexpr int t=256;const size_t count=reduction*positions;h3_conv_transpose_scatter_f32<<<static_cast<unsigned int>((count+t-1)/t),t>>>(columns,static_cast<float*>(output->data),batch,out_channels,input_length,output_length,kernel_size,stride,padding,dilation);result=fail_cuda(cudaGetLastError(),"ConvTranspose1d scatter launch");}
 if(result==0&&bias){constexpr int t=256;h3_add_bias_channel_major_f32<<<static_cast<unsigned int>((oe+t-1)/t),t>>>(static_cast<float*>(output->data),static_cast<const float*>(bias->data),oe,output_length,out_channels);result=fail_cuda(cudaGetLastError(),"ConvTranspose1d bias launch");}
 if(result==0)result=fail_cuda(cudaDeviceSynchronize(),"ConvTranspose1d synchronize");
 if(handle){const int e=fail_cublas(cublasDestroy(handle),"cublasDestroy(ConvTranspose1d)");if(result==0)result=e;}
 if(columns){const int e=fail_cuda(cudaFree(columns),"cudaFree(ConvTranspose1d columns)");if(result==0)result=e;}
 if(result==0)last_error.clear();return result;
}


int h3_cuda_aliasfree_snake_beta_f32(void* oi,void* oa,void* ob,void* of,void* oo,int batch,int channels,int length) {
 auto* input=static_cast<DeviceBuffer*>(oi);auto* alpha=static_cast<DeviceBuffer*>(oa);auto* beta=static_cast<DeviceBuffer*>(ob);auto* filter=static_cast<DeviceBuffer*>(of);auto* output=static_cast<DeviceBuffer*>(oo);
 if(!input||!alpha||!beta||!filter||!output||batch<=0||channels<=0||length<=0){last_error="invalid alias-free SnakeBeta arguments";return -1;}
 const size_t elements=static_cast<size_t>(batch)*channels*length,up_elements=elements*2;
 if(input->ordinal!=alpha->ordinal||input->ordinal!=beta->ordinal||input->ordinal!=filter->ordinal||input->ordinal!=output->ordinal||
 input->bytes<elements*4||alpha->bytes<static_cast<size_t>(channels)*4||beta->bytes<static_cast<size_t>(channels)*4||filter->bytes<12*4||output->bytes<elements*4||
 input->data==output->data){last_error="alias-free SnakeBeta buffers have mismatched devices, aliasing or insufficient capacity";return -1;}
 if(const int e=fail_cuda(cudaSetDevice(input->ordinal),"cudaSetDevice(alias-free SnakeBeta)"))return e;
 float* up=nullptr;int result=fail_cuda(cudaMalloc(reinterpret_cast<void**>(&up),up_elements*4),"cudaMalloc(alias-free SnakeBeta upsample)");
 if(result==0){constexpr int t=256;h3_aa_upsample_f32<<<static_cast<unsigned int>((up_elements+t-1)/t),t>>>(static_cast<const float*>(input->data),static_cast<const float*>(filter->data),up,batch,channels,length);result=fail_cuda(cudaGetLastError(),"alias-free upsample launch");}
 if(result==0){constexpr int t=256;h3_snake_beta_f32<<<static_cast<unsigned int>((up_elements+t-1)/t),t>>>(up,static_cast<const float*>(alpha->data),static_cast<const float*>(beta->data),up_elements,channels,length*2);result=fail_cuda(cudaGetLastError(),"SnakeBeta activation launch");}
 if(result==0){constexpr int t=256;h3_aa_downsample_f32<<<static_cast<unsigned int>((elements+t-1)/t),t>>>(up,static_cast<const float*>(filter->data),static_cast<float*>(output->data),batch,channels,length);result=fail_cuda(cudaGetLastError(),"alias-free downsample launch");}
 if(result==0)result=fail_cuda(cudaDeviceSynchronize(),"alias-free SnakeBeta synchronize");
 if(up){const int e=fail_cuda(cudaFree(up),"cudaFree(alias-free SnakeBeta)");if(result==0)result=e;}
 if(result==0)last_error.clear();return result;
}


int h3_cuda_add_scaled_f32(void* oa,void* ob,void* oo,size_t elements,float scale){auto*a=static_cast<DeviceBuffer*>(oa);auto*b=static_cast<DeviceBuffer*>(ob);auto*out=static_cast<DeviceBuffer*>(oo);if(!a||!b||!out||elements==0||!std::isfinite(scale)){last_error="invalid FP32 scaled-add arguments";return -1;}const size_t bytes=elements*sizeof(float);if(a->ordinal!=b->ordinal||a->ordinal!=out->ordinal||a->bytes<bytes||b->bytes<bytes||out->bytes<bytes){last_error="FP32 scaled-add buffers have mismatched devices or insufficient capacity";return -1;}if(const int e=fail_cuda(cudaSetDevice(a->ordinal),"cudaSetDevice(FP32 scaled add)"))return e;constexpr int t=256;h3_add_scaled_f32_kernel<<<static_cast<unsigned int>((elements+t-1)/t),t>>>(static_cast<const float*>(a->data),static_cast<const float*>(b->data),static_cast<float*>(out->data),elements,scale);if(const int e=fail_cuda(cudaGetLastError(),"FP32 scaled-add launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"FP32 scaled-add synchronize"))return e;last_error.clear();return 0;}
int h3_cuda_scale_f32(void* oo,size_t elements,float scale){auto*out=static_cast<DeviceBuffer*>(oo);if(!out||elements==0||!std::isfinite(scale)||out->bytes<elements*sizeof(float)){last_error="invalid FP32 scale arguments";return -1;}if(const int e=fail_cuda(cudaSetDevice(out->ordinal),"cudaSetDevice(FP32 scale)"))return e;constexpr int t=256;h3_scale_f32_kernel<<<static_cast<unsigned int>((elements+t-1)/t),t>>>(static_cast<float*>(out->data),elements,scale);if(const int e=fail_cuda(cudaGetLastError(),"FP32 scale launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"FP32 scale synchronize"))return e;last_error.clear();return 0;}
int h3_cuda_clamp_f32(void* oo,size_t elements,float minimum,float maximum){auto*out=static_cast<DeviceBuffer*>(oo);if(!out||elements==0||!std::isfinite(minimum)||!std::isfinite(maximum)||minimum>maximum||out->bytes<elements*sizeof(float)){last_error="invalid FP32 clamp arguments";return -1;}if(const int e=fail_cuda(cudaSetDevice(out->ordinal),"cudaSetDevice(FP32 clamp)"))return e;constexpr int t=256;h3_clamp_f32_kernel<<<static_cast<unsigned int>((elements+t-1)/t),t>>>(static_cast<float*>(out->data),elements,minimum,maximum);if(const int e=fail_cuda(cudaGetLastError(),"FP32 clamp launch"))return e;if(const int e=fail_cuda(cudaDeviceSynchronize(),"FP32 clamp synchronize"))return e;last_error.clear();return 0;}

}

