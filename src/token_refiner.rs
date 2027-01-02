//! GPU-resident loader for the WanGP MiniMax-H3 token-refiner weights.
//!
//! WanGP defines two pre-norm RefinerBlocks with fused per-head interleaved QKV,
//! per-head Q/K RMSNorm, attention without DiT RoPE/AdaLN, output projection,
//! and a SwiGLU MLP. This module loads and executes that path on native CUDA.

use anyhow::{anyhow, Context, Result};

use crate::{
    model::H3TransformerConfig,
    native_cuda::{DeviceElementType, DeviceTensor, NativeCuda},
    safetensors::MappedSafetensorsSet,
};

pub(crate) struct TokenRefinerLayerWeights {
    pub norm1: DeviceTensor,
    /// Fused QKV projection. The source row order is described by TokenRefinerWeights::qkv_interleaved.
    pub qkv: DeviceTensor,
    pub q_norm: DeviceTensor,
    pub k_norm: DeviceTensor,
    pub out_proj: DeviceTensor,
    pub norm2: DeviceTensor,
    /// WanGP MLP.fc1 row order is [value; gate], as consumed by SwiGLU.
    pub mlp_fc1: DeviceTensor,
    pub mlp_fc2: DeviceTensor,
}

impl TokenRefinerLayerWeights {
    pub fn resident_bytes(&self) -> usize {
        [
            &self.norm1, &self.qkv, &self.q_norm, &self.k_norm,
            &self.out_proj, &self.norm2, &self.mlp_fc1, &self.mlp_fc2,
        ].iter().map(|tensor| tensor.bytes).sum()
    }
}

pub(crate) struct TokenRefinerWeights {
    pub condition_proj: DeviceTensor,
    pub condition_bias: DeviceTensor,
    pub text_size: usize,
    /// TokenRefiner Attention uses its own class default: stacked [all Q; all K; all V].
    pub qkv_interleaved: bool,
    pub layers: Vec<TokenRefinerLayerWeights>,
    pub final_norm: DeviceTensor,
    pub hidden_size: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inner_size: usize,
    pub ffn_size: usize,
    pub epsilon: f32,
    pub qk_epsilon: f32,
    pub final_epsilon: f32,
    pub ordinal: i32,
    pub total_bytes: usize,
}

fn require_bf16(
    checkpoint: &MappedSafetensorsSet,
    name: &str,
    shape: &[u64],
) -> Result<()> {
    let info = checkpoint.tensor_info(name)
        .ok_or_else(|| anyhow!("token-refiner checkpoint is missing '{name}'"))?;
    if info.dtype != "BF16" || info.shape != shape {
        return Err(anyhow!(
            "token-refiner tensor '{name}' is {} {:?}; expected BF16 {:?}",
            info.dtype, info.shape, shape
        ));
    }
    Ok(())
}

/// Validates and uploads all WanGP token-refiner weights as BF16 device tensors.
/// No tensor is silently dequantized or reshaped: the checkpoint layout must match
/// the upstream RefinerBlock/Attention/MLP modules exactly.
pub(crate) fn load_token_refiner_weights(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    config: &H3TransformerConfig,
    ordinal: i32,
) -> Result<TokenRefinerWeights> {
    config.validate_supported().context("validating H3 config for token refiner")?;
    if config.num_refiner_layers != 2 {
        return Err(anyhow!("WanGP H3 token refiner requires exactly two blocks"));
    }
    let hidden = config.hidden_size as u64;
    let heads = config.num_attention_heads as u64;
    let head_dim = config.attention_head_dim as u64;
    let inner = heads.checked_mul(head_dim).ok_or_else(|| anyhow!("token-refiner attention width overflow"))?;
    let ffn = config.ffn_dim as u64;

    let condition_weight_name = "condition_proj.weight";
    let condition_bias_name = "condition_proj.bias";
    require_bf16(checkpoint, condition_weight_name, &[hidden, config.text_dim as u64])?;
    require_bf16(checkpoint, condition_bias_name, &[hidden])?;
    let condition_proj = cuda.upload_bf16_tensor(checkpoint, condition_weight_name, ordinal)
        .context("uploading H3 text condition projection weight")?;
    let condition_bias = cuda.upload_bf16_tensor(checkpoint, condition_bias_name, ordinal)
        .context("uploading H3 text condition projection bias")?;
    let mut total_bytes = condition_proj.bytes.checked_add(condition_bias.bytes)
        .ok_or_else(|| anyhow!("condition projection resident byte count overflow"))?;

    let mut layers = Vec::with_capacity(config.num_refiner_layers);
    for layer in 0..config.num_refiner_layers {
        let base = format!("token_refiner.blocks.{layer}");
        let specs = [
            (format!("{base}.norm1.weight"), vec![hidden]),
            (format!("{base}.attn.qkv_proj.weight"), vec![3 * inner, hidden]),
            (format!("{base}.attn.q_norm.weight"), vec![head_dim]),
            (format!("{base}.attn.k_norm.weight"), vec![head_dim]),
            (format!("{base}.attn.out_proj.weight"), vec![hidden, inner]),
            (format!("{base}.norm2.weight"), vec![hidden]),
            (format!("{base}.mlp.fc1.weight"), vec![2 * ffn, hidden]),
            (format!("{base}.mlp.fc2.weight"), vec![hidden, ffn]),
        ];
        for (name, shape) in &specs {
            require_bf16(checkpoint, name, shape)
                .with_context(|| format!("validating token-refiner block {layer}"))?;
        }
        let mut upload = |index: usize| -> Result<DeviceTensor> {
            cuda.upload_bf16_tensor(checkpoint, &specs[index].0, ordinal)
                .with_context(|| format!("uploading token-refiner block {layer} tensor '{}'", specs[index].0))
        };
        let weights = TokenRefinerLayerWeights {
            norm1: upload(0)?,
            qkv: upload(1)?,
            q_norm: upload(2)?,
            k_norm: upload(3)?,
            out_proj: upload(4)?,
            norm2: upload(5)?,
            mlp_fc1: upload(6)?,
            mlp_fc2: upload(7)?,
        };
        total_bytes = total_bytes.checked_add(weights.resident_bytes())
            .ok_or_else(|| anyhow!("token-refiner resident byte count overflow"))?;
        layers.push(weights);
    }

    let final_name = "token_refiner.final_norm.weight";
    require_bf16(checkpoint, final_name, &[hidden])?;
    let final_norm = cuda.upload_bf16_tensor(checkpoint, final_name, ordinal)
        .context("uploading token-refiner final RMSNorm weight")?;
    total_bytes = total_bytes.checked_add(final_norm.bytes)
        .ok_or_else(|| anyhow!("token-refiner resident byte count overflow"))?;

    Ok(TokenRefinerWeights {
        condition_proj,
        condition_bias,
        text_size: config.text_dim,
        layers,
        qkv_interleaved: false,
        final_norm,
        hidden_size: config.hidden_size,
        heads: config.num_attention_heads,
        head_dim: config.attention_head_dim,
        inner_size: usize::try_from(inner).context("token-refiner attention width exceeds addressable range")?,
        ffn_size: config.ffn_dim,
        epsilon: config.norm_eps,
        qk_epsilon: config.qk_norm_eps,
        final_epsilon: config.final_norm_eps,
        ordinal,
        total_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h3_refiner_projection_dimensions_match_wangp_architecture() {
        let config = H3TransformerConfig {
            hidden_size: 5376,
            num_layers: 50,
            num_attention_heads: 56,
            attention_head_dim: 128,
            ffn_dim: 14336,
            num_refiner_layers: 2,
            in_channels: 24,
            audio_in_channels: 32,
            patch_size: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_embed_hidden_dim: 5376,
            time_embed_dim: 2688,
            rope_freq_dim: 16,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        };
        assert!(config.validate_supported().is_ok());
        let inner = config.num_attention_heads * config.attention_head_dim;
        assert_eq!(inner, 7168);
        assert_eq!(3 * inner, 21504);
        assert_eq!(2 * config.ffn_dim, 28672);
    }

    #[test]
    fn rejects_refiner_tensor_dtype_or_shape_mismatch() {
        use serde_json::{json, Map, Value};
        use std::{fs::File, io::Write};

        let path = std::env::temp_dir().join(format!("h3studio_refiner_bad_{}.safetensors", std::process::id()));
        let mut header = Map::new();
        header.insert("token_refiner.blocks.0.norm1.weight".to_owned(),
            json!({"dtype":"F32","shape":[4],"data_offsets":[0,16]}));
        let encoded = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = File::create(&path).unwrap();
        file.write_all(&(encoded.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&encoded).unwrap();
        file.write_all(&[0u8; 16]).unwrap();
        let mapped = MappedSafetensorsSet::open(&path).unwrap();
        let error = require_bf16(&mapped, "token_refiner.blocks.0.norm1.weight", &[4]).unwrap_err();
        assert!(error.to_string().contains("expected BF16"));
        drop(mapped);
        std::fs::remove_file(path).unwrap();
    }
}


pub(crate) fn run_token_refiner(cuda:&NativeCuda,weights:&TokenRefinerWeights,input:&DeviceTensor,tokens:usize)->Result<DeviceTensor>{
 if tokens==0||tokens>i32::MAX as usize{return Err(anyhow!("invalid token-refiner sequence length"));}
 
 let h=weights.hidden_size;let heads=weights.heads;let d=weights.head_dim;let inner=weights.inner_size;let ffn=weights.ffn_size;
 if d!=128||inner!=heads*d||input.element_type!=DeviceElementType::Bf16||input.shape!=vec![tokens as u64,h as u64]||input.ordinal!=weights.ordinal{return Err(anyhow!("token-refiner input shape, dtype or device mismatch"));}
 let alloc=|shape:Vec<u64>,label:&str|cuda.allocate_device_tensor(shape,2,weights.ordinal,label);
 let mut hidden_owned:Option<DeviceTensor>=None;
 for block in &weights.layers{
  let hidden=hidden_owned.as_ref().unwrap_or(input);
  let norm=alloc(vec![tokens as u64,h as u64],"refiner norm1")?;cuda.run_rmsnorm_bf16(hidden,&block.norm1,&norm,tokens,h,weights.epsilon)?;
  let fused=alloc(vec![tokens as u64,(3*inner) as u64],"refiner fused QKV")?;cuda.run_linear_bf16(&norm,&block.qkv,&fused,tokens,h,3*inner)?;
  let q=alloc(vec![tokens as u64,inner as u64],"refiner Q")?;let k=alloc(vec![tokens as u64,inner as u64],"refiner K")?;let v=alloc(vec![tokens as u64,inner as u64],"refiner V")?;
  cuda.split_qkv_stacked_bf16(&fused,&q,&k,&v,tokens,heads)?;
  let qn=alloc(vec![tokens as u64,inner as u64],"refiner normalized Q")?;let kn=alloc(vec![tokens as u64,inner as u64],"refiner normalized K")?;
  cuda.run_rmsnorm_bf16(&q,&block.q_norm,&qn,tokens*heads,d,weights.qk_epsilon)?;cuda.run_rmsnorm_bf16(&k,&block.k_norm,&kn,tokens*heads,d,weights.qk_epsilon)?;
  let attended=alloc(vec![tokens as u64,inner as u64],"refiner attention")?;cuda.run_attention_tiled_bf16(&qn,&kn,&v,&attended,tokens,heads)?;
  let projected=alloc(vec![tokens as u64,h as u64],"refiner attention projection")?;cuda.run_linear_bf16(&attended,&block.out_proj,&projected,tokens,inner,h)?;
  let after_attention=alloc(vec![tokens as u64,h as u64],"refiner attention residual")?;cuda.run_residual_add_bf16(hidden,&projected,&after_attention,tokens*h)?;
  let norm2=alloc(vec![tokens as u64,h as u64],"refiner norm2")?;cuda.run_rmsnorm_bf16(&after_attention,&block.norm2,&norm2,tokens,h,weights.epsilon)?;
  let packed=alloc(vec![tokens as u64,(2*ffn) as u64],"refiner MLP packed")?;cuda.run_linear_bf16(&norm2,&block.mlp_fc1,&packed,tokens,h,2*ffn)?;
  let activated=alloc(vec![tokens as u64,ffn as u64],"refiner MLP SwiGLU")?;cuda.run_swiglu_bf16(&packed,&activated,tokens,ffn)?;
  let mlp=alloc(vec![tokens as u64,h as u64],"refiner MLP projection")?;cuda.run_linear_bf16(&activated,&block.mlp_fc2,&mlp,tokens,ffn,h)?;
  let next=alloc(vec![tokens as u64,h as u64],"refiner MLP residual")?;cuda.run_residual_add_bf16(&after_attention,&mlp,&next,tokens*h)?;
  hidden_owned=Some(next);
 }
 let final_input=hidden_owned.as_ref().unwrap_or(input);let output=alloc(vec![tokens as u64,h as u64],"refiner final norm")?;
 cuda.run_rmsnorm_bf16(final_input,&weights.final_norm,&output,tokens,h,weights.final_epsilon)?;Ok(output)
}

/// Full H3 text-conditioning front end: Qwen3-VL hidden states [tokens,5120]
/// -> condition_proj Linear(5120,5376) with bias -> two-block token refiner.
pub(crate) fn run_h3_text_conditioning(cuda:&NativeCuda,weights:&TokenRefinerWeights,text_states:&DeviceTensor,tokens:usize)->Result<DeviceTensor>{
 if tokens==0||tokens>i32::MAX as usize{return Err(anyhow!("invalid H3 text token count"));}
 if text_states.element_type!=DeviceElementType::Bf16||text_states.ordinal!=weights.ordinal||text_states.shape!=vec![tokens as u64,weights.text_size as u64]{return Err(anyhow!("Qwen3-VL text states must be BF16 [tokens, {}] on GPU {}",weights.text_size,weights.ordinal));}
 let projected=cuda.allocate_device_tensor(vec![tokens as u64,weights.hidden_size as u64],2,weights.ordinal,"H3 condition projection output")?;
 cuda.run_linear_bf16(text_states,&weights.condition_proj,&projected,tokens,weights.text_size,weights.hidden_size)?;
 cuda.run_add_bias_bf16(&projected,&weights.condition_bias,tokens,weights.hidden_size)?;
 run_token_refiner(cuda,weights,&projected,tokens)
}
