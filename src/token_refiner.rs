//! GPU-resident loader for the WanGP MiniMax-H3 token-refiner weights.
//!
//! WanGP defines two pre-norm RefinerBlocks. Each block has a fused, non-interleaved
//! QKV projection, per-head Q/K RMSNorm, output projection, and a SwiGLU MLP.
//! This module only loads and validates the weights; it deliberately does not claim
//! to execute the refiner until the dedicated non-AdaLN CUDA execution path is wired.

use anyhow::{anyhow, Context, Result};

use crate::{
    model::H3TransformerConfig,
    native_cuda::{DeviceTensor, NativeCuda},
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
    /// WanGP model-factory QKV storage mode. For the FL2VA/Ref2VA registry
    /// entries this is interleaved per head: [head0 Q,K,V; head1 Q,K,V; ...].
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

    let mut layers = Vec::with_capacity(config.num_refiner_layers);
    let mut total_bytes = 0usize;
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
        layers,
        qkv_interleaved: true,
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
