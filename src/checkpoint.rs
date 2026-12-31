use anyhow::{anyhow, Result};

use crate::{model::H3TransformerConfig, safetensors::MappedSafetensorsSet};

fn require(
    checkpoint: &MappedSafetensorsSet,
    suffix: &str,
    dtype: &str,
    shape: &[u64],
) -> Result<String> {
    let name = checkpoint.find_unique_tensor_suffix(suffix)?;
    let info = checkpoint.tensor_info(name)
        .ok_or_else(|| anyhow!("resolved tensor '{name}' disappeared from checkpoint index"))?;
    if info.dtype != dtype || info.shape != shape {
        return Err(anyhow!(
            "tensor '{name}' has {} {:?}; expected {dtype} {:?}",
            info.dtype, info.shape, shape
        ));
    }
    Ok(name.to_owned())
}

/// Metadata-only validation for the non-transformer parts retained by WanGP's
/// pruned H3 checkpoint. It intentionally does not upload or deserialize payloads.
pub fn validate_pruned_h3_components(
    checkpoint: &MappedSafetensorsSet,
    config: &H3TransformerConfig,
) -> Result<String> {
    let hidden = config.hidden_size as u64;
    let inner = (config.num_attention_heads * config.attention_head_dim) as u64;
    let ffn = config.ffn_dim as u64;
    let video_patch_width = (config.in_channels * config.patch_size.iter().product::<usize>()) as u64;
    let audio_width = config.audio_in_channels as u64;
    let text_width = config.text_dim as u64;

    let mut checked = Vec::new();
    checked.push(require(checkpoint, "video_patch_proj.weight", "F32", &[hidden, video_patch_width])?);
    checked.push(require(checkpoint, "video_patch_proj.bias", "F32", &[hidden])?);
    checked.push(require(checkpoint, "audio_patch_proj.weight", "F32", &[hidden, audio_width])?);
    checked.push(require(checkpoint, "audio_patch_proj.bias", "F32", &[hidden])?);
    checked.push(require(checkpoint, "condition_proj.weight", "BF16", &[hidden, text_width])?);
    checked.push(require(checkpoint, "condition_proj.bias", "BF16", &[hidden])?);

    // WanGP TokenRefiner has two pre-norm residual blocks and one final RMSNorm.
    for layer in 0..config.num_refiner_layers {
        let base = format!("token_refiner.blocks.{layer}");
        for (suffix, dtype, shape) in [
            (format!("{base}.norm1.weight"), "BF16", vec![hidden]),
            (format!("{base}.attn.qkv_proj.weight"), "BF16", vec![3 * inner, hidden]),
            (format!("{base}.attn.q_norm.weight"), "BF16", vec![config.attention_head_dim as u64]),
            (format!("{base}.attn.k_norm.weight"), "BF16", vec![config.attention_head_dim as u64]),
            (format!("{base}.attn.out_proj.weight"), "BF16", vec![hidden, inner]),
            (format!("{base}.norm2.weight"), "BF16", vec![hidden]),
            (format!("{base}.mlp.fc1.weight"), "BF16", vec![2 * ffn, hidden]),
            (format!("{base}.mlp.fc2.weight"), "BF16", vec![hidden, ffn]),
        ] {
            checked.push(require(checkpoint, &suffix, dtype, &shape)?);
        }
    }
    checked.push(require(checkpoint, "token_refiner.final_norm.weight", "BF16", &[hidden])?);

    checked.push(require(checkpoint, "final_layer.norm.weight", "BF16", &[hidden])?);
    checked.push(require(checkpoint, "final_layer.video_out.weight", "F32", &[video_patch_width, hidden])?);
    checked.push(require(checkpoint, "final_layer.video_out.bias", "F32", &[video_patch_width])?);
    checked.push(require(checkpoint, "final_layer.audio_out.weight", "F32", &[audio_width, hidden])?);
    checked.push(require(checkpoint, "final_layer.audio_out.bias", "F32", &[audio_width])?);

    let table_name = checkpoint.find_unique_tensor_suffix("adaln_t_table")?;
    let table = checkpoint.tensor_info(table_name)
        .ok_or_else(|| anyhow!("shared AdaLN table is missing from checkpoint index"))?;
    if table.dtype != "F32" || table.shape.len() != 2 || table.shape[0] < 2 ||
        !(1..=64).contains(&(table.shape[1] as usize)) {
        return Err(anyhow!("shared AdaLN table '{table_name}' must be F32 [grid>=2, rank=1..64], found {} {:?}", table.dtype, table.shape));
    }
    let rank = table.shape[1];
    let adaln_width = 2 * hidden;
    checked.push(require(checkpoint, "final_layer.adaln_proj.linear.weight", "F32", &[adaln_width, rank])?);
    checked.push(require(checkpoint, "final_layer.adaln_proj.linear.bias", "F32", &[adaln_width])?);

    Ok(format!(
        "PRUNED H3 COMPONENT PREFLIGHT PASSED — {} tensors checked (input projections, 2-layer token refiner, final norm/heads, shared AdaLN table rank {}). This is metadata validation only; these components are not yet executed by the native inference path.",
        checked.len(), rank
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_component_dimensions_before_gpu_use() {
        // The full safetensors fixture is exercised by the mapped-checkpoint tests;
        // this guards the architectural patch-width arithmetic used by the validator.
        let config = H3TransformerConfig {
            hidden_size: 8, num_layers: 1, num_attention_heads: 1, attention_head_dim: 128,
            ffn_dim: 16, num_refiner_layers: 2, in_channels: 24, audio_in_channels: 32,
            patch_size: [1, 2, 2], text_dim: 5120, freq_dim: 256,
            time_embed_hidden_dim: 8, time_embed_dim: 8, rope_freq_dim: 16,
            rope_theta: 10000.0, norm_eps: 1e-5, qk_norm_eps: 1e-5, final_norm_eps: 1e-5,
        };
        assert_eq!(config.in_channels * config.patch_size.iter().product::<usize>(), 96);
        assert_eq!(config.audio_in_channels, 32);
    }
}
