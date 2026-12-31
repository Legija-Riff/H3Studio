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
    checked.push(table_name.to_owned());

    // Every DiT block has its own compressed six-way AdaLN projection. The
    // final output layer has a separate two-way projection below.
    let block_adaln_width = 6 * hidden;
    for layer in 0..config.num_layers {
        let base = format!("blocks.{layer}.adaln_proj.linear");
        checked.push(require(
            checkpoint,
            &format!("{base}.weight"),
            "F32",
            &[block_adaln_width, rank],
        )?);
        checked.push(require(
            checkpoint,
            &format!("{base}.bias"),
            "F32",
            &[block_adaln_width],
        )?);
    }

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
    use serde_json::{json, Map, Value};
    use std::{fs::File, io::Write, path::PathBuf};

    fn config() -> H3TransformerConfig {
        H3TransformerConfig {
            hidden_size: 8, num_layers: 1, num_attention_heads: 1, attention_head_dim: 128,
            ffn_dim: 16, num_refiner_layers: 2, in_channels: 24, audio_in_channels: 32,
            patch_size: [1, 2, 2], text_dim: 5120, freq_dim: 256,
            time_embed_hidden_dim: 8, time_embed_dim: 8, rope_freq_dim: 16,
            rope_theta: 10000.0, norm_eps: 1e-5, qk_norm_eps: 1e-5, final_norm_eps: 1e-5,
        }
    }

    fn add_tensor(header: &mut Map<String, Value>, payload: &mut Vec<u8>, name: String, dtype: &str, shape: Vec<u64>) {
        let bytes_per_element = if dtype == "F32" { 4usize } else { 2usize };
        let elements = shape.iter().map(|value| *value as usize).product::<usize>();
        let start = payload.len();
        payload.resize(start + elements * bytes_per_element, 0);
        header.insert(name, json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}));
    }

    fn fixture(path: &PathBuf, wrong_condition_dtype: bool) {
        let cfg = config();
        let h = cfg.hidden_size as u64;
        let inner = (cfg.num_attention_heads * cfg.attention_head_dim) as u64;
        let ffn = cfg.ffn_dim as u64;
        let video = (cfg.in_channels * 4) as u64;
        let audio = cfg.audio_in_channels as u64;
        let mut header = Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape) in [
            ("video_patch_proj.weight", "F32", vec![h, video]),
            ("video_patch_proj.bias", "F32", vec![h]),
            ("audio_patch_proj.weight", "F32", vec![h, audio]),
            ("audio_patch_proj.bias", "F32", vec![h]),
            ("condition_proj.weight", if wrong_condition_dtype { "F32" } else { "BF16" }, vec![h, cfg.text_dim as u64]),
            ("condition_proj.bias", "BF16", vec![h]),
        ] {
            add_tensor(&mut header, &mut payload, name.to_owned(), dtype, shape);
        }
        for layer in 0..2 {
            let base = format!("token_refiner.blocks.{layer}");
            for (suffix, shape) in [
                ("norm1.weight", vec![h]),
                ("attn.qkv_proj.weight", vec![3 * inner, h]),
                ("attn.q_norm.weight", vec![128]),
                ("attn.k_norm.weight", vec![128]),
                ("attn.out_proj.weight", vec![h, inner]),
                ("norm2.weight", vec![h]),
                ("mlp.fc1.weight", vec![2 * ffn, h]),
                ("mlp.fc2.weight", vec![h, ffn]),
            ] {
                add_tensor(&mut header, &mut payload, format!("{base}.{suffix}"), "BF16", shape);
            }
        }
        add_tensor(&mut header, &mut payload, "token_refiner.final_norm.weight".into(), "BF16", vec![h]);
        add_tensor(&mut header, &mut payload, "final_layer.norm.weight".into(), "BF16", vec![h]);
        add_tensor(&mut header, &mut payload, "final_layer.video_out.weight".into(), "F32", vec![video, h]);
        add_tensor(&mut header, &mut payload, "final_layer.video_out.bias".into(), "F32", vec![video]);
        add_tensor(&mut header, &mut payload, "final_layer.audio_out.weight".into(), "F32", vec![audio, h]);
        add_tensor(&mut header, &mut payload, "final_layer.audio_out.bias".into(), "F32", vec![audio]);
        add_tensor(&mut header, &mut payload, "adaln_t_table".into(), "F32", vec![1025, 8]);
        add_tensor(&mut header, &mut payload, "blocks.0.adaln_proj.linear.weight".into(), "F32", vec![6 * h, 8]);
        add_tensor(&mut header, &mut payload, "blocks.0.adaln_proj.linear.bias".into(), "F32", vec![6 * h]);
        add_tensor(&mut header, &mut payload, "final_layer.adaln_proj.linear.weight".into(), "F32", vec![2 * h, 8]);
        add_tensor(&mut header, &mut payload, "final_layer.adaln_proj.linear.bias".into(), "F32", vec![2 * h]);

        let bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.write_all(&payload).unwrap();
    }

    #[test]
    fn validates_complete_pruned_component_inventory() {
        let path = std::env::temp_dir().join(format!("h3studio_components_{}.safetensors", std::process::id()));
        fixture(&path, false);
        let mapped = MappedSafetensorsSet::open(&path).unwrap();
        let report = validate_pruned_h3_components(&mapped, &config()).unwrap();
        assert!(report.contains("33 tensors checked"));
        assert!(report.contains("rank 8"));
        drop(mapped);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_wrong_projection_dtype() {
        let path = std::env::temp_dir().join(format!("h3studio_components_bad_{}.safetensors", std::process::id()));
        fixture(&path, true);
        let mapped = MappedSafetensorsSet::open(&path).unwrap();
        let error = validate_pruned_h3_components(&mapped, &config()).unwrap_err().to_string();
        assert!(error.contains("condition_proj.weight"));
        assert!(error.contains("expected BF16"));
        drop(mapped);
        std::fs::remove_file(path).unwrap();
    }
}
