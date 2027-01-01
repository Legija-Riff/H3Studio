use anyhow::{anyhow, Context, Result};

use crate::{
    model::H3TransformerConfig,
    native_cuda::{DeviceTensor, NativeCuda},
    safetensors::MappedSafetensorsSet,
};

fn checked_product(values: &[usize], label: &str) -> Result<usize> {
    values.iter().try_fold(1usize, |n, value| {
        n.checked_mul(*value).ok_or_else(|| anyhow!("{label} size overflow"))
    })
}

fn read_f32_tensor(checkpoint: &MappedSafetensorsSet, name: &str, elements: usize) -> Result<Vec<f32>> {
    let info = checkpoint.tensor_info(name).with_context(|| format!("missing H3 tensor '{name}'"))?;
    if info.dtype != "F32" {
        return Err(anyhow!("H3 tensor '{name}' must be F32, found {}", info.dtype));
    }
    let bytes = checkpoint.tensor_bytes(name)?;
    if bytes.len() != elements.checked_mul(4).ok_or_else(|| anyhow!("tensor byte size overflow"))? {
        return Err(anyhow!("H3 tensor '{name}' has {} bytes; expected {}", bytes.len(), elements * 4));
    }
    Ok(bytes.chunks_exact(4).map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])).collect())
}

fn read_bf16_tensor(checkpoint: &MappedSafetensorsSet, name: &str, elements: usize) -> Result<Vec<u16>> {
    let info = checkpoint.tensor_info(name).with_context(|| format!("missing H3 tensor '{name}'"))?;
    if info.dtype != "BF16" {
        return Err(anyhow!("H3 tensor '{name}' must be BF16, found {}", info.dtype));
    }
    let bytes = checkpoint.tensor_bytes(name)?;
    if bytes.len() != elements.checked_mul(2).ok_or_else(|| anyhow!("tensor byte size overflow"))? {
        return Err(anyhow!("H3 tensor '{name}' has {} bytes; expected {}", bytes.len(), elements * 2));
    }
    Ok(bytes.chunks_exact(2).map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]])).collect())
}

fn run_f32_projection(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    weight_name: &str,
    bias_name: &str,
    input: &[f32],
    rows: usize,
    input_width: usize,
    output_width: usize,
    ordinal: i32,
) -> Result<Vec<f32>> {
    if rows == 0 || input_width == 0 || output_width == 0 ||
        input.len() != checked_product(&[rows, input_width], "projection input")? ||
        input.iter().any(|x| !x.is_finite()) {
        return Err(anyhow!("invalid or non-finite H3 projection input"));
    }
    let weight = cuda.upload_f32_tensor(checkpoint, weight_name, ordinal)?;
    let bias = cuda.upload_f32_tensor(checkpoint, bias_name, ordinal)?;
    let input_gpu = cuda.upload_f32_values(input, vec![rows as u64, input_width as u64], ordinal, "H3 projection input")?;
    let output_gpu = cuda.allocate_device_tensor(vec![rows as u64, output_width as u64], 4, ordinal, "H3 projection output")?;
    cuda.run_linear_f32(&input_gpu, &weight, &bias, &output_gpu, rows, input_width, output_width)?;
    cuda.download_f32_tensor(&output_gpu)
}

fn to_bf16(values: &[f32], label: &str) -> Result<Vec<u16>> {
    values.iter().enumerate().map(|(index, value)| {
        if !value.is_finite() {
            return Err(anyhow!("{label} produced a non-finite value at element {index}"));
        }
        let converted = crate::dtype::f32_to_bf16(*value);
        if !crate::dtype::bf16_to_f32(converted).is_finite() {
            return Err(anyhow!("{label} overflowed BF16 at element {index}"));
        }
        Ok(converted)
    }).collect()
}

/// WanGP-compatible video patch order: [t,h,w,c,patch_t,patch_h,patch_w].
pub fn patchify_video_latents(
    latent: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch: [usize; 3],
) -> Result<Vec<f32>> {
    if channels == 0 || frames == 0 || height == 0 || width == 0 ||
        patch.iter().any(|v| *v == 0) ||
        frames % patch[0] != 0 || height % patch[1] != 0 || width % patch[2] != 0 {
        return Err(anyhow!("video latent dimensions must be nonzero and divisible by the H3 patch size"));
    }
    let expected = checked_product(&[channels, frames, height, width], "video latent")?;
    if latent.len() != expected || latent.iter().any(|x| !x.is_finite()) {
        return Err(anyhow!("video latent payload has an invalid length or non-finite values"));
    }
    let (pt, ph, pw) = (patch[0], patch[1], patch[2]);
    let (grid_t, grid_h, grid_w) = (frames / pt, height / ph, width / pw);
    let patch_width = checked_product(&[channels, pt, ph, pw], "video patch")?;
    let rows = checked_product(&[grid_t, grid_h, grid_w], "video patch rows")?;
    let mut output = Vec::with_capacity(checked_product(&[rows, patch_width], "video patch matrix")?);
    for t in 0..grid_t {
        for h in 0..grid_h {
            for w in 0..grid_w {
                for c in 0..channels {
                    for dt in 0..pt {
                        for dh in 0..ph {
                            for dw in 0..pw {
                                let source = (((c * frames + t * pt + dt) * height + h * ph + dh) * width) + w * pw + dw;
                                output.push(latent[source]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(output)
}

/// Project video latent patches (C,T,H,W) to the transformer's BF16 hidden rows.
pub fn project_video_latents(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    config: &H3TransformerConfig,
    latent: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    ordinal: i32,
) -> Result<Vec<u16>> {
    let patches = patchify_video_latents(latent, config.in_channels, frames, height, width, config.patch_size)?;
    let patch_width = config.in_channels.checked_mul(config.patch_size.iter().product::<usize>())
        .ok_or_else(|| anyhow!("video patch width overflow"))?;
    let rows = patches.len() / patch_width;
    let projected = run_f32_projection(cuda, checkpoint, "video_patch_proj.weight", "video_patch_proj.bias",
        &patches, rows, patch_width, config.hidden_size, ordinal)?;
    to_bf16(&projected, "video patch projection")
}

/// Pack audio latent rows in WanGP order [time, stereo-row, channel], then project them.
pub fn project_audio_latents(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    config: &H3TransformerConfig,
    latent: &[f32],
    audio_steps: usize,
    ordinal: i32,
) -> Result<Vec<u16>> {
    if audio_steps == 0 { return Err(anyhow!("audio latent sequence must not be empty")); }
    let channels = config.audio_in_channels;
    if latent.len() != checked_product(&[channels, audio_steps, 2], "audio latent")? ||
        latent.iter().any(|x| !x.is_finite()) {
        return Err(anyhow!("audio latent must have shape [channels, 2, audio_steps] and finite values"));
    }
    let mut rows = Vec::with_capacity(latent.len());
    for stereo in 0..2 {
        for t in 0..audio_steps {
            for channel in 0..channels {
                rows.push(latent[(channel * 2 + stereo) * audio_steps + t]);
            }
        }
    }
    let row_count = audio_steps * 2;
    let projected = run_f32_projection(cuda, checkpoint, "audio_patch_proj.weight", "audio_patch_proj.bias",
        &rows, row_count, channels, config.hidden_size, ordinal)?;
    to_bf16(&projected, "audio patch projection")
}

fn final_adaln(
    checkpoint: &MappedSafetensorsSet,
    hidden: usize,
    timesteps: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let table_name = checkpoint.find_unique_tensor_suffix("adaln_t_table")?.to_owned();
    let table_info = checkpoint.tensor_info(&table_name).context("H3 AdaLN table disappeared")?;
    if table_info.dtype != "F32" || table_info.shape.len() != 2 {
        return Err(anyhow!("H3 AdaLN table must be a rank-2 FP32 tensor"));
    }
    let grid = table_info.shape[0] as usize;
    let rank = table_info.shape[1] as usize;
    if grid < 2 || rank == 0 || rank > 64 { return Err(anyhow!("H3 AdaLN table has unsupported shape {:?}", table_info.shape)); }
    let table = read_f32_tensor(checkpoint, &table_name, grid * rank)?;
    let weight = read_f32_tensor(checkpoint, "final_layer.adaln_proj.linear.weight", 2 * hidden * rank)?;
    let bias = read_f32_tensor(checkpoint, "final_layer.adaln_proj.linear.bias", 2 * hidden)?;
    let mut shifts = Vec::with_capacity(timesteps.len() * hidden);
    let mut scales = Vec::with_capacity(timesteps.len() * hidden);
    for &timestep in timesteps {
        if !timestep.is_finite() || !(0.0..=1.0).contains(&timestep) {
            return Err(anyhow!("final-layer timestep must be finite and in [0,1]"));
        }
        let position = timestep * (grid - 1) as f32;
        let lower = (position.floor() as usize).min(grid - 2);
        let fraction = position - lower as f32;
        let mut embedding = vec![0.0f32; rank];
        for feature in 0..rank {
            let lo = table[lower * rank + feature];
            let hi = table[(lower + 1) * rank + feature];
            embedding[feature] = lo + (hi - lo) * fraction;
        }
        for output in 0..(2 * hidden) {
            let mut value = bias[output];
            for feature in 0..rank { value += weight[output * rank + feature] * embedding[feature]; }
            if !value.is_finite() { return Err(anyhow!("final AdaLN projection produced a non-finite value")); }
            if output < hidden { shifts.push(value); } else { scales.push(value); }
        }
    }
    Ok((shifts, scales))
}

/// Executes WanGP's final RMSNorm + AdaLN + modality-specific FP32 output head.
/// Hidden rows are BF16; the final projection is performed by cuBLAS on CUDA.
pub fn run_final_output_head(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    config: &H3TransformerConfig,
    hidden_bf16: &[u16],
    timesteps: &[f32],
    modality: H3OutputModality,
    ordinal: i32,
) -> Result<Vec<f32>> {
    let rows = timesteps.len();
    let hidden = config.hidden_size;
    if rows == 0 || hidden_bf16.len() != checked_product(&[rows, hidden], "final hidden rows")? {
        return Err(anyhow!("final output head hidden state must have shape [rows, hidden_size]"));
    }
    let norm_weight = read_bf16_tensor(checkpoint, "final_layer.norm.weight", hidden)?;
    let (shift, scale) = final_adaln(checkpoint, hidden, timesteps)?;
    let epsilon = config.final_norm_eps;
    let mut modulated = vec![0.0f32; rows * hidden];
    for row in 0..rows {
        let base = row * hidden;
        let mut mean_square = 0.0f64;
        for column in 0..hidden {
            let value = crate::dtype::bf16_to_f32(hidden_bf16[base + column]);
            mean_square += (value as f64) * (value as f64);
        }
        let inverse = (mean_square / hidden as f64 + epsilon as f64).sqrt().recip() as f32;
        for column in 0..hidden {
            let value = crate::dtype::bf16_to_f32(hidden_bf16[base + column]);
            let normalized = value * inverse * crate::dtype::bf16_to_f32(norm_weight[column]);
            modulated[base + column] = normalized * (1.0 + scale[base + column]) + shift[base + column];
        }
    }
    let (weight_name, bias_name, output_width) = match modality {
        H3OutputModality::Video => ("final_layer.video_out.weight", "final_layer.video_out.bias",
            config.in_channels * config.patch_size.iter().product::<usize>()),
        H3OutputModality::Audio => ("final_layer.audio_out.weight", "final_layer.audio_out.bias", config.audio_in_channels),
    };
    let output = run_f32_projection(cuda, checkpoint, weight_name, bias_name, &modulated,
        rows, hidden, output_width, ordinal)?;
    Ok(output)
}


/// Inverse of patchify_video_latents, returning channel-first [C,T,H,W] FP32 latents.
pub fn unpatchify_video_predictions(
    rows: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
    patch: [usize; 3],
) -> Result<Vec<f32>> {
    if channels == 0 || frames == 0 || height == 0 || width == 0 ||
        patch.iter().any(|v| *v == 0) || frames % patch[0] != 0 ||
        height % patch[1] != 0 || width % patch[2] != 0 {
        return Err(anyhow!("video prediction dimensions must be nonzero and divisible by patch size"));
    }
    let (pt, ph, pw) = (patch[0], patch[1], patch[2]);
    let (grid_t, grid_h, grid_w) = (frames / pt, height / ph, width / pw);
    let patch_width = checked_product(&[channels, pt, ph, pw], "video prediction patch")?;
    let row_count = checked_product(&[grid_t, grid_h, grid_w], "video prediction rows")?;
    if rows.len() != checked_product(&[row_count, patch_width], "video prediction matrix")? ||
        rows.iter().any(|value| !value.is_finite()) {
        return Err(anyhow!("video prediction matrix has an invalid shape or non-finite value"));
    }
    let mut latent = vec![0.0f32; checked_product(&[channels, frames, height, width], "video output latent")?];
    let mut source_row = 0usize;
    for t in 0..grid_t {
        for h in 0..grid_h {
            for w in 0..grid_w {
                let mut feature = 0usize;
                for c in 0..channels {
                    for dt in 0..pt {
                        for dh in 0..ph {
                            for dw in 0..pw {
                                let target = (((c * frames + t * pt + dt) * height + h * ph + dh) * width) + w * pw + dw;
                                latent[target] = rows[source_row * patch_width + feature];
                                feature += 1;
                            }
                        }
                    }
                }
                source_row += 1;
            }
        }
    }
    Ok(latent)
}

/// Inverse of WanGP's [time, stereo-row, channel] audio packing.
pub fn unpack_audio_predictions(rows: &[f32], channels: usize, audio_steps: usize) -> Result<Vec<f32>> {
    if channels == 0 || audio_steps == 0 ||
        rows.len() != checked_product(&[audio_steps, 2, channels], "audio prediction rows")? ||
        rows.iter().any(|value| !value.is_finite()) {
        return Err(anyhow!("audio prediction matrix has an invalid shape or non-finite value"));
    }
    let mut latent = vec![0.0f32; rows.len()];
    for time in 0..audio_steps {
        for stereo in 0..2 {
            for channel in 0..channels {
                let source = (stereo * audio_steps + time) * channels + channel;
                let target = (channel * 2 + stereo) * audio_steps + time;
                latent[target] = rows[source];
            }
        }
    }
    Ok(latent)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H3OutputModality { Video, Audio }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_patch_order_matches_channel_then_patch_axes() {
        let latent = (0..8).map(|v| v as f32).collect::<Vec<_>>();
        let rows = patchify_video_latents(&latent, 2, 1, 2, 2, [1, 2, 2]).unwrap();
        assert_eq!(rows, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn video_patch_order_handles_multiple_spatial_patches() {
        let latent = (0..16).map(|v| v as f32).collect::<Vec<_>>();
        let rows = patchify_video_latents(&latent, 1, 1, 2, 4, [1, 2, 2]).unwrap();
        assert_eq!(rows, vec![0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
    }

    #[test]
    fn rejects_non_divisible_video_latents() {
        assert!(patchify_video_latents(&[0.0; 6], 1, 1, 2, 3, [1, 2, 2]).is_err());
    }

    #[test]
    fn video_patchify_and_unpatchify_round_trip() {
        let source = (0..24).map(|v| v as f32 / 7.0).collect::<Vec<_>>();
        let rows = patchify_video_latents(&source, 2, 2, 2, 3, [1, 2, 1]).unwrap();
        let restored = unpatchify_video_predictions(&rows, 2, 2, 2, 3, [1, 2, 1]).unwrap();
        assert_eq!(restored, source);
    }

    #[test]
    fn audio_pack_and_unpack_round_trip() {
        let source = (0..24).map(|v| v as f32).collect::<Vec<_>>();
        let mut rows = Vec::new();
        for stereo in 0..2 {
            for time in 0..4 {
                for channel in 0..3 {
                    rows.push(source[(channel * 2 + stereo) * 4 + time]);
                }
            }
        }
        assert_eq!(unpack_audio_predictions(&rows, 3, 4).unwrap(), source);
    }

}
