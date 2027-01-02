use anyhow::{anyhow, Context, Result};

use crate::{
    model::H3AudioVaeConfig,
    native_cuda::{DeviceElementType, DeviceTensor, NativeCuda},
    safetensors::MappedSafetensorsSet,
};

fn resolve_name(checkpoint: &MappedSafetensorsSet, candidates: &[String]) -> Result<String> {
    let mut last_error = None;
    for candidate in candidates {
        match checkpoint.find_unique_tensor_suffix(candidate) {
            Ok(name) => return Ok(name.to_owned()),
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow!("no tensor-name candidates were supplied")))
}

fn read_f32(checkpoint: &MappedSafetensorsSet, suffix: &str) -> Result<(Vec<f32>, Vec<u64>)> {
    let name = checkpoint.find_unique_tensor_suffix(suffix)
        .with_context(|| format!("locating VAE tensor '{suffix}'"))?;
    let info = checkpoint.tensor_info(name).ok_or_else(|| anyhow!("tensor metadata disappeared for {name}"))?;
    if info.dtype != "F32" {
        return Err(anyhow!("VAE tensor {name} must be FP32, found {}", info.dtype));
    }
    let bytes = checkpoint.tensor_bytes(name)?;
    if bytes.len() % 4 != 0 {
        return Err(anyhow!("VAE tensor {name} has a non-FP32-aligned payload"));
    }
    let values = bytes.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect::<Vec<_>>();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(anyhow!("VAE tensor {name} contains non-finite values"));
    }
    Ok((values, info.shape.clone()))
}

fn read_optional_f32(checkpoint: &MappedSafetensorsSet, suffix: &str) -> Result<Option<(Vec<f32>, Vec<u64>)>> {
    match checkpoint.find_unique_tensor_suffix(suffix) {
        Ok(name) => {
            let info = checkpoint.tensor_info(name).ok_or_else(|| anyhow!("tensor metadata disappeared for {name}"))?;
            if info.dtype != "F32" {
                return Err(anyhow!("VAE tensor {name} must be FP32, found {}", info.dtype));
            }
            let bytes = checkpoint.tensor_bytes(name)?;
            if bytes.len() % 4 != 0 {
                return Err(anyhow!("VAE tensor {name} has a non-FP32-aligned payload"));
            }
            let values = bytes.chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<_>>();
            if values.iter().any(|value| !value.is_finite()) {
                return Err(anyhow!("VAE tensor {name} contains non-finite values"));
            }
            Ok(Some((values, info.shape.clone())))
        }
        Err(error) if error.to_string().contains("no tensor matching suffix") => Ok(None),
        Err(error) => Err(error),
    }
}

fn upload_plain(cuda: &NativeCuda, checkpoint: &MappedSafetensorsSet, suffix: &str, ordinal: i32) -> Result<DeviceTensor> {
    let (values, shape) = read_f32(checkpoint, suffix)?;
    cuda.upload_f32_values(&values, shape, ordinal, suffix)
        .with_context(|| format!("uploading VAE tensor {suffix}"))
}

/// Reconstructs PyTorch weight_norm's effective FP32 weight from original0 (g)
/// and original1 (v), normalizing every first-dimension slice independently.
fn upload_weight_norm(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    prefix: &str,
    expected_shape: &[u64],
    ordinal: i32,
) -> Result<DeviceTensor> {
    let g_candidates = vec![
        format!("{prefix}.parametrizations.weight.original0"),
        format!("{prefix}.weight_g"),
    ];
    let v_candidates = vec![
        format!("{prefix}.parametrizations.weight.original1"),
        format!("{prefix}.weight_v"),
    ];
    let g_name = resolve_name(checkpoint, &g_candidates)?;
    let v_name = resolve_name(checkpoint, &v_candidates)?;
    let g_info = checkpoint.tensor_info(&g_name).ok_or_else(|| anyhow!("missing metadata for {g_name}"))?;
    let v_info = checkpoint.tensor_info(&v_name).ok_or_else(|| anyhow!("missing metadata for {v_name}"))?;
    if g_info.dtype != "F32" || v_info.dtype != "F32" || v_info.shape.as_slice() != expected_shape {
        return Err(anyhow!("{prefix}: expected FP32 weight_v shape {expected_shape:?}, found {} {:?}", v_info.dtype, v_info.shape));
    }
    let first_dim = *expected_shape.first().ok_or_else(|| anyhow!("{prefix}: weight shape is empty"))? as usize;
    if first_dim == 0 || g_info.shape.first().copied() != Some(first_dim as u64) ||
        g_info.shape.iter().skip(1).any(|dimension| *dimension != 1) {
        return Err(anyhow!("{prefix}: weight_g shape {:?} is incompatible with weight_v shape {expected_shape:?}", g_info.shape));
    }
    let g_bytes = checkpoint.tensor_bytes(&g_name)?;
    let v_bytes = checkpoint.tensor_bytes(&v_name)?;
    let g = g_bytes.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect::<Vec<_>>();
    let v = v_bytes.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect::<Vec<_>>();
    if g.len() != first_dim || v.len() % first_dim != 0 ||
        g.iter().chain(v.iter()).any(|value| !value.is_finite()) {
        return Err(anyhow!("{prefix}: malformed or non-finite weight-normalization tensors"));
    }
    let slice_size = v.len() / first_dim;
    let mut effective = vec![0.0f32; v.len()];
    for row in 0..first_dim {
        let start = row * slice_size;
        let end = start + slice_size;
        let norm = v[start..end].iter().map(|value| value * value).sum::<f32>().sqrt();
        let multiplier = if norm > 0.0 { g[row] / norm } else { 0.0 };
        for index in start..end {
            effective[index] = v[index] * multiplier;
        }
    }
    cuda.upload_f32_values(&effective, expected_shape.to_vec(), ordinal, &format!("{prefix}.effective_weight"))
        .with_context(|| format!("uploading reconstructed weight-normalized convolution {prefix}"))
}

fn upload_optional_bias(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    prefix: &str,
    channels: usize,
    ordinal: i32,
) -> Result<Option<DeviceTensor>> {
    let suffix = format!("{prefix}.bias");
    let Some((values, shape)) = read_optional_f32(checkpoint, &suffix)? else { return Ok(None); };
    if shape != vec![channels as u64] {
        return Err(anyhow!("{suffix} must have shape [{channels}], found {shape:?}"));
    }
    Ok(Some(cuda.upload_f32_values(&values, shape, ordinal, &suffix)?))
}

fn allocate_f32(cuda: &NativeCuda, shape: Vec<u64>, ordinal: i32, label: &str) -> Result<DeviceTensor> {
    cuda.allocate_device_tensor(shape, 4, ordinal, label)
}

fn conv1d(
    cuda: &NativeCuda, checkpoint: &MappedSafetensorsSet, prefix: &str, input: &DeviceTensor,
    batch: usize, in_channels: usize, out_channels: usize, length: usize,
    kernel: usize, stride: usize, padding: usize, dilation: usize, ordinal: i32,
) -> Result<DeviceTensor> {
    let weight = upload_weight_norm(cuda, checkpoint, prefix,
        &[out_channels as u64, in_channels as u64, kernel as u64], ordinal)?;
    let bias = upload_optional_bias(cuda, checkpoint, prefix, out_channels, ordinal)?;
    let effective = dilation.checked_mul(kernel - 1).and_then(|value| value.checked_add(1))
        .ok_or_else(|| anyhow!("{prefix}: convolution kernel geometry overflow"))?;
    let output_length = length.checked_add(padding * 2).and_then(|value| value.checked_sub(effective))
        .map(|value| value / stride + 1)
        .ok_or_else(|| anyhow!("{prefix}: convolution output geometry is invalid"))?;
    let output = allocate_f32(cuda, vec![batch as u64, out_channels as u64, output_length as u64], ordinal, prefix)?;
    cuda.run_conv1d_f32(input, &weight, bias.as_ref(), &output, batch, in_channels, out_channels,
        length, kernel, stride, padding, dilation)
        .with_context(|| format!("executing {prefix}"))?;
    Ok(output)
}

fn activation(
    cuda: &NativeCuda, checkpoint: &MappedSafetensorsSet, prefix: &str, input: &DeviceTensor,
    batch: usize, channels: usize, length: usize, ordinal: i32,
) -> Result<DeviceTensor> {
    let (alpha, alpha_shape) = read_f32(checkpoint, &format!("{prefix}.act.alpha"))?;
    let (beta, beta_shape) = read_f32(checkpoint, &format!("{prefix}.act.beta"))?;
    if alpha_shape != vec![channels as u64] || beta_shape != alpha_shape {
        return Err(anyhow!("{prefix}: SnakeBeta alpha/beta must each have shape [{channels}]"));
    }
    let filter_suffix = format!("{prefix}.upsample.filter");
    let (filter, filter_shape) = read_f32(checkpoint, &filter_suffix)?;
    if filter.len() != 12 || filter_shape.iter().product::<u64>() != 12 {
        return Err(anyhow!("{filter_suffix}: expected the 12-tap Kaiser-sinc filter"));
    }
    let alpha = cuda.upload_f32_values(&alpha, vec![channels as u64], ordinal, &format!("{prefix}.alpha"))?;
    let beta = cuda.upload_f32_values(&beta, vec![channels as u64], ordinal, &format!("{prefix}.beta"))?;
    let filter = cuda.upload_f32_values(&filter, vec![12], ordinal, &filter_suffix)?;
    let output = allocate_f32(cuda, vec![batch as u64, channels as u64, length as u64], ordinal, prefix)?;
    cuda.run_aliasfree_snake_beta_f32(input, &alpha, &beta, &filter, &output, batch, channels, length)
        .with_context(|| format!("executing alias-free SnakeBeta {prefix}"))?;
    Ok(output)
}

/// Restore the audio VAE's native latent domain from H3 transformer-normalized
/// per-channel latents. The checkpoint config defines z_vae = z_model * std + mean.
/// Input layout is H3 channel-first [32,2,T].
pub fn denormalize_audio_vae_latents(latent:&[f32],config:&H3AudioVaeConfig,steps:usize)->Result<Vec<f32>>{
 if steps==0{return Err(anyhow!("audio latent step count must be nonzero"));}
 if config.latents_mean.len()!=config.latent_channels||config.latents_std.len()!=config.latent_channels{return Err(anyhow!("H3 audio VAE latent mean/std must each contain {} channels; got mean={} std={}",config.latent_channels,config.latents_mean.len(),config.latents_std.len()));}
 if config.latents_mean.iter().any(|v|!v.is_finite())||config.latents_std.iter().any(|v|!v.is_finite()||*v<=0.0){return Err(anyhow!("H3 audio VAE latent normalization contains non-finite means or non-positive/non-finite standard deviations"));}
 let plane=2usize.checked_mul(steps).ok_or_else(||anyhow!("audio latent plane size overflow"))?;
 let expected=config.latent_channels.checked_mul(plane).ok_or_else(||anyhow!("audio latent size overflow"))?;
 if latent.len()!=expected{return Err(anyhow!("normalized H3 audio latent has {} values, expected {expected}",latent.len()));}
 if latent.iter().any(|v|!v.is_finite()){return Err(anyhow!("normalized H3 audio latent contains non-finite values"));}
 let mut output=vec![0.0f32;expected];
 for channel in 0..config.latent_channels{let start=channel*plane;let mean=config.latents_mean[channel];let std=config.latents_std[channel];for index in 0..plane{output[start+index]=latent[start+index]*std+mean;}}
 if output.iter().any(|v|!v.is_finite()){return Err(anyhow!("denormalized H3 audio latent contains non-finite values"));}
 Ok(output)
}

/// GPU-resident BigVGAN decoder for MiniMax-H3 audio latents.
pub struct H3AudioVaeDecoder;

impl H3AudioVaeDecoder {

    /// Decodes H3Studio's channel-first [32, stereo, steps] latent layout.
    /// The upstream audio VAE represents stereo as batch [2, 32, steps], so
    /// this boundary performs that exact channel/stereo transpose before upload.
    pub fn decode_h3_stereo(
        cuda: &NativeCuda,
        checkpoint: &MappedSafetensorsSet,
        config: &H3AudioVaeConfig,
        audio_latents: &[f32],
        latent_steps: usize,
        ordinal: i32,
    ) -> Result<DeviceTensor> {
        let expected = config.latent_channels.checked_mul(2)
            .and_then(|value| value.checked_mul(latent_steps))
            .ok_or_else(|| anyhow!("H3 stereo audio latent size overflow"))?;
        if latent_steps == 0 || audio_latents.len() != expected {
            return Err(anyhow!("H3 stereo audio latents must contain [32, 2, {latent_steps}] values; expected {expected}, found {}", audio_latents.len()));
        }
        let mut batch_first = vec![0.0f32; expected];
        for channel in 0..config.latent_channels {
            for stereo in 0..2 {
                let source = (channel * 2 + stereo) * latent_steps;
                let destination = (stereo * config.latent_channels + channel) * latent_steps;
                batch_first[destination..destination + latent_steps]
                    .copy_from_slice(&audio_latents[source..source + latent_steps]);
            }
        }
        let uploaded = cuda.upload_f32_values(
            &batch_first,
            vec![2, config.latent_channels as u64, latent_steps as u64],
            ordinal,
            "H3 stereo audio latents",
        )?;
        Self::decode(cuda, checkpoint, config, &uploaded)
    }

    pub fn decode(
        cuda: &NativeCuda,
        checkpoint: &MappedSafetensorsSet,
        config: &H3AudioVaeConfig,
        latents: &DeviceTensor,
    ) -> Result<DeviceTensor> {
        config.validate_supported()?;
        if latents.element_type != DeviceElementType::F32 || latents.shape.len() != 3 ||
            latents.shape[1] != config.latent_channels as u64 || latents.shape[0] == 0 || latents.shape[2] == 0 {
            return Err(anyhow!("H3 audio decoder requires FP32 [batch, {}, latent_frames] GPU latents", config.latent_channels));
        }
        let batch = latents.shape[0] as usize;
        let latent_frames = latents.shape[2] as usize;
        let ordinal = latents.ordinal;

        let in_weight = upload_plain(cuda, checkpoint, "dec_in_proj.weight", ordinal)?;
        let in_bias = upload_optional_bias(cuda, checkpoint, "dec_in_proj", config.latent_dim, ordinal)?;
        let projected = allocate_f32(cuda, vec![batch as u64, config.latent_dim as u64, latent_frames as u64], ordinal, "dec_in_proj")?;
        cuda.run_conv1d_f32(latents, &in_weight, in_bias.as_ref(), &projected,
            batch, config.latent_channels, config.latent_dim, latent_frames, 1, 1, 0, 1)
            .context("executing audio dec_in_proj")?;

        let mut hidden = conv1d(cuda, checkpoint, "decoder.conv_pre", &projected,
            batch, config.latent_dim, config.decoder_dim, latent_frames, 7, 1, 3, 1, ordinal)?;

        for stage in 0..config.decoder_rates.len() {
            let rate = config.decoder_rates[stage];
            let kernel = config.decoder_kernel_sizes[stage];
            let in_channels = config.decoder_dim >> stage;
            let out_channels = config.decoder_dim >> (stage + 1);
            let length = hidden.shape[2] as usize;
            let up_prefix = format!("decoder.ups.{stage}.0");
            let up_weight = upload_weight_norm(cuda, checkpoint, &up_prefix,
                &[in_channels as u64, out_channels as u64, kernel as u64], ordinal)?;
            let up_bias = upload_optional_bias(cuda, checkpoint, &up_prefix, out_channels, ordinal)?;
            let padding = (kernel - rate) / 2;
            let output_length = (length - 1) * rate - 2 * padding + kernel;
            let upsampled = allocate_f32(cuda, vec![batch as u64, out_channels as u64, output_length as u64], ordinal, &up_prefix)?;
            cuda.run_conv_transpose1d_f32(&hidden, &up_weight, up_bias.as_ref(), &upsampled,
                batch, in_channels, out_channels, length, kernel, rate, padding, 1, 0)
                .with_context(|| format!("executing BigVGAN upsampler {stage}"))?;
            hidden = upsampled;

            let mut stage_sum: Option<DeviceTensor> = None;
            for kernel_index in 0..config.resblock_kernel_sizes.len() {
                let block_index = stage * config.resblock_kernel_sizes.len() + kernel_index;
                let block_prefix = format!("decoder.resblocks.{block_index}");
                let block_kernel = config.resblock_kernel_sizes[kernel_index];
                let dilations = &config.resblock_dilation_sizes[kernel_index];
                if dilations.len() != 3 {
                    return Err(anyhow!("{block_prefix}: BigVGAN AMP block requires three dilation values"));
                }
                let mut block_output: Option<DeviceTensor> = None;
                for (dilation_index, dilation) in dilations.iter().copied().enumerate() {
                    let block_input = block_output.as_ref().unwrap_or(&hidden);
                    let act1_prefix = format!("{block_prefix}.activations.{}", dilation_index * 2);
                    let activated = activation(cuda, checkpoint, &act1_prefix, block_input,
                        batch, out_channels, output_length, ordinal)?;
                    let conv1_prefix = format!("{block_prefix}.convs1.{dilation_index}");
                    let pad1 = block_kernel.checked_mul(dilation).and_then(|value| value.checked_sub(dilation))
                        .ok_or_else(|| anyhow!("{conv1_prefix}: padding overflow"))? / 2;
                    let first = conv1d(cuda, checkpoint, &conv1_prefix, &activated,
                        batch, out_channels, out_channels, output_length, block_kernel, 1, pad1, dilation, ordinal)?;

                    let act2_prefix = format!("{block_prefix}.activations.{}", dilation_index * 2 + 1);
                    let activated2 = activation(cuda, checkpoint, &act2_prefix, &first,
                        batch, out_channels, output_length, ordinal)?;
                    let conv2_prefix = format!("{block_prefix}.convs2.{dilation_index}");
                    let second = conv1d(cuda, checkpoint, &conv2_prefix, &activated2,
                        batch, out_channels, out_channels, output_length, block_kernel, 1, (block_kernel - 1) / 2, 1, ordinal)?;

                    if let Some(accumulated) = block_output.as_ref() {
                        cuda.run_add_scaled_f32(accumulated, &second, accumulated,
                            batch * out_channels * output_length, 1.0)?;
                    } else {
                        let residual = allocate_f32(cuda, vec![batch as u64, out_channels as u64, output_length as u64], ordinal, &block_prefix)?;
                        cuda.run_add_scaled_f32(&hidden, &second, &residual,
                            batch * out_channels * output_length, 1.0)?;
                        block_output = Some(residual);
                    }
                }
                let block_output = block_output.ok_or_else(|| anyhow!("{block_prefix}: no residual branches were executed"))?;
                if let Some(accumulated) = stage_sum.as_ref() {
                    cuda.run_add_scaled_f32(accumulated, &block_output, accumulated,
                        batch * out_channels * output_length, 1.0)?;
                } else {
                    stage_sum = Some(block_output);
                }
            }
            let stage_output = stage_sum.ok_or_else(|| anyhow!("BigVGAN stage {stage} has no AMP residual blocks"))?;
            cuda.run_scale_f32(&stage_output, batch * out_channels * output_length,
                1.0 / config.resblock_kernel_sizes.len() as f32)?;
            hidden = stage_output;
        }

        let final_channels = config.decoder_dim >> config.decoder_rates.len();
        let final_activation = activation(cuda, checkpoint, "decoder.activation_post", &hidden,
            batch, final_channels, hidden.shape[2] as usize, ordinal)?;
        let output = conv1d(cuda, checkpoint, "decoder.conv_post", &final_activation,
            batch, final_channels, 1, final_activation.shape[2] as usize, 7, 1, 3, 1, ordinal)?;
        let samples = latent_frames.checked_mul(800).ok_or_else(|| anyhow!("decoded audio sample count overflow"))?;
        if output.shape != vec![batch as u64, 1, samples as u64] {
            return Err(anyhow!("BigVGAN decoder produced {:?}; expected [{batch}, 1, {samples}]", output.shape));
        }
        cuda.run_clamp_f32(&output, batch * samples, -1.0, 1.0)?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denormalizes_audio_latents_per_channel_for_both_stereo_batches() {
        let mut config=H3AudioVaeConfig {
            encoder_dim:64,encoder_rates:vec![2,4,4,5,5],latent_dim:2048,latent_channels:32,decoder_dim:1024,
            decoder_rates:vec![5,5,2,2,2,2,2],decoder_kernel_sizes:vec![9,9,4,4,4,4,4],num_attention_heads:8,
            resblock_kernel_sizes:vec![3,7,11],resblock_dilation_sizes:vec![vec![1,3,5];3],sampling_rate:32000,
            latents_mean:vec![0.0;32],latents_std:vec![1.0;32],
        };
        config.latents_mean[0]=2.0;config.latents_std[0]=3.0;
        config.latents_mean[1]=-1.0;config.latents_std[1]=0.5;
        let mut latent=vec![1.0f32;32*2];latent[0]=2.0;latent[2]=4.0;
        let decoded=denormalize_audio_vae_latents(&latent,&config,1).unwrap();
        assert_eq!(decoded[0],8.0);
        assert_eq!(decoded[1],5.0);
        assert_eq!(decoded[2],1.0);
        assert_eq!(decoded[3],-0.5);
        assert!(decoded[4..].iter().all(|v|*v==1.0));
    }

    #[test]
    fn audio_decoder_geometry_is_800_samples_per_latent() {
        let config = H3AudioVaeConfig {
            encoder_dim: 64,
            encoder_rates: vec![2, 4, 4, 5, 5],
            latent_dim: 2048,
            latent_channels: 32,
            decoder_dim: 1024,
            decoder_rates: vec![5, 5, 2, 2, 2, 2, 2],
            decoder_kernel_sizes: vec![9, 9, 4, 4, 4, 4, 4],
            num_attention_heads: 8,
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5]; 3],
            sampling_rate: 32000,
            latents_mean: vec![0.0; 32],
            latents_std: vec![1.0; 32],
        };
        assert_eq!(config.audio_samples_for_latent_frames(40).unwrap(), 32_000);
        assert_eq!(config.decoder_rates.iter().product::<usize>(), 800);
    }
}
