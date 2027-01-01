use anyhow::{anyhow, Result};

use crate::{
    h3_projection::{
        project_audio_latents, project_video_latents, run_final_output_head,
        unpatchify_video_predictions, unpack_audio_predictions, H3OutputModality,
    },
    model::H3TransformerConfig,
    native_cuda::{NativeCuda, OriginalQkvLayout},
    packing::{build_h3_positions, H3Modality, H3TokenSegment, PackedH3Sequence},
    safetensors::MappedSafetensorsSet,
};

#[derive(Clone, Debug)]
pub struct H3StepPrediction {
    /// Channel-first video velocity [C,T,H,W], in the latent space consumed by the Euler scheduler.
    pub video_velocity: Vec<f32>,
    /// Audio velocity [C,T,2], in the latent space consumed by the Euler scheduler.
    pub audio_velocity: Vec<f32>,
    pub packed_tokens: usize,
}

fn repeated(value: f32, count: usize, label: &str) -> Result<Vec<f32>> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) || count == 0 {
        return Err(anyhow!("{label} timestep must be finite, in [0,1], and have nonzero rows"));
    }
    Ok(vec![value; count])
}

/// Executes one complete native H3 transformer denoising step from already encoded
/// text and current video/audio latents. VAE encoding/decoding and scheduler state
/// remain caller-owned; the returned tensors are the two modality velocity fields.
pub fn run_h3_transformer_step(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    config: &H3TransformerConfig,
    text_hidden_bf16: &[u16],
    video_latents: &[f32],
    audio_latents: &[f32],
    video_frames: usize,
    latent_height: usize,
    latent_width: usize,
    audio_steps: usize,
    video_sigma: f32,
    audio_sigma: f32,
    ordinal: i32,
) -> Result<H3StepPrediction> {
    config.validate_supported()?;
    let hidden = config.hidden_size;
    if text_hidden_bf16.is_empty() || text_hidden_bf16.len() % hidden != 0 {
        return Err(anyhow!("Qwen/H3 text conditioning must contain whole BF16 hidden rows"));
    }
    let text_tokens = text_hidden_bf16.len() / hidden;
    if text_hidden_bf16.iter().any(|value| !crate::dtype::bf16_to_f32(*value).is_finite()) {
        return Err(anyhow!("text conditioning contains a non-finite BF16 value"));
    }
    if !video_sigma.is_finite() || !(0.0..=1.0).contains(&video_sigma) ||
        !audio_sigma.is_finite() || !(0.0..=1.0).contains(&audio_sigma) {
        return Err(anyhow!("video and audio sigmas must be finite and in [0,1]"));
    }
    let video_timestep = 1.0 - video_sigma;
    let audio_timestep = 1.0 - audio_sigma;

    let video_hidden = project_video_latents(
        cuda, checkpoint, config, video_latents, video_frames, latent_height, latent_width, ordinal,
    )?;
    let audio_hidden = project_audio_latents(cuda, checkpoint, config, audio_latents, audio_steps, ordinal)?;
    let video_rows = video_hidden.len() / hidden;
    let audio_rows = audio_hidden.len() / hidden;
    if video_rows != (video_frames / config.patch_size[0]) *
        (latent_height / config.patch_size[1]) * (latent_width / config.patch_size[2]) ||
        audio_rows != audio_steps * 2 {
        return Err(anyhow!("H3 input projection row counts do not match latent geometry"));
    }

    // WanGP's no-reference packed order is text prefix, audio rows, video rows.
    let positions = build_h3_positions(
        text_tokens, video_frames, latent_height, latent_width, config.patch_size, audio_steps,
    )?;
    let expected = text_tokens + audio_rows + video_rows;
    if positions.len() != expected {
        return Err(anyhow!("H3 position builder produced {} rows; expected {expected}", positions.len()));
    }
    let text_positions = &positions[..text_tokens];
    let audio_positions = &positions[text_tokens..text_tokens + audio_rows];
    let video_positions = &positions[text_tokens + audio_rows..];

    let text_times = repeated(video_timestep, text_tokens, "text")?;
    let audio_times = repeated(audio_timestep, audio_rows, "audio")?;
    let video_times = repeated(video_timestep, video_rows, "video")?;
    let text_update = vec![false; text_tokens];
    let audio_update = vec![true; audio_rows];
    let video_update = vec![true; video_rows];

    let segments = [
        H3TokenSegment {
            modality: H3Modality::Text,
            hidden_bf16: text_hidden_bf16,
            timesteps: &text_times,
            positions: text_positions,
            scheduler_update: &text_update,
        },
        H3TokenSegment {
            modality: H3Modality::Audio,
            hidden_bf16: &audio_hidden,
            timesteps: &audio_times,
            positions: audio_positions,
            scheduler_update: &audio_update,
        },
        H3TokenSegment {
            modality: H3Modality::Video,
            hidden_bf16: &video_hidden,
            timesteps: &video_times,
            positions: video_positions,
            scheduler_update: &video_update,
        },
    ];
    let packed = PackedH3Sequence::pack(hidden, &segments)?;
    let uploaded = cuda.upload_packed_h3_sequence(&packed, ordinal)?;
    let output = cuda.run_pruned_transformer_stack_with_config(
        checkpoint, &uploaded, config, ordinal, OriginalQkvLayout::InterleavedPerHead,
    )?;
    let output_hidden = cuda.download_bf16_tensor(output)?;

    let audio_start = text_tokens * hidden;
    let video_start = (text_tokens + audio_rows) * hidden;
    let audio_hidden_out = &output_hidden[audio_start..video_start];
    let video_hidden_out = &output_hidden[video_start..];
    let audio_velocity_rows = run_final_output_head(
        cuda, checkpoint, config, audio_hidden_out, &audio_times, H3OutputModality::Audio, ordinal,
    )?;
    let video_velocity_rows = run_final_output_head(
        cuda, checkpoint, config, video_hidden_out, &video_times, H3OutputModality::Video, ordinal,
    )?;

    let video_velocity = unpatchify_video_predictions(
        &video_velocity_rows, config.in_channels, video_frames, latent_height, latent_width, config.patch_size,
    )?;
    let audio_velocity = unpack_audio_predictions(&audio_velocity_rows, config.audio_in_channels, audio_steps)?;
    Ok(H3StepPrediction { video_velocity, audio_velocity, packed_tokens: packed.tokens })
}
