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


/// Resolved tensor geometry for one text-to-video H3 FL2VA generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3LatentGeometry {
    pub pixel_frames: usize,
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    pub requested_audio_samples: usize,
    pub audio_latent_steps: usize,
    pub video_values: usize,
    pub audio_values: usize,
    pub packed_tokens_without_text: usize,
}

impl H3LatentGeometry {
    /// Derives latent dimensions from the selected VAE and transformer configs.
    /// Audio latent length is rounded up to a complete codec hop; the decoded
    /// waveform is trimmed to requested_audio_samples during final media assembly.
    pub fn from_output(
        bundle: &crate::model::H3ModelConfigBundle,
        width: usize,
        height: usize,
        pixel_frames: usize,
        frame_rate: usize,
        duration_seconds: f64,
    ) -> Result<Self> {
        bundle.validate()?;
        if width == 0 || height == 0 || pixel_frames == 0 || frame_rate == 0 ||
            !duration_seconds.is_finite() || duration_seconds <= 0.0 {
            return Err(anyhow!("H3 output dimensions, frame rate and duration must be positive"));
        }
        let (latent_height, latent_width) = bundle.visual_vae.latent_spatial_size(height, width)?;
        let latent_frames = bundle.visual_vae.latent_frame_count(pixel_frames)?;
        let sample_count = duration_seconds * bundle.audio_vae.sampling_rate as f64;
        if !sample_count.is_finite() || sample_count > usize::MAX as f64 {
            return Err(anyhow!("requested H3 audio sample count exceeds addressable memory"));
        }
        let requested_audio_samples = sample_count.round() as usize;
        let hop = bundle.audio_vae.encoder_rates.iter().try_fold(1usize, |total, rate| {
            total.checked_mul(*rate).ok_or_else(|| anyhow!("H3 audio VAE hop size overflow"))
        })?;
        if requested_audio_samples == 0 || hop == 0 {
            return Err(anyhow!("H3 audio duration and codec hop must be nonzero"));
        }
        let audio_latent_steps = requested_audio_samples.div_ceil(hop);
        let video_values = bundle.transformer.in_channels
            .checked_mul(latent_frames).and_then(|n| n.checked_mul(latent_height))
            .and_then(|n| n.checked_mul(latent_width))
            .ok_or_else(|| anyhow!("H3 video latent allocation size overflow"))?;
        let audio_values = bundle.transformer.audio_in_channels
            .checked_mul(2).and_then(|n| n.checked_mul(audio_latent_steps))
            .ok_or_else(|| anyhow!("H3 audio latent allocation size overflow"))?;
        let patch = bundle.transformer.patch_size;
        let video_tokens = (latent_frames / patch[0])
            .checked_mul(latent_height / patch[1])
            .and_then(|n| n.checked_mul(latent_width / patch[2]))
            .ok_or_else(|| anyhow!("H3 video token count overflow"))?;
        let packed_tokens_without_text = video_tokens
            .checked_add(audio_latent_steps.checked_mul(2).ok_or_else(|| anyhow!("H3 audio token count overflow"))?)
            .ok_or_else(|| anyhow!("H3 packed token count overflow"))?;
        if packed_tokens_without_text > 32768 {
            return Err(anyhow!("H3 output requires {packed_tokens_without_text} non-text tokens, above the native 32768-token ceiling"));
        }
        Ok(Self {
            pixel_frames, latent_frames, latent_height, latent_width,
            requested_audio_samples, audio_latent_steps,
            video_values, audio_values, packed_tokens_without_text,
        })
    }

    /// Creates standard-normal channel-first video [24,T,H,W] and audio [32,2,T] noise.
    /// SplitMix64 + Box-Muller keeps this deterministic without a platform RNG dependency.
    pub fn initialize_noise(&self, seed: u64) -> H3InitialLatents {
        let mut rng = H3NoiseRng::new(seed);
        let video = (0..self.video_values).map(|_| rng.normal()).collect();
        let audio = (0..self.audio_values).map(|_| rng.normal()).collect();
        H3InitialLatents { video, audio, seed }
    }
}

#[derive(Clone, Debug)]
pub struct H3InitialLatents {
    /// Channel-first [24, latent_frames, latent_height, latent_width].
    pub video: Vec<f32>,
    /// Channel-first [32, stereo, audio_latent_steps].
    pub audio: Vec<f32>,
    pub seed: u64,
}

struct H3NoiseRng { state: u64, spare: Option<f32> }

impl H3NoiseRng {
    fn new(seed: u64) -> Self { Self { state: seed, spare: None } }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
        value ^ (value >> 31)
    }

    fn uniform_open(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / 9007199254740992.0
    }

    fn normal(&mut self) -> f32 {
        if let Some(value) = self.spare.take() { return value; }
        let radius = (-2.0 * self.uniform_open().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform_open();
        self.spare = Some((radius * angle.sin()) as f32);
        (radius * angle.cos()) as f32
    }
}

#[derive(Clone, Debug)]
pub struct H3StepPrediction {
    /// Channel-first video velocity [C,T,H,W], in the latent space consumed by the Euler scheduler.
    pub video_velocity: Vec<f32>,
    /// Audio velocity [C,2,T], in the latent space consumed by the Euler scheduler.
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


#[derive(Clone, Debug)]
pub struct H3DenoisingResult {
    pub video_latents: Vec<f32>,
    pub audio_latents: Vec<f32>,
    pub transformer_evaluations: usize,
    pub final_video_sigma: f32,
    pub final_audio_sigma: f32,
}

/// Runs the coupled video/audio rectified-flow Euler loop from caller-supplied
/// initial noise latents. The two modality schedules retain their independent
/// WanGP shifts (video 12, audio 3).
pub fn run_h3_denoising_loop(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    config: &H3TransformerConfig,
    text_hidden_bf16: &[u16],
    initial_video_latents: &[f32],
    initial_audio_latents: &[f32],
    video_frames: usize,
    latent_height: usize,
    latent_width: usize,
    audio_steps: usize,
    sigma_grid_points: usize,
    ordinal: i32,
) -> Result<H3DenoisingResult> {
    let mut video = initial_video_latents.to_vec();
    let mut audio = initial_audio_latents.to_vec();
    let mut video_scheduler = crate::scheduler::H3Scheduler::video(sigma_grid_points)?;
    let mut audio_scheduler = crate::scheduler::H3Scheduler::audio(sigma_grid_points)?;
    let mut evaluations = 0usize;
    while !video_scheduler.is_complete() || !audio_scheduler.is_complete() {
        if video_scheduler.is_complete() != audio_scheduler.is_complete() ||
            video_scheduler.step_index() != audio_scheduler.step_index() {
            return Err(anyhow!("H3 video and audio schedulers lost step alignment"));
        }
        let index = video_scheduler.step_index();
        let video_sigma = *video_scheduler.sigmas().get(index)
            .ok_or_else(|| anyhow!("video scheduler sigma index is out of range"))?;
        let audio_sigma = *audio_scheduler.sigmas().get(index)
            .ok_or_else(|| anyhow!("audio scheduler sigma index is out of range"))?;
        let prediction = run_h3_transformer_step(
            cuda, checkpoint, config, text_hidden_bf16, &video, &audio,
            video_frames, latent_height, latent_width, audio_steps,
            video_sigma, audio_sigma, ordinal,
        )?;
        video = video_scheduler.step(&video, &prediction.video_velocity)?;
        audio = audio_scheduler.step(&audio, &prediction.audio_velocity)?;
        evaluations += 1;
    }
    Ok(H3DenoisingResult {
        video_latents: video,
        audio_latents: audio,
        transformer_evaluations: evaluations,
        final_video_sigma: *video_scheduler.sigmas().last().unwrap_or(&f32::NAN),
        final_audio_sigma: *audio_scheduler.sigmas().last().unwrap_or(&f32::NAN),
    })
}


/// Complete text-to-latent core orchestration. This joins the already implemented
/// geometry, deterministic noise initialization, coupled video/audio transformer
/// denoising and independent H3 scheduler grids. VAE decoding and media export
/// deliberately remain separate stages.
#[derive(Clone, Debug)]
pub struct H3TextToLatentsResult {
    pub geometry: H3LatentGeometry,
    pub resolved_seed: u64,
    pub denoising: H3DenoisingResult,
}

pub fn run_h3_text_to_latents(
    cuda: &NativeCuda,
    checkpoint: &MappedSafetensorsSet,
    bundle: &crate::model::H3ModelConfigBundle,
    text_hidden_bf16: &[u16],
    width: usize,
    height: usize,
    pixel_frames: usize,
    frame_rate: usize,
    duration_seconds: f64,
    sigma_grid_points: usize,
    seed: u64,
    ordinal: i32,
) -> Result<H3TextToLatentsResult> {
    if sigma_grid_points < 2 {
        return Err(anyhow!("H3 generation requires at least two sigma-grid points"));
    }
    let geometry = H3LatentGeometry::from_output(
        bundle, width, height, pixel_frames, frame_rate, duration_seconds,
    )?;
    let initial = geometry.initialize_noise(seed);
    let denoising = run_h3_denoising_loop(
        cuda,
        checkpoint,
        &bundle.transformer,
        text_hidden_bf16,
        &initial.video,
        &initial.audio,
        geometry.latent_frames,
        geometry.latent_height,
        geometry.latent_width,
        geometry.audio_latent_steps,
        sigma_grid_points,
        ordinal,
    )?;
    if denoising.video_latents.len() != geometry.video_values ||
        denoising.audio_latents.len() != geometry.audio_values ||
        denoising.transformer_evaluations != sigma_grid_points - 1 ||
        denoising.final_video_sigma != 0.0 || denoising.final_audio_sigma != 0.0 {
        return Err(anyhow!("H3 denoising result failed final latent geometry or scheduler validation"));
    }
    Ok(H3TextToLatentsResult { geometry, resolved_seed: initial.seed, denoising })
}


/// Fully decoded H3 text-to-video/audio result. Video is planar FP32
/// [3,frames,height,width]; audio is planar stereo FP32 [2,samples].
#[derive(Clone,Debug)]
pub struct H3TextToMediaResult{
 pub geometry:H3LatentGeometry,
 pub resolved_seed:u64,
 pub video_pixels:Vec<f32>,
 pub audio_planar:Vec<f32>,
 pub audio_samples_per_channel:usize,
 pub audio_sample_rate:usize,
}

/// Run coupled H3 denoising, the MiniMax-H3 visual VAE decoder and the
/// BigVGAN stereo audio decoder. This produces decoded CPU media buffers;
/// container encoding/muxing is intentionally a separate export stage.
pub fn run_h3_text_to_media(
 cuda:&NativeCuda,
 transformer_checkpoint:&MappedSafetensorsSet,
 visual_vae_checkpoint:&MappedSafetensorsSet,
 audio_vae_checkpoint:&MappedSafetensorsSet,
 bundle:&crate::model::H3ModelConfigBundle,
 text_hidden_bf16:&[u16],
 width:usize,
 height:usize,
 pixel_frames:usize,
 frame_rate:usize,
 duration_seconds:f64,
 sigma_grid_points:usize,
 seed:u64,
 ordinal:i32,
)->Result<H3TextToMediaResult>{
 let latent_result=run_h3_text_to_latents(cuda,transformer_checkpoint,bundle,text_hidden_bf16,width,height,pixel_frames,frame_rate,duration_seconds,sigma_grid_points,seed,ordinal)?;
 let geometry=&latent_result.geometry;
 let vae_video_latents=crate::video_vae::denormalize_video_vae_latents(&latent_result.denoising.video_latents,&bundle.visual_vae,geometry.latent_frames,geometry.latent_height,geometry.latent_width)?;
 let mut video_pixels=crate::video_vae::decode_video_vae_cuda(cuda,visual_vae_checkpoint,&vae_video_latents,&bundle.visual_vae,ordinal,geometry.latent_frames,geometry.latent_height,geometry.latent_width)?;
 let expected_video=3usize.checked_mul(geometry.pixel_frames).and_then(|n|n.checked_mul(height)).and_then(|n|n.checked_mul(width)).ok_or_else(||anyhow!("decoded H3 video size overflow"))?;
 if video_pixels.len()!=expected_video{return Err(anyhow!("visual VAE produced {} values, expected {expected_video}",video_pixels.len()));}
 for value in &mut video_pixels{*value=value.clamp(-1.0,1.0);}
 let vae_audio_latents=crate::audio_vae::denormalize_audio_vae_latents(&latent_result.denoising.audio_latents,&bundle.audio_vae,geometry.audio_latent_steps)?;
 let audio_device=crate::audio_vae::H3AudioVaeDecoder::decode_h3_stereo(cuda,audio_vae_checkpoint,&bundle.audio_vae,&vae_audio_latents,geometry.audio_latent_steps,ordinal)?;
 let decoded_per_channel=usize::try_from(*audio_device.shape.last().ok_or_else(||anyhow!("audio VAE output has no sample dimension"))?).map_err(|_|anyhow!("audio sample count overflow"))?;
 let requested=geometry.requested_audio_samples;
 if requested>decoded_per_channel||audio_device.shape.first()!=Some(&2){return Err(anyhow!("audio VAE returned {:?}; expected stereo with at least {requested} samples per channel",audio_device.shape));}
 let decoded_audio=cuda.download_f32_tensor(&audio_device)?;
 if decoded_audio.len()!=2*decoded_per_channel{return Err(anyhow!("audio VAE stereo output buffer size does not match its shape"));}
 let mut audio_planar=vec![0.0f32;2*requested];
 for channel in 0..2{let source=channel*decoded_per_channel;let target=channel*requested;audio_planar[target..target+requested].copy_from_slice(&decoded_audio[source..source+requested]);}
 Ok(H3TextToMediaResult{
  geometry:latent_result.geometry,
  resolved_seed:latent_result.resolved_seed,
  video_pixels,
  audio_planar,
  audio_samples_per_channel:requested,
  audio_sample_rate:bundle.audio_vae.sampling_rate,
 })
}

#[cfg(test)]
mod latent_geometry_tests {
    use super::*;
    use crate::model::{H3AudioVaeConfig, H3ModelConfigBundle, H3TransformerConfig, H3VisualVaeConfig};

    fn bundle() -> H3ModelConfigBundle {
        H3ModelConfigBundle {
            transformer: H3TransformerConfig {
                hidden_size: 5376, num_layers: 50, num_attention_heads: 56,
                attention_head_dim: 128, ffn_dim: 14336, num_refiner_layers: 2,
                in_channels: 24, audio_in_channels: 32, patch_size: [1, 2, 2],
                text_dim: 5120, freq_dim: 256, time_embed_hidden_dim: 5376,
                time_embed_dim: 2688, rope_freq_dim: 16, rope_theta: 10000.0,
                norm_eps: 1e-5, qk_norm_eps: 1e-5, final_norm_eps: 1e-5,
            },
            visual_vae: H3VisualVaeConfig {
                in_channels: 3, out_channels: 3, latent_channels: 24,
                block_out_channels: vec![128,256,256,512,512,1024], layers_per_block: 2,
                spatial_downsample_factors: vec![2,2,2,2,1,1],
                temporal_downsample_factors: vec![1,2,2,1,1,1], norm_num_groups: 32,
                norm_eps: 1e-6, spatial_padding_mode: "reflect".into(),
                decoder_num_layers: 36, decoder_num_attention_heads: 32,
                decoder_attention_head_dim: 64, decoder_num_register_tokens: 4,
                decoder_ffn_mult: 4, decoder_rope_theta: 100.0,
                decoder_rope_dim_ratio: 0.75, decoder_norm_eps: 1e-5,
                clip_length: 17, token_drop: 3,
                latents_mean: vec![0.0;24], latents_std: vec![1.0;24],
            },
            audio_vae: H3AudioVaeConfig {
                encoder_dim:64, encoder_rates:vec![2,4,4,5,5], latent_dim:2048,
                latent_channels:32, decoder_dim:1024,
                decoder_rates:vec![5,5,2,2,2,2,2],
                decoder_kernel_sizes:vec![9,9,4,4,4,4,4],
                num_attention_heads:8, resblock_kernel_sizes:vec![3,7,11],
                resblock_dilation_sizes:vec![vec![1,3,5];3], sampling_rate:32000,
                latents_mean:vec![0.0;32], latents_std:vec![1.0;32],
            },
        }
    }

    #[test]
    fn default_832x480_geometry_matches_h3_temporal_and_audio_hops() {
        let geometry = H3LatentGeometry::from_output(&bundle(),832,480,124,24,124.0/24.0).unwrap();
        assert_eq!((geometry.latent_frames,geometry.latent_height,geometry.latent_width),(37,30,52));
        assert_eq!(geometry.audio_latent_steps,207);
        assert_eq!(geometry.packed_tokens_without_text,37*15*26+414);
        assert_eq!(geometry.video_values,24*37*30*52);
        assert_eq!(geometry.audio_values,32*2*207);
    }

    #[test]
    fn initial_noise_is_deterministic_and_finite() {
        let geometry = H3LatentGeometry {
            pixel_frames:124, latent_frames:37, latent_height:30, latent_width:52,
            requested_audio_samples:165334, audio_latent_steps:207,
            video_values:24*37*30*52, audio_values:32*2*207,
            packed_tokens_without_text:37*15*26+414,
        };
        let first = geometry.initialize_noise(123456);
        let second = geometry.initialize_noise(123456);
        let other = geometry.initialize_noise(123457);
        assert_eq!(first.video,second.video);
        assert_eq!(first.audio,second.audio);
        assert_ne!(first.video,other.video);
        assert_eq!(first.video.len(),geometry.video_values);
        assert_eq!(first.audio.len(),geometry.audio_values);
        assert!(first.video.iter().chain(first.audio.iter()).all(|value|value.is_finite()));
        let mean=first.video.iter().map(|value|*value as f64).sum::<f64>()/first.video.len() as f64;
        assert!(mean.abs()<0.02,"noise mean was {mean}");
    }
}
