use anyhow::{anyhow, Result};

/// H3 packed-sequence modality IDs used by the transformer and pruned AdaLN path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum H3Modality {
    Video = 0,
    Text = 1,
    Audio = 2,
}

impl H3Modality {
    pub fn tag(self) -> i32 { self as i32 }
}

/// One already-projected modality segment. Hidden states are row-major BF16
/// [tokens, hidden_size], positions are H3 (time, height, width) FP32 triples,
/// and timesteps are per-token values in the scheduler's [0, 1] convention.
pub struct H3TokenSegment<'a> {
    pub modality: H3Modality,
    pub hidden_bf16: &'a [u16],
    pub timesteps: &'a [f32],
    pub positions: &'a [[f32; 3]],
    /// True for generated rows updated by the sampler; false for fixed conditions.
    pub scheduler_update: &'a [bool],
}

/// CPU-side packed H3 transformer input. This is intentionally downstream of
/// modality-specific encoders/projections: it does not pretend to tokenize text,
/// encode video/audio, or create task-specific latent embeddings.
#[derive(Clone, Debug)]
pub struct PackedH3Sequence {
    pub hidden_size: usize,
    pub tokens: usize,
    pub hidden_bf16: Vec<u16>,
    pub timesteps: Vec<f32>,
    pub modality_tags: Vec<i32>,
    pub positions: Vec<f32>,
    pub scheduler_update_mask: Vec<bool>,
}

impl PackedH3Sequence {
    /// Builds a scheduler row mask for one modality, excluding fixed condition rows.
    pub fn scheduler_mask_for_modality(&self, modality: H3Modality) -> Vec<bool> {
        (0..self.tokens)
            .map(|index| {
                self.modality_tags.get(index) == Some(&modality.tag()) &&
                    self.scheduler_update_mask.get(index) == Some(&true)
            })
            .collect()
    }

    pub fn pack(hidden_size: usize, segments: &[H3TokenSegment<'_>]) -> Result<Self> {
        if hidden_size == 0 || hidden_size > 8192 {
            return Err(anyhow!("H3 packed sequence hidden size must be in 1..=8192"));
        }
        if segments.is_empty() {
            return Err(anyhow!("H3 packed sequence requires at least one modality segment"));
        }

        let mut tokens = 0usize;
        for (index, segment) in segments.iter().enumerate() {
            let count = segment.timesteps.len();
            if count == 0 {
                return Err(anyhow!("H3 segment {index} is empty"));
            }
            if segment.positions.len() != count {
                return Err(anyhow!("H3 segment {index} has {} positions for {count} tokens", segment.positions.len()));
            }
            if segment.scheduler_update.len() != count {
                return Err(anyhow!("H3 segment {index} has {} scheduler flags for {count} tokens", segment.scheduler_update.len()));
            }
            let expected_hidden = count.checked_mul(hidden_size)
                .ok_or_else(|| anyhow!("H3 segment {index} hidden-state size overflow"))?;
            if segment.hidden_bf16.len() != expected_hidden {
                return Err(anyhow!("H3 segment {index} has {} BF16 values; expected {expected_hidden}", segment.hidden_bf16.len()));
            }
            if segment.timesteps.iter().any(|value| !value.is_finite() || !(0.0..=1.0).contains(value)) {
                return Err(anyhow!("H3 segment {index} timesteps must be finite values in [0,1]"));
            }
            if segment.positions.iter().flatten().any(|coordinate| !coordinate.is_finite()) {
                return Err(anyhow!("H3 segment {index} contains a non-finite (time, height, width) position"));
            }
            if segment.hidden_bf16.iter().any(|value| !f32::from_bits((*value as u32) << 16).is_finite()) {
                return Err(anyhow!("H3 segment {index} contains a non-finite BF16 hidden value"));
            }
            tokens = tokens.checked_add(count)
                .ok_or_else(|| anyhow!("H3 packed token count overflow"))?;
            if tokens > 32768 {
                return Err(anyhow!("H3 packed sequence supports at most 32768 tokens"));
            }
        }

        let hidden_values = tokens.checked_mul(hidden_size)
            .ok_or_else(|| anyhow!("H3 packed hidden-state size overflow"))?;
        let position_values = tokens.checked_mul(3)
            .ok_or_else(|| anyhow!("H3 packed position size overflow"))?;
        let mut hidden_bf16 = Vec::with_capacity(hidden_values);
        let mut timesteps = Vec::with_capacity(tokens);
        let mut modality_tags = Vec::with_capacity(tokens);
        let mut positions = Vec::with_capacity(position_values);
        let mut scheduler_update_mask = Vec::with_capacity(tokens);

        for segment in segments {
            hidden_bf16.extend_from_slice(segment.hidden_bf16);
            timesteps.extend_from_slice(segment.timesteps);
            modality_tags.extend(std::iter::repeat_n(segment.modality.tag(), segment.timesteps.len()));
            scheduler_update_mask.extend_from_slice(segment.scheduler_update);
            for position in segment.positions {
                positions.extend_from_slice(position);
            }
        }

        Ok(Self { hidden_size, tokens, hidden_bf16, timesteps, modality_tags, positions, scheduler_update_mask })
    }
}


/// Builds the no-reference FL2VA sequence positions in WanGP order:
/// text prefix, audio rows, then video rows. Coordinates remain FP32 because
/// H3's spatial axes are normalized and may legitimately be fractional or negative.
pub fn build_h3_positions(
    text_tokens: usize,
    video_frames: usize,
    latent_height: usize,
    latent_width: usize,
    patch_size: [usize; 3],
    audio_latents: usize,
) -> Result<Vec<[f32; 3]>> {
    const INTERP: f32 = 32.0;
    const FRAME_RESCALE: f32 = 5.0 / 3.0;
    const FRAME_PER_TOKEN: [f32; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
    if text_tokens == 0 || video_frames == 0 || latent_height == 0 || latent_width == 0 ||
        patch_size.iter().any(|v| *v == 0) || audio_latents == 0 ||
        video_frames % patch_size[0] != 0 || latent_height % patch_size[1] != 0 ||
        latent_width % patch_size[2] != 0 {
        return Err(anyhow!("H3 position geometry and text/audio/video lengths must be nonzero and patch-divisible"));
    }
    let grid_t = video_frames / patch_size[0];
    let grid_h = latent_height / patch_size[1];
    let grid_w = latent_width / patch_size[2];
    let sqrt_area = ((latent_height * latent_width) as f32).sqrt();
    let axis = |dimension: usize, patch: usize| -> Vec<f32> {
        let count = dimension / patch;
        let ratio = dimension as f32 / sqrt_area;
        let left = (1.0 - ratio) * 0.5;
        (0..count).map(|index| (left + ratio * index as f32 / count as f32) * INTERP).collect()
    };
    let height_axis = axis(latent_height, patch_size[1]);
    let width_axis = axis(latent_width, patch_size[2]);
    let mut positions = Vec::with_capacity(
        text_tokens + audio_latents * 2 + grid_t * grid_h * grid_w,
    );
    for token in 0..text_tokens {
        positions.push([token as f32, 0.0, 0.0]);
    }
    for stereo in 0..2 {
        for audio in 0..audio_latents {
            positions.push([
                text_tokens as f32 + audio as f32,
                0.0,
                if stereo == 0 { width_axis[0] } else { *width_axis.last().unwrap() },
            ]);
        }
    }
    let mut frame_time = text_tokens as f32;
    for frame in 0..grid_t {
        for &height in &height_axis {
            for &width in &width_axis {
                positions.push([frame_time, height, width]);
            }
        }
        frame_time += FRAME_RESCALE * FRAME_PER_TOKEN[frame % FRAME_PER_TOKEN.len()];
    }
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_modalities_in_order_with_per_token_metadata() {
        let video_hidden = [0x3f80, 0x4000, 0x4040, 0x4080];
        let text_hidden = [0x40a0, 0x40c0];
        let video_times = [0.2, 0.4];
        let text_times = [0.0];
        let video_positions = [[1.0f32, 2.0, 3.0], [1.0, 2.0, 4.0]];
        let text_positions = [[0.0f32, 0.0, 0.0]];
        let video_update = [true, false];
        let text_update = [false];
        let segments = [
            H3TokenSegment { modality: H3Modality::Video, hidden_bf16: &video_hidden, timesteps: &video_times, positions: &video_positions, scheduler_update: &video_update },
            H3TokenSegment { modality: H3Modality::Text, hidden_bf16: &text_hidden, timesteps: &text_times, positions: &text_positions, scheduler_update: &text_update },
        ];
        let packed = PackedH3Sequence::pack(2, &segments).unwrap();
        assert_eq!(packed.tokens, 3);
        assert_eq!(packed.hidden_bf16.as_slice(), &[0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0]);
        assert_eq!(packed.timesteps.as_slice(), &[0.2, 0.4, 0.0]);
        assert_eq!(packed.modality_tags.as_slice(), &[0, 0, 1]);
        assert_eq!(packed.positions.as_slice(), &[1.0, 2.0, 3.0, 1.0, 2.0, 4.0, 0.0, 0.0, 0.0]);
        assert_eq!(packed.scheduler_update_mask.as_slice(), &[true, false, false]);
        assert_eq!(packed.scheduler_mask_for_modality(H3Modality::Video).as_slice(), &[true, false, false]);
        assert_eq!(packed.scheduler_mask_for_modality(H3Modality::Text).as_slice(), &[false, false, false]);
    }

    #[test]
    fn rejects_inconsistent_segment_shapes_and_invalid_values() {
        let hidden = [0x3f80, 0x4000];
        let time = [0.5];
        let position = [[0.0f32, 0.0, 0.0]];
        let bad_shape = [H3TokenSegment { modality: H3Modality::Audio, hidden_bf16: &hidden, timesteps: &time, positions: &position, scheduler_update: &[false] }];
        assert!(PackedH3Sequence::pack(1, &bad_shape).is_err());

        let bad_mask = [H3TokenSegment {
            modality: H3Modality::Text,
            hidden_bf16: &hidden[..1],
            timesteps: &time,
            positions: &position,
            scheduler_update: &[],
        }];
        assert!(PackedH3Sequence::pack(1, &bad_mask).is_err());

        let nan_time = [f32::NAN];
        let bad_time = [H3TokenSegment { modality: H3Modality::Text, hidden_bf16: &hidden[..1], timesteps: &nan_time, positions: &position, scheduler_update: &[false] }];
        assert!(PackedH3Sequence::pack(1, &bad_time).is_err());

        let non_finite_position = [[0.0, f32::NAN, 0.0]];
        let bad_position = [H3TokenSegment { modality: H3Modality::Video, hidden_bf16: &hidden[..1], timesteps: &time, positions: &non_finite_position, scheduler_update: &[true] }];
        assert!(PackedH3Sequence::pack(1, &bad_position).is_err());

        let nan_bf16 = [0x7fc1u16];
        let bad_hidden = [H3TokenSegment { modality: H3Modality::Text, hidden_bf16: &nan_bf16, timesteps: &time, positions: &position, scheduler_update: &[false] }];
        assert!(PackedH3Sequence::pack(1, &bad_hidden).is_err());
    }

    #[test]
    fn accepts_sequences_beyond_the_old_reference_attention_limit() {
        let count=4097;
        let hidden=vec![0x3f80u16;count];let times=vec![0.5f32;count];
        let positions=vec![[0.0f32,0.0,0.0];count];let update=vec![true;count];
        let segment=[H3TokenSegment{modality:H3Modality::Video,hidden_bf16:&hidden,timesteps:&times,positions:&positions,scheduler_update:&update}];
        assert_eq!(PackedH3Sequence::pack(1,&segment).unwrap().tokens,count);
    }

    #[test]
    fn enforces_native_stack_token_limit() {
        let count=32769;
        let hidden=vec![0x3f80u16;count];let times=vec![0.5f32;count];
        let positions=vec![[0.0f32,0.0,0.0];count];let update=vec![true;count];
        let segment=[H3TokenSegment{modality:H3Modality::Video,hidden_bf16:&hidden,timesteps:&times,positions:&positions,scheduler_update:&update}];
        assert!(PackedH3Sequence::pack(1,&segment).is_err());
    }

    #[test]
    fn h3_positions_preserve_fractional_and_negative_spatial_axes() {
        let positions = build_h3_positions(2, 2, 32, 64, [1, 2, 2], 2).unwrap();
        assert_eq!(positions.len(), 2 + 4 + 2 * 16 * 32);
        assert_eq!(positions[0], [0.0, 0.0, 0.0]);
        assert_eq!(positions[1], [1.0, 0.0, 0.0]);
        assert!(positions[2][2] < 0.0);
        assert!(positions[2 + 4 + 1][1].fract() != 0.0);
        assert!((positions[2 + 4][0] - 2.0).abs() < 1e-6);
        assert!((positions[2 + 4 + 16 * 32][0] - (2.0 + 5.0 / 3.0)).abs() < 1e-5);
    }

}
