use anyhow::{anyhow, Context, Result};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture { Fl2va, Ref2va }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelVariant { Pruned20B, Original33B }

impl Architecture {
    pub fn label(self) -> &'static str { match self { Self::Fl2va => "FL2VA", Self::Ref2va => "Ref2VA" } }
    pub fn id(self, variant: ModelVariant) -> &'static str {
        match (self, variant) {
            (Self::Fl2va, ModelVariant::Pruned20B) => "minimax_h3_fl2va_pruned",
            (Self::Fl2va, ModelVariant::Original33B) => "minimax_h3_fl2va",
            (Self::Ref2va, ModelVariant::Pruned20B) => "minimax_h3_ref2va_pruned",
            (Self::Ref2va, ModelVariant::Original33B) => "minimax_h3_ref2va",
        }
    }

    pub fn transformer_config_candidates(self) -> &'static [&'static str] {
        match self {
            Self::Fl2va => &["FL2VA/transformer/config.json", "transformer/config.json"],
            Self::Ref2va => &["Ref2VA/transformer/config.json", "transformer/config.json", "transformer_ref/config.json", "Ref2VA/transformer_ref/config.json"],
        }
    }
}

impl ModelVariant {
    pub fn label(self) -> &'static str { match self { Self::Pruned20B => "Pruned 20B", Self::Original33B => "Original 33B" } }
}

/// WanGP's checkpoint-to-model registry entry. These values mirror
/// minimax_h3_handler.py and the minimax_h3_fl2va/ref2va default model files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WanGpModelDefinition {
    pub architecture: Architecture,
    pub variant: ModelVariant,
    pub model_id: &'static str,
    pub display_name: &'static str,
    pub qkv_splitting: bool,
    pub qkv_layout: &'static str,
    pub vdn: bool,
    pub returns_audio: bool,
    pub fps: u32,
    pub text_encoder_folder: &'static str,
    pub text_encoder_variant: &'static str,
}

impl WanGpModelDefinition {
    pub fn from_checkpoint_path(path: &Path) -> Option<Self> {
        let name = path.file_name()?.to_str()?.to_ascii_lowercase();
        let (architecture, variant) = if name.contains("minimax-h3-fl2va-pruned_rank8_") {
            (Architecture::Fl2va, ModelVariant::Pruned20B)
        } else if name.contains("minimax-h3-ref2va-pruned_rank8_") {
            (Architecture::Ref2va, ModelVariant::Pruned20B)
        } else if name.contains("minimax-h3-fl2va_") {
            (Architecture::Fl2va, ModelVariant::Original33B)
        } else if name.contains("minimax-h3-ref2va_") {
            (Architecture::Ref2va, ModelVariant::Original33B)
        } else {
            return None;
        };
        if name.contains("image") || name.contains("vdn_module") { return None; }
        Some(Self {
            architecture,
            variant,
            model_id: architecture.id(variant),
            display_name: match (architecture, variant) {
                (Architecture::Fl2va, ModelVariant::Pruned20B) => "MiniMax H3 FL2VA Pruned 20B",
                (Architecture::Ref2va, ModelVariant::Pruned20B) => "MiniMax H3 Ref2VA Pruned 20B",
                (Architecture::Fl2va, ModelVariant::Original33B) => "MiniMax H3 FL2VA 33B",
                (Architecture::Ref2va, ModelVariant::Original33B) => "MiniMax H3 Ref2VA 33B",
            },
            // WanGP model_factory defaults: qkv_splitting=True, qkv_layout="interleaved".
            qkv_splitting: true,
            qkv_layout: "interleaved",
            // VDN is an explicit model-definition flag; a separate VDN file does
            // not silently turn it on for a base FL2VA/Ref2VA checkpoint.
            vdn: false,
            returns_audio: true,
            fps: 24,
            text_encoder_folder: "Qwen3-VL-32B-Instruct",
            text_encoder_variant: "int8",
        })
    }
}

/// Install the exact public H3 component configs into a private cache beside
/// the WanGP checkpoint directory. WanGP's model registry defines the task and
/// loading options; the official MiniMax-H3 repository supplies the component
/// architecture/latent-stat JSON consumed by the config validators.
pub fn ensure_official_configs(cache_root: &Path, architecture: Architecture) -> Result<()> {
    use std::time::Duration;

    let task = architecture.label();
    let files = [
        (format!("{task}/transformer/config.json"),
         format!("https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/{task}/transformer/config.json")),
        (format!("{task}/vae/config.json"),
         "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/vae/config.json".to_owned()),
        (format!("{task}/audio_vae/config.json"),
         "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/audio_vae/config.json".to_owned()),
    ];
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(45)).build();
    for (relative, url) in files {
        let destination = cache_root.join(&relative);
        if destination.is_file() { continue; }
        let response = agent.get(&url).call()
            .map_err(|error| anyhow!("downloading official H3 config {url}: {error}"))?;
        let body = response.into_string()
            .map_err(|error| anyhow!("reading official H3 config response {url}: {error}"))?;
        let parent = destination.parent().ok_or_else(|| anyhow!("invalid config cache path {}", destination.display()))?;
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        let temporary = destination.with_extension("json.download");
        std::fs::write(&temporary, body).with_context(|| format!("writing {}", temporary.display()))?;
        std::fs::rename(&temporary, &destination).with_context(|| format!("installing {}", destination.display()))?;
    }
    Ok(())
}

/// Validated subset of the official MiniMax-H3 transformer/config.json contract.
/// Unknown JSON keys are ignored, but every field consumed by the native runtime
/// is required and range-checked before it can configure a CUDA stack.
#[derive(Clone, Debug, PartialEq)]
pub struct H3TransformerConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub ffn_dim: usize,
    pub num_refiner_layers: usize,
    pub in_channels: usize,
    pub audio_in_channels: usize,
    pub patch_size: [usize; 3],
    pub text_dim: usize,
    pub freq_dim: usize,
    pub time_embed_hidden_dim: usize,
    pub time_embed_dim: usize,
    pub rope_freq_dim: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub final_norm_eps: f32,
}

impl H3TransformerConfig {
    pub fn from_json(source: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(source)
            .context("parsing MiniMax-H3 transformer config JSON")?;
        let class_name = root.get("_class_name").and_then(serde_json::Value::as_str).unwrap_or("");
        if class_name != "MiniMaxH3Transformer3DModel" && class_name != "MiniMaxH3DiTModel" {
            return Err(anyhow!("unsupported H3 transformer config class '{class_name}'; expected MiniMaxH3Transformer3DModel or MiniMaxH3DiTModel"));
        }

        fn integer(root: &serde_json::Value, key: &str) -> Result<usize> {
            let value = root.get(key).and_then(serde_json::Value::as_u64)
                .ok_or_else(|| anyhow!("H3 transformer config is missing a nonnegative integer '{key}'"))?;
            usize::try_from(value).map_err(|_| anyhow!("H3 config value '{key}' exceeds addressable range"))
        }
        fn integer_any(root: &serde_json::Value, keys: &[&str]) -> Result<usize> {
            for key in keys {
                if let Some(value) = root.get(*key).and_then(serde_json::Value::as_u64) {
                    return usize::try_from(value).map_err(|_| anyhow!("H3 config value '{key}' exceeds addressable range"));
                }
            }
            Err(anyhow!("H3 transformer config is missing required field (accepted names: {})", keys.join(", ")))
        }
        fn float_any(root: &serde_json::Value, keys: &[&str], default: Option<f32>) -> Result<f32> {
            for key in keys {
                if let Some(value) = root.get(*key).and_then(serde_json::Value::as_f64) {
                    let value = value as f32;
                    if !value.is_finite() || value <= 0.0 { return Err(anyhow!("H3 config value '{key}' must be finite and positive")); }
                    return Ok(value);
                }
            }
            default.ok_or_else(|| anyhow!("H3 transformer config is missing required field (accepted names: {})", keys.join(", ")))
        }
        fn positive_float(root: &serde_json::Value, key: &str) -> Result<f32> {
            let value = root.get(key).and_then(serde_json::Value::as_f64)
                .ok_or_else(|| anyhow!("H3 transformer config is missing numeric '{key}'"))? as f32;
            if !value.is_finite() || value <= 0.0 {
                return Err(anyhow!("H3 transformer config '{key}' must be finite and positive"));
            }
            Ok(value)
        }

        let patch_values = root.get("patch_size").and_then(serde_json::Value::as_array)
            .ok_or_else(|| anyhow!("H3 transformer config is missing patch_size array"))?;
        if patch_values.len() != 3 {
            return Err(anyhow!("H3 patch_size must contain exactly three values"));
        }
        let mut patch_size = [0usize; 3];
        for (index, value) in patch_values.iter().enumerate() {
            let raw = value.as_u64().ok_or_else(|| anyhow!("H3 patch_size[{index}] must be a nonnegative integer"))?;
            patch_size[index] = usize::try_from(raw).map_err(|_| anyhow!("H3 patch_size[{index}] exceeds addressable range"))?;
        }

        let config = Self {
            hidden_size: integer(&root, "hidden_size")?,
            num_layers: integer(&root, "num_layers")?,
            num_attention_heads: integer(&root, "num_attention_heads")?,
            attention_head_dim: integer(&root, "attention_head_dim")?,
            ffn_dim: integer_any(&root, &["ffn_dim", "ffn_hidden_size"])?,
            num_refiner_layers: integer_any(&root, &["num_refiner_layers", "token_refiner_num_layers"])?,
            in_channels: integer_any(&root, &["in_channels", "latents_dim"])?,
            audio_in_channels: integer_any(&root, &["audio_in_channels", "audio_latents_dim"])?,
            patch_size,
            text_dim: integer(&root, "text_dim")?,
            freq_dim: integer_any(&root, &["freq_dim", "timestep_input_dim"])?,
            time_embed_hidden_dim: integer_any(&root, &["time_embed_hidden_dim", "time_embed_hidden_size"])?,
            time_embed_dim: integer(&root, "time_embed_dim")?,
            rope_freq_dim: integer_any(&root, &["rope_freq_dim", "rope_inv_freq_len"])?,
            rope_theta: float_any(&root, &["rope_theta"], Some(10000.0))?,
            norm_eps: positive_float(&root, "norm_eps")?,
            qk_norm_eps: positive_float(&root, "qk_norm_eps")?,
            final_norm_eps: positive_float(&root, "final_norm_eps")?,
        };
        config.validate_supported()?;
        Ok(config)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let source = std::fs::read_to_string(path)
            .with_context(|| format!("reading H3 transformer config {}", path.display()))?;
        Self::from_json(&source).with_context(|| format!("validating H3 transformer config {}", path.display()))
    }

    pub fn load_for_architecture(model_root: &Path, architecture: Architecture) -> Result<Self> {
        let path = architecture.transformer_config_candidates().iter()
            .map(|relative| model_root.join(relative))
            .find(|candidate| candidate.is_file())
            .ok_or_else(|| anyhow!("no {} transformer config found under {} (checked: {})",
                architecture.label(), model_root.display(),
                architecture.transformer_config_candidates().join(", ")))?;
        Self::load(&path)
    }

    pub fn validate_supported(&self) -> Result<()> {
        if !(1..=8192).contains(&self.hidden_size) ||
            !(1..=50).contains(&self.num_layers) ||
            !(1..=56).contains(&self.num_attention_heads) ||
            self.attention_head_dim != 128 ||
            !(1..=14336).contains(&self.ffn_dim) ||
            self.num_refiner_layers != 2 ||
            self.in_channels != 24 || self.audio_in_channels != 32 ||
            self.patch_size != [1, 2, 2] ||
            self.text_dim != 5120 || self.freq_dim != 256 ||
            self.time_embed_hidden_dim == 0 || self.time_embed_dim == 0 ||
            self.rope_freq_dim != 16 || self.qk_norm_eps != self.norm_eps {
            return Err(anyhow!("transformer config is outside the currently supported MiniMax-H3 architecture"));
        }
        let attention_width = self.num_attention_heads.checked_mul(self.attention_head_dim)
            .ok_or_else(|| anyhow!("H3 attention width overflows addressable range"))?;
        if attention_width > 56 * 128 {
            return Err(anyhow!("H3 attention width exceeds the native CUDA implementation limit"));
        }
        Ok(())
    }
}

fn required_usize(root: &serde_json::Value, key: &str) -> Result<usize> {
    let value = root.get(key).and_then(serde_json::Value::as_u64)
        .ok_or_else(|| anyhow!("model config is missing nonnegative integer '{key}'"))?;
    usize::try_from(value).map_err(|_| anyhow!("model config value '{key}' exceeds addressable range"))
}

fn required_f32(root: &serde_json::Value, key: &str) -> Result<f32> {
    let value = root.get(key).and_then(serde_json::Value::as_f64)
        .ok_or_else(|| anyhow!("model config is missing numeric '{key}'"))? as f32;
    if !value.is_finite() { return Err(anyhow!("model config value '{key}' must be finite")); }
    Ok(value)
}

fn required_string(root: &serde_json::Value, key: &str) -> Result<String> {
    root.get(key).and_then(serde_json::Value::as_str).map(str::to_owned)
        .ok_or_else(|| anyhow!("model config is missing string '{key}'"))
}

fn required_usize_vec(root: &serde_json::Value, key: &str) -> Result<Vec<usize>> {
    let values = root.get(key).and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow!("model config is missing array '{key}'"))?;
    values.iter().enumerate().map(|(index, value)| {
        let raw = value.as_u64().ok_or_else(|| anyhow!("model config '{key}[{index}]' must be a nonnegative integer"))?;
        usize::try_from(raw).map_err(|_| anyhow!("model config '{key}[{index}]' exceeds addressable range"))
    }).collect()
}

fn required_f32_vec(root: &serde_json::Value, key: &str) -> Result<Vec<f32>> {
    let values = root.get(key).and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow!("model config is missing array '{key}'"))?;
    values.iter().enumerate().map(|(index, value)| {
        let raw = value.as_f64().ok_or_else(|| anyhow!("model config '{key}[{index}]' must be numeric"))? as f32;
        if !raw.is_finite() { return Err(anyhow!("model config '{key}[{index}]' must be finite")); }
        Ok(raw)
    }).collect()
}

fn apply_channel_latent_stats(
    values: &[f32],
    means: &[f32],
    stds: &[f32],
    batch_size: usize,
    denormalize: bool,
) -> Result<Vec<f32>> {
    if batch_size == 0 || means.is_empty() || means.len() != stds.len() ||
        values.len() % batch_size.checked_mul(means.len()).ok_or_else(|| anyhow!("latent normalization shape overflow"))? != 0 {
        return Err(anyhow!("latent values must be contiguous channel-first [batch, channels, ...] data"));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(anyhow!("latent values contain non-finite elements"));
    }
    let channels = means.len();
    let per_channel = values.len() / (batch_size * channels);
    if per_channel == 0 {
        return Err(anyhow!("latent tensor has no spatial/temporal elements"));
    }
    let mut output = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        let channel = (index / per_channel) % channels;
        let transformed = if denormalize {
            *value * stds[channel] + means[channel]
        } else {
            (*value - means[channel]) / stds[channel]
        };
        if !transformed.is_finite() {
            return Err(anyhow!("latent channel normalization produced a non-finite value"));
        }
        output.push(transformed);
    }
    Ok(output)
}

/// H3 visual VAE configuration, including the per-channel latent normalization
/// vectors. These values must come from the selected model's config, never defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct H3VisualVaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub spatial_downsample_factors: Vec<usize>,
    pub temporal_downsample_factors: Vec<usize>,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub spatial_padding_mode: String,
    pub decoder_num_layers: usize,
    pub decoder_num_attention_heads: usize,
    pub decoder_attention_head_dim: usize,
    pub decoder_num_register_tokens: usize,
    pub decoder_ffn_mult: usize,
    pub decoder_rope_theta: f32,
    pub decoder_rope_dim_ratio: f32,
    pub decoder_norm_eps: f32,
    pub clip_length: usize,
    pub token_drop: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl H3VisualVaeConfig {
    /// Converts pixel dimensions to the VAE's spatially compressed latent dimensions.
    pub fn latent_spatial_size(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        self.validate_supported()?;
        let factor = self.spatial_downsample_factors.iter().try_fold(1usize, |total, value| total.checked_mul(*value))
            .ok_or_else(|| anyhow!("visual VAE spatial compression overflow"))?;
        if height == 0 || width == 0 || height % factor != 0 || width % factor != 0 {
            return Err(anyhow!("video height and width must be nonzero multiples of the VAE spatial factor {factor}"));
        }
        Ok((height / factor, width / factor))
    }

    /// H3's temporal encoder maps 17*n+5 pixel frames to 5*n+2 latent frames.
    pub fn latent_frame_count(&self, pixel_frames: usize) -> Result<usize> {
        self.validate_supported()?;
        if pixel_frames < 5 || (pixel_frames - 5) % self.clip_length != 0 {
            return Err(anyhow!("H3 visual VAE frame count must follow 17*n+5 temporal chunk geometry"));
        }
        let chunks = (pixel_frames - 5) / self.clip_length;
        chunks.checked_mul(5).and_then(|value| value.checked_add(2))
            .ok_or_else(|| anyhow!("visual VAE latent frame count overflow"))
    }

    /// Normalizes channel-first [batch, 24, ...] VAE latents using the model's
    /// exact per-channel (latent - mean) / std convention.
    pub fn normalize_latents(&self, values: &[f32], batch_size: usize) -> Result<Vec<f32>> {
        self.validate_supported()?;
        apply_channel_latent_stats(values, &self.latents_mean, &self.latents_std, batch_size, false)
    }

    /// Reverses normalize_latents before decoding: latent * std + mean.
    pub fn denormalize_latents(&self, values: &[f32], batch_size: usize) -> Result<Vec<f32>> {
        self.validate_supported()?;
        apply_channel_latent_stats(values, &self.latents_mean, &self.latents_std, batch_size, true)
    }

    pub fn from_json(source: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(source).context("parsing H3 visual VAE config JSON")?;
        if root.get("_class_name").and_then(serde_json::Value::as_str) != Some("AutoencoderKLMiniMaxH3") {
            return Err(anyhow!("unsupported H3 visual VAE config class"));
        }
        let config = Self {
            in_channels: required_usize(&root, "in_channels")?,
            out_channels: required_usize(&root, "out_channels")?,
            latent_channels: required_usize(&root, "latent_channels")?,
            block_out_channels: required_usize_vec(&root, "block_out_channels")?,
            layers_per_block: required_usize(&root, "layers_per_block")?,
            spatial_downsample_factors: required_usize_vec(&root, "spatial_downsample_factors")?,
            temporal_downsample_factors: required_usize_vec(&root, "temporal_downsample_factors")?,
            norm_num_groups: required_usize(&root, "norm_num_groups")?,
            norm_eps: required_f32(&root, "norm_eps")?,
            spatial_padding_mode: required_string(&root, "spatial_padding_mode")?,
            decoder_num_layers: required_usize(&root, "decoder_num_layers")?,
            decoder_num_attention_heads: required_usize(&root, "decoder_num_attention_heads")?,
            decoder_attention_head_dim: required_usize(&root, "decoder_attention_head_dim")?,
            decoder_num_register_tokens: required_usize(&root, "decoder_num_register_tokens")?,
            decoder_ffn_mult: required_usize(&root, "decoder_ffn_mult")?,
            decoder_rope_theta: required_f32(&root, "decoder_rope_theta")?,
            decoder_rope_dim_ratio: required_f32(&root, "decoder_rope_dim_ratio")?,
            decoder_norm_eps: required_f32(&root, "decoder_norm_eps")?,
            clip_length: required_usize(&root, "clip_length")?,
            token_drop: required_usize(&root, "token_drop")?,
            latents_mean: required_f32_vec(&root, "latents_mean")?,
            latents_std: required_f32_vec(&root, "latents_std")?,
        };
        config.validate_supported()?;
        Ok(config)
    }

    pub fn load(model_root: &Path) -> Result<Self> {
        let path = ["visual_vae/config.json", "vae/config.json"].iter()
            .map(|relative| model_root.join(relative))
            .find(|candidate| candidate.is_file())
            .ok_or_else(|| anyhow!("visual VAE config not found under {} (expected visual_vae/config.json or vae/config.json)", model_root.display()))?;
        let source = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&source).with_context(|| format!("validating {}", path.display()))
    }

    pub fn validate_supported(&self) -> Result<()> {
        let spatial_factor = self.spatial_downsample_factors.iter().try_fold(1usize, |total, value| total.checked_mul(*value))
            .ok_or_else(|| anyhow!("H3 visual VAE spatial downsample product overflow"))?;
        let temporal_factor = self.temporal_downsample_factors.iter().try_fold(1usize, |total, value| total.checked_mul(*value))
            .ok_or_else(|| anyhow!("H3 visual VAE temporal downsample product overflow"))?;
        if self.in_channels != 3 || self.out_channels != 3 || self.latent_channels != 24 ||
            self.block_out_channels != vec![128, 256, 256, 512, 512, 1024] ||
            self.spatial_downsample_factors != vec![2, 2, 2, 2, 1, 1] ||
            self.temporal_downsample_factors != vec![1, 2, 2, 1, 1, 1] ||
            spatial_factor != 16 || temporal_factor != 4 ||
            self.layers_per_block != 2 || self.norm_num_groups != 32 ||
            self.spatial_padding_mode != "reflect" ||
            self.decoder_num_layers != 36 || self.decoder_num_attention_heads != 32 ||
            self.decoder_attention_head_dim != 64 || self.decoder_num_register_tokens != 4 ||
            self.decoder_ffn_mult != 4 || self.clip_length != 17 || self.token_drop != 3 ||
            !self.norm_eps.is_finite() || self.norm_eps <= 0.0 ||
            !self.decoder_norm_eps.is_finite() || self.decoder_norm_eps <= 0.0 ||
            !self.decoder_rope_theta.is_finite() || self.decoder_rope_theta <= 0.0 ||
            !self.decoder_rope_dim_ratio.is_finite() || !(0.0..=1.0).contains(&self.decoder_rope_dim_ratio) ||
            self.clip_length == 0 || self.latents_mean.len() != 24 || self.latents_std.len() != 24 ||
            self.latents_mean.iter().any(|value| !value.is_finite()) ||
            self.latents_std.iter().any(|value| !value.is_finite() || *value <= 0.0) {
            return Err(anyhow!("visual VAE config is outside the supported MiniMax-H3 architecture"));
        }
        Ok(())
    }
}

/// H3 audio VAE configuration, including the per-channel latent normalization vectors.
#[derive(Clone, Debug, PartialEq)]
pub struct H3AudioVaeConfig {
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub latent_dim: usize,
    pub latent_channels: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub decoder_kernel_sizes: Vec<usize>,
    pub num_attention_heads: usize,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub sampling_rate: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl H3AudioVaeConfig {
    /// Audio VAE temporal compression is the product of encoder rates (800 samples).
    pub fn latent_frame_count(&self, audio_samples: usize) -> Result<usize> {
        self.validate_supported()?;
        let hop = self.encoder_rates.iter().try_fold(1usize, |total, value| total.checked_mul(*value))
            .ok_or_else(|| anyhow!("audio VAE hop length overflow"))?;
        if audio_samples == 0 || audio_samples % hop != 0 {
            return Err(anyhow!("H3 audio sample count must be a nonzero multiple of the {hop}-sample VAE hop"));
        }
        Ok(audio_samples / hop)
    }

    pub fn audio_samples_for_latent_frames(&self, latent_frames: usize) -> Result<usize> {
        self.validate_supported()?;
        if latent_frames == 0 {
            return Err(anyhow!("H3 audio latent frame count must be nonzero"));
        }
        let hop = self.encoder_rates.iter().try_fold(1usize, |total, value| total.checked_mul(*value))
            .ok_or_else(|| anyhow!("audio VAE hop length overflow"))?;
        latent_frames.checked_mul(hop).ok_or_else(|| anyhow!("audio sample count overflow"))
    }

    /// Normalizes channel-first [batch, 32, ...] audio latents using the
    /// model's exact per-channel (latent - mean) / std convention.
    pub fn normalize_latents(&self, values: &[f32], batch_size: usize) -> Result<Vec<f32>> {
        self.validate_supported()?;
        apply_channel_latent_stats(values, &self.latents_mean, &self.latents_std, batch_size, false)
    }

    /// Reverses normalize_latents before decoding: latent * std + mean.
    pub fn denormalize_latents(&self, values: &[f32], batch_size: usize) -> Result<Vec<f32>> {
        self.validate_supported()?;
        apply_channel_latent_stats(values, &self.latents_mean, &self.latents_std, batch_size, true)
    }

    pub fn from_json(source: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(source).context("parsing H3 audio VAE config JSON")?;
        if root.get("_class_name").and_then(serde_json::Value::as_str) != Some("AutoencoderKLMiniMaxH3Audio") {
            return Err(anyhow!("unsupported H3 audio VAE config class"));
        }
        let dilation_values = root.get("resblock_dilation_sizes").and_then(serde_json::Value::as_array)
            .ok_or_else(|| anyhow!("H3 audio VAE config is missing resblock_dilation_sizes"))?;
        let resblock_dilation_sizes = dilation_values.iter().enumerate().map(|(row, values)| {
            let values = values.as_array().ok_or_else(|| anyhow!("resblock_dilation_sizes[{row}] must be an array"))?;
            values.iter().enumerate().map(|(column, value)| {
                let raw = value.as_u64().ok_or_else(|| anyhow!("resblock_dilation_sizes[{row}][{column}] must be a nonnegative integer"))?;
                usize::try_from(raw).map_err(|_| anyhow!("resblock dilation value exceeds addressable range"))
            }).collect::<Result<Vec<_>>>()
        }).collect::<Result<Vec<_>>>()?;
        let config = Self {
            encoder_dim: required_usize(&root, "encoder_dim")?,
            encoder_rates: required_usize_vec(&root, "encoder_rates")?,
            latent_dim: required_usize(&root, "latent_dim")?,
            latent_channels: required_usize(&root, "latent_channels")?,
            decoder_dim: required_usize(&root, "decoder_dim")?,
            decoder_rates: required_usize_vec(&root, "decoder_rates")?,
            decoder_kernel_sizes: required_usize_vec(&root, "decoder_kernel_sizes")?,
            num_attention_heads: required_usize(&root, "num_attention_heads")?,
            resblock_kernel_sizes: required_usize_vec(&root, "resblock_kernel_sizes")?,
            resblock_dilation_sizes,
            sampling_rate: required_usize(&root, "sampling_rate")?,
            latents_mean: required_f32_vec(&root, "latents_mean")?,
            latents_std: required_f32_vec(&root, "latents_std")?,
        };
        config.validate_supported()?;
        Ok(config)
    }

    pub fn load(model_root: &Path) -> Result<Self> {
        let path = model_root.join("audio_vae/config.json");
        let source = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&source).with_context(|| format!("validating {}", path.display()))
    }

    pub fn validate_supported(&self) -> Result<()> {
        if self.encoder_dim != 64 || self.encoder_rates != vec![2, 4, 4, 5, 5] ||
            self.latent_dim != 2048 || self.latent_channels != 32 || self.decoder_dim != 1024 ||
            self.decoder_rates != vec![5, 5, 2, 2, 2, 2, 2] ||
            self.decoder_kernel_sizes != vec![9, 9, 4, 4, 4, 4, 4] ||
            self.num_attention_heads != 8 ||
            self.resblock_kernel_sizes != vec![3, 7, 11] ||
            self.resblock_dilation_sizes != vec![vec![1, 3, 5]; 3] ||
            self.sampling_rate != 32000 ||
            self.latents_mean.len() != 32 || self.latents_std.len() != 32 ||
            self.latents_mean.iter().any(|value| !value.is_finite()) ||
            self.latents_std.iter().any(|value| !value.is_finite() || *value <= 0.0) {
            return Err(anyhow!("audio VAE config is outside the supported MiniMax-H3 architecture"));
        }
        Ok(())
    }
}

/// Complete public H3 component configuration set for one selected task.
/// FL2VA and Ref2VA use task-specific transformer config paths; both share the
/// published visual/audio VAE config directories in the official model layout.
#[derive(Clone, Debug, PartialEq)]
pub struct H3ModelConfigBundle {
    pub transformer: H3TransformerConfig,
    pub visual_vae: H3VisualVaeConfig,
    pub audio_vae: H3AudioVaeConfig,
}

impl H3ModelConfigBundle {
    pub fn load(model_root: &Path, architecture: Architecture) -> Result<Self> {
        let bundle = Self {
            transformer: H3TransformerConfig::load_for_architecture(model_root, architecture)?,
            visual_vae: H3VisualVaeConfig::load(model_root)?,
            audio_vae: H3AudioVaeConfig::load(model_root)?,
        };
        bundle.validate()?;
        Ok(bundle)
    }

    pub fn validate(&self) -> Result<()> {
        self.transformer.validate_supported()?;
        self.visual_vae.validate_supported()?;
        self.audio_vae.validate_supported()?;
        if self.transformer.in_channels != self.visual_vae.latent_channels {
            return Err(anyhow!(
                "H3 transformer video input has {} channels but visual VAE emits {}",
                self.transformer.in_channels, self.visual_vae.latent_channels,
            ));
        }
        if self.transformer.audio_in_channels != self.audio_vae.latent_channels {
            return Err(anyhow!(
                "H3 transformer audio input has {} channels but audio VAE emits {}",
                self.transformer.audio_in_channels, self.audio_vae.latent_channels,
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFFICIAL_CONFIG: &str = r#"{
        "_class_name":"MiniMaxH3Transformer3DModel",
        "num_attention_heads":56,
        "attention_head_dim":128,
        "hidden_size":5376,
        "num_layers":50,
        "num_refiner_layers":2,
        "ffn_dim":14336,
        "in_channels":24,
        "audio_in_channels":32,
        "patch_size":[1,2,2],
        "text_dim":5120,
        "freq_dim":256,
        "time_embed_hidden_dim":5376,
        "time_embed_dim":2688,
        "rope_freq_dim":16,
        "rope_theta":10000.0,
        "norm_eps":0.00001,
        "qk_norm_eps":0.00001,
        "final_norm_eps":0.00001
    }"#;

    #[test]
    fn architecture_ids_are_exact() {
        assert_eq!(Architecture::Fl2va.id(ModelVariant::Pruned20B), "minimax_h3_fl2va_pruned");
        assert_eq!(Architecture::Fl2va.id(ModelVariant::Original33B), "minimax_h3_fl2va");
        assert_eq!(Architecture::Ref2va.id(ModelVariant::Pruned20B), "minimax_h3_ref2va_pruned");
        assert_eq!(Architecture::Ref2va.id(ModelVariant::Original33B), "minimax_h3_ref2va");
    }

    #[test]
    fn architecture_config_paths_cover_official_and_wangp_layouts() {
        let fl2va = Architecture::Fl2va.transformer_config_candidates();
        assert!(fl2va.contains(&"FL2VA/transformer/config.json"));
        assert!(fl2va.contains(&"transformer/config.json"));
        let ref2va = Architecture::Ref2va.transformer_config_candidates();
        assert!(ref2va.contains(&"Ref2VA/transformer/config.json"));
        assert!(ref2va.contains(&"transformer/config.json"));
        assert!(ref2va.contains(&"transformer_ref/config.json"));
    }

    #[test]
    fn parses_official_transformer_config_contract() {
        let config = H3TransformerConfig::from_json(OFFICIAL_CONFIG).unwrap();
        assert_eq!(config.hidden_size, 5376);
        assert_eq!(config.num_layers, 50);
        assert_eq!(config.num_attention_heads * config.attention_head_dim, 7168);
        assert_eq!(config.ffn_dim, 14336);
        assert_eq!(config.patch_size, [1, 2, 2]);
        assert_eq!(config.rope_theta, 10000.0);
    }

    #[test]
    fn parses_wangp_legacy_dit_config_schema() {
        let source = r#"{
            "_class_name":"MiniMaxH3DiTModel",
            "num_attention_heads":56,
            "attention_head_dim":128,
            "hidden_size":5376,
            "num_layers":50,
            "token_refiner_num_layers":2,
            "ffn_hidden_size":14336,
            "latents_dim":24,
            "audio_latents_dim":32,
            "patch_size":[1,2,2],
            "text_dim":5120,
            "timestep_input_dim":256,
            "time_embed_hidden_size":5376,
            "time_embed_dim":2688,
            "rope_inv_freq_len":16,
            "norm_eps":0.00001,
            "qk_norm_eps":0.00001,
            "final_norm_eps":0.00001
        }"#;
        let config = H3TransformerConfig::from_json(source).unwrap();
        assert_eq!(config.hidden_size, 5376);
        assert_eq!(config.ffn_dim, 14336);
        assert_eq!(config.in_channels, 24);
        assert_eq!(config.audio_in_channels, 32);
        assert_eq!(config.rope_theta, 10000.0);
    }

    #[test]
    fn wangp_registry_maps_pruned_int8_convrot_checkpoint() {
        let path = Path::new("H:/Tools/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors");
        let definition = WanGpModelDefinition::from_checkpoint_path(path).unwrap();
        assert_eq!(definition.model_id, "minimax_h3_fl2va_pruned");
        assert_eq!(definition.variant, ModelVariant::Pruned20B);
        assert_eq!(definition.qkv_layout, "interleaved");
        assert!(definition.qkv_splitting);
        assert!(!definition.vdn);
    }

    #[test]
    fn parses_and_validates_h3_visual_vae_latent_statistics() {
        let source = serde_json::json!({
            "_class_name":"AutoencoderKLMiniMaxH3",
            "in_channels":3, "out_channels":3, "latent_channels":24,
            "block_out_channels":[128,256,256,512,512,1024],
            "layers_per_block":2,
            "spatial_downsample_factors":[2,2,2,2,1,1],
            "temporal_downsample_factors":[1,2,2,1,1,1],
            "norm_num_groups":32, "norm_eps":0.000001,
            "spatial_padding_mode":"reflect",
            "decoder_num_layers":36, "decoder_num_attention_heads":32,
            "decoder_attention_head_dim":64, "decoder_num_register_tokens":4,
            "decoder_ffn_mult":4, "decoder_rope_theta":100.0,
            "decoder_rope_dim_ratio":0.75, "decoder_norm_eps":0.00001,
            "clip_length":17, "token_drop":3,
            "latents_mean":vec![0.0;24], "latents_std":vec![1.0;24]
        }).to_string();
        let mut config = H3VisualVaeConfig::from_json(&source).unwrap();
        assert_eq!(config.latent_spatial_size(512, 768).unwrap(), (32, 48));
        assert_eq!(config.latent_frame_count(124).unwrap(), 37);
        assert!(config.latent_frame_count(123).is_err());
        assert_eq!(config.latents_mean.len(), 24);
        assert_eq!(config.latents_std, vec![1.0;24]);
        config.latents_mean[0] = 1.0;
        config.latents_std[0] = 2.0;
        let mut latent = vec![0.0f32; 48];
        latent[0] = 5.0;
        latent[1] = 7.0;
        latent[2] = 10.0;
        let normalized = config.normalize_latents(&latent, 1).unwrap();
        assert_eq!(&normalized[..3], &[2.0, 3.0, 10.0]);
        let restored = config.denormalize_latents(&normalized, 1).unwrap();
        assert_eq!(restored, latent);
        assert!(config.normalize_latents(&latent, 0).is_err());

        let mut batched = vec![0.0f32; 96];
        batched[0] = 5.0;
        batched[1] = 7.0;
        batched[48] = 9.0;
        batched[49] = 11.0;
        let batched_normalized = config.normalize_latents(&batched, 2).unwrap();
        assert_eq!(&batched_normalized[..2], &[2.0, 3.0]);
        assert_eq!(&batched_normalized[48..50], &[4.0, 5.0]);
    }

    #[test]
    fn parses_and_validates_h3_audio_vae_latent_statistics() {
        let source = serde_json::json!({
            "_class_name":"AutoencoderKLMiniMaxH3Audio",
            "encoder_dim":64, "encoder_rates":[2,4,4,5,5],
            "latent_dim":2048, "latent_channels":32, "decoder_dim":1024,
            "decoder_rates":[5,5,2,2,2,2,2],
            "decoder_kernel_sizes":[9,9,4,4,4,4,4],
            "num_attention_heads":8, "resblock_kernel_sizes":[3,7,11],
            "resblock_dilation_sizes":[[1,3,5],[1,3,5],[1,3,5]],
            "sampling_rate":32000,
            "latents_mean":vec![0.0;32], "latents_std":vec![1.0;32]
        }).to_string();
        let mut config = H3AudioVaeConfig::from_json(&source).unwrap();
        assert_eq!(config.latent_frame_count(32_000).unwrap(), 40);
        assert_eq!(config.audio_samples_for_latent_frames(40).unwrap(), 32_000);
        assert!(config.latent_frame_count(31_999).is_err());
        assert_eq!(config.latents_mean.len(), 32);
        assert_eq!(config.latents_std, vec![1.0;32]);
        config.latents_mean[0] = 0.5;
        config.latents_std[0] = 2.0;
        let mut latent = vec![0.0f32; 64];
        latent[0] = 2.0;
        latent[1] = 4.0;
        latent[2] = 6.0;
        let normalized = config.normalize_latents(&latent, 1).unwrap();
        assert_eq!(&normalized[..3], &[0.75, 1.75, 6.0]);
        assert_eq!(config.denormalize_latents(&normalized, 1).unwrap(), latent);
    }

    #[test]
    fn rejects_wrong_class_and_unsupported_patch_layout() {
        assert!(H3TransformerConfig::from_json(r#"{"_class_name":"Other"}"#).is_err());
        let unsupported = OFFICIAL_CONFIG.replace("[1,2,2]", "[1,1,1]");
        assert!(H3TransformerConfig::from_json(&unsupported).is_err());
        let unsupported_norm = OFFICIAL_CONFIG.replace("\"qk_norm_eps\":0.00001", "\"qk_norm_eps\":0.00002");
        assert!(H3TransformerConfig::from_json(&unsupported_norm).is_err());
    }
}
