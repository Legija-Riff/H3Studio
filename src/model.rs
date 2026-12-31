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

    pub fn transformer_config_relative_path(self) -> &'static str {
        match self {
            Self::Fl2va => "transformer/config.json",
            Self::Ref2va => "transformer_ref/config.json",
        }
    }
}

impl ModelVariant {
    pub fn label(self) -> &'static str { match self { Self::Pruned20B => "Pruned 20B", Self::Original33B => "Original 33B" } }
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
        if root.get("_class_name").and_then(serde_json::Value::as_str) != Some("MiniMaxH3Transformer3DModel") {
            return Err(anyhow!("unsupported H3 transformer config class; expected MiniMaxH3Transformer3DModel"));
        }

        fn integer(root: &serde_json::Value, key: &str) -> Result<usize> {
            let value = root.get(key).and_then(serde_json::Value::as_u64)
                .ok_or_else(|| anyhow!("H3 transformer config is missing a nonnegative integer '{key}'"))?;
            usize::try_from(value).map_err(|_| anyhow!("H3 config value '{key}' exceeds addressable range"))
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
            ffn_dim: integer(&root, "ffn_dim")?,
            num_refiner_layers: integer(&root, "num_refiner_layers")?,
            in_channels: integer(&root, "in_channels")?,
            audio_in_channels: integer(&root, "audio_in_channels")?,
            patch_size,
            text_dim: integer(&root, "text_dim")?,
            freq_dim: integer(&root, "freq_dim")?,
            time_embed_hidden_dim: integer(&root, "time_embed_hidden_dim")?,
            time_embed_dim: integer(&root, "time_embed_dim")?,
            rope_freq_dim: integer(&root, "rope_freq_dim")?,
            rope_theta: positive_float(&root, "rope_theta")?,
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
        Self::load(&model_root.join(architecture.transformer_config_relative_path()))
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
    fn architecture_config_paths_are_task_specific() {
        assert_eq!(Architecture::Fl2va.transformer_config_relative_path(), "transformer/config.json");
        assert_eq!(Architecture::Ref2va.transformer_config_relative_path(), "transformer_ref/config.json");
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
    fn rejects_wrong_class_and_unsupported_patch_layout() {
        assert!(H3TransformerConfig::from_json(r#"{"_class_name":"Other"}"#).is_err());
        let unsupported = OFFICIAL_CONFIG.replace("[1,2,2]", "[1,1,1]");
        assert!(H3TransformerConfig::from_json(&unsupported).is_err());
        let unsupported_norm = OFFICIAL_CONFIG.replace("\"qk_norm_eps\":0.00001", "\"qk_norm_eps\":0.00002");
        assert!(H3TransformerConfig::from_json(&unsupported_norm).is_err());
    }
}
