#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod dtype;
mod checkpoint;
mod model;
mod safetensors;
mod native_cuda;
pub mod packing;
pub mod scheduler;

use eframe::egui;
use model::{Architecture, ModelVariant};
use std::path::PathBuf;

struct H3Studio {
    architecture: Architecture,
    variant: ModelVariant,
    checkpoint: Option<PathBuf>,
    checkpoint_report: String,
    model_root: Option<PathBuf>,
    model_config_architecture: Option<Architecture>,
    model_config_report: String,
    model_configs: Option<model::H3ModelConfigBundle>,
    mapped_checkpoint: Option<safetensors::MappedSafetensorsSet>,
    native_cuda: Option<native_cuda::NativeCuda>,
    cuda_report: String,
    gpu_memory_report: String,
    cuda_test_report: String,
    tensor_test_report: String,
    bf16_test_report: String,
    rmsnorm_test_report: String,
    swiglu_test_report: String,
    rope_test_report: String,
    attention_test_report: String,
    linear_test_report: String,
    block_test_report: String,
    adaln_test_report: String,
    tensor_name: String,
    uploaded_tensor: Option<native_cuda::DeviceTensor>,
    upload_report: String,
}

impl Default for H3Studio {
    fn default() -> Self {
        let (native_cuda, cuda_report) = match native_cuda::NativeCuda::load() {
            Ok(runtime) => {
                let report = runtime.report().to_owned();
                (Some(runtime), report)
            }
            Err(error) => (None, format!("Native CUDA backend unavailable: {error:#}")),
        };
        let gpu_memory_report = if let Some(runtime) = native_cuda.as_ref() {
            match runtime.memory_info(0) {
                Ok((free, total)) => format!("GPU 0 memory: {:.2} GiB free / {:.2} GiB total", free as f64 / 1_073_741_824.0, total as f64 / 1_073_741_824.0),
                Err(error) => format!("GPU memory query failed: {error:#}"),
            }
        } else { "CUDA memory unavailable.".to_owned() };
        Self {
            architecture: Architecture::Fl2va,
            variant: ModelVariant::Pruned20B,
            checkpoint: None,
            checkpoint_report: "No checkpoint inspected.".to_owned(),
            model_root: None,
            model_config_architecture: None,
            model_config_report: "No official H3 model configuration loaded.".to_owned(),
            model_configs: None,
            mapped_checkpoint: None,
            native_cuda,
            cuda_report,
            gpu_memory_report,
            cuda_test_report: "cuBLAS self-test has not been run.".to_owned(),
            tensor_test_report: "Tensor upload/GEMM/download test has not been run.".to_owned(),
            bf16_test_report: "BF16 Tensor Core GEMM test has not been run.".to_owned(),
            rmsnorm_test_report: "BF16 RMSNorm test has not been run.".to_owned(),
            swiglu_test_report: "BF16 SwiGLU test has not been run.".to_owned(),
            rope_test_report: "H3 three-axis RoPE test has not been run.".to_owned(),
            attention_test_report: "Packed BF16 attention test has not been run.".to_owned(),
            linear_test_report: "BF16 PyTorch Linear test has not been run.".to_owned(),
            block_test_report: "Native H3 transformer block smoke test has not been run.".to_owned(),
            adaln_test_report: "Pruned H3 AdaLN table test has not been run.".to_owned(),
            tensor_name: String::new(),
            uploaded_tensor: None,
            upload_report: "No checkpoint tensor uploaded.".to_owned(),
        }
    }
}

impl H3Studio {
    fn is_h3_model_root(path: &std::path::Path) -> bool {
        (path.join("visual_vae/config.json").is_file() || path.join("vae/config.json").is_file())
            && path.join("audio_vae/config.json").is_file()
    }

    fn resolve_checkpoint_selection(
        selected: &std::path::Path,
        architecture: Architecture,
    ) -> (PathBuf, Option<PathBuf>) {
        if selected.is_dir() {
            for relative in architecture.transformer_config_candidates() {
                let config = selected.join(relative);
                if config.is_file() {
                    if let Some(component_dir) = config.parent() {
                        return (component_dir.to_path_buf(), Some(selected.to_path_buf()));
                    }
                }
            }
            if selected.join("config.json").is_file() {
                let component_name = selected.file_name().and_then(std::ffi::OsStr::to_str).unwrap_or("");
                let expected = match architecture { Architecture::Fl2va => component_name == "transformer", Architecture::Ref2va => component_name == "transformer" || component_name == "transformer_ref" };
                if expected {
                    if let Some(root) = selected.parent() {
                        if Self::is_h3_model_root(root) {
                            return (selected.to_path_buf(), Some(root.to_path_buf()));
                        }
                    }
                }
            }
        } else if selected.is_file() {
            if let Some(component_dir) = selected.parent() {
                if component_dir.join("config.json").is_file() {
                    if let Some(root) = component_dir.parent() {
                        if Self::is_h3_model_root(root) {
                            return (selected.to_path_buf(), Some(root.to_path_buf()));
                        }
                    }
                }
            }
        }
        (selected.to_path_buf(), None)
    }

    fn checkpoint_stack_compatibility(mapped: &safetensors::MappedSafetensorsSet) -> String {
        let has = |suffix: &str| mapped.find_unique_tensor_suffix(suffix).is_ok();
        let has_pruned_blocks = has("blocks.0.norm1.weight");
        let has_pruned_adaln = has("blocks.0.adaln_proj.linear.weight") && has("blocks.0.adaln_proj.linear.bias");
        let has_adaln_table = has("adaln_t_table");
        let has_diffusers_blocks = has("transformer_blocks.0.norm1.weight");
        let has_wan_h3_anchors = has("video_patch_proj.weight") && has("time_embedder.proj_in.weight")
            && has("token_refiner.blocks.0.norm1.weight");
        if has_pruned_blocks && has_pruned_adaln && has_adaln_table {
            "WAN-GP PRUNED H3 CHECKPOINT — native pruned transformer key layout and shared AdaLN curve table detected.".to_owned()
        } else if has_pruned_blocks && !has_adaln_table {
            "H3 TRANSFORMER DETECTED — block layout is present, but the shared pruned AdaLN curve table is missing.".to_owned()
        } else if has_diffusers_blocks {
            "DIFFUSERS H3 TRANSFORMER DETECTED — valid H3 naming layout. This build's native block loader currently requires the WanGP pruned blocks.* layout.".to_owned()
        } else if has_wan_h3_anchors {
            "WAN-GP H3 CHECKPOINT DETECTED — video projection, timestep embedder and token refiner found; block key layout needs conversion/preflight.".to_owned()
        } else if has("time_embedder.proj_in.weight") || has("video_patch_proj.weight") || has("audio_patch_proj.weight") {
            "PARTIAL H3 COMPONENT DETECTED — some H3 transformer anchors were found, but the selected file/folder is incomplete or uses an unsupported checkpoint layout.".to_owned()
        } else {
            "SAFETENSORS VALIDATED — file structure is valid, but no known H3 transformer anchors were found. Select the transformer checkpoint, not a VAE or text encoder.".to_owned()
        }
    }

    fn reload_model_configs(&mut self) {
        let Some(root) = self.model_root.as_ref() else {
            self.model_configs = None;
            self.model_config_architecture = None;
            self.model_config_report = "No official H3 model root detected; transformer/VAE configs were not loaded.".to_owned();
            return;
        };
        match model::H3ModelConfigBundle::load(root, self.architecture) {
            Ok(configs) => {
                self.model_config_report = format!(
                    "H3 CONFIGS VALIDATED — {}\nTransformer: {} layers, hidden {}, {} heads × {}, FFN {}\nVisual VAE: {} latent channels, {} mean/std values\nAudio VAE: {} latent channels, {} mean/std values at {} Hz",
                    self.architecture.label(),
                    configs.transformer.num_layers,
                    configs.transformer.hidden_size,
                    configs.transformer.num_attention_heads,
                    configs.transformer.attention_head_dim,
                    configs.transformer.ffn_dim,
                    configs.visual_vae.latent_channels,
                    configs.visual_vae.latents_mean.len(),
                    configs.audio_vae.latent_channels,
                    configs.audio_vae.latents_mean.len(),
                    configs.audio_vae.sampling_rate,
                );
                self.model_configs = Some(configs);
                self.model_config_architecture = Some(self.architecture);
            }
            Err(error) => {
                self.model_config_report = format!("H3 MODEL CONFIG INVALID — {error:#}");
                self.model_configs = None;
                self.model_config_architecture = Some(self.architecture);
            }
        }
    }

    fn open_checkpoint(&mut self, selected: PathBuf) {
        let (checkpoint_path, model_root) = Self::resolve_checkpoint_selection(&selected, self.architecture);
        self.model_root = model_root;
        self.reload_model_configs();
        match safetensors::MappedSafetensorsSet::open(&checkpoint_path) {
            Ok(mapped) => {
                let compatibility = Self::checkpoint_stack_compatibility(&mapped);
                let component_report = if compatibility.starts_with("WAN-GP PRUNED H3 CHECKPOINT") {
                    match self.model_configs.as_ref() {
                        Some(configs) => checkpoint::validate_pruned_h3_components(&mapped, &configs.transformer)
                            .unwrap_or_else(|error| format!("PRUNED H3 COMPONENT PREFLIGHT FAILED — {error:#}")),
                        None => "Component preflight skipped: select the official H3 model root so its transformer config is available.".to_owned(),
                    }
                } else {
                    "Component preflight not applicable to this checkpoint layout.".to_owned()
                };
                self.checkpoint_report = format!(
                    "VALIDATED + MEMORY-MAPPED\nSource: {}\nMapped component: {}\n{} tensors across {} shard(s)\n{}\n{}\n{}\nPayload pages are loaded by Windows on demand; no full-checkpoint RAM copy.",
                    selected.display(), checkpoint_path.display(),
                    mapped.tensor_count(), mapped.shard_count(), mapped.summary(),
                    compatibility, component_report
                );
                self.mapped_checkpoint = Some(mapped);
                self.uploaded_tensor = None;
                self.upload_report = "No checkpoint tensor uploaded.".to_owned();
                self.checkpoint = Some(selected);
            }
            Err(error) => {
                self.checkpoint_report = format!("INVALID CHECKPOINT\n{}\n{error:#}", checkpoint_path.display());
                self.mapped_checkpoint = None;
                self.uploaded_tensor = None;
                self.upload_report = "No checkpoint tensor uploaded.".to_owned();
                self.checkpoint = None;
            }
        }
    }
}

#[cfg(test)]
mod model_root_selection_tests {
    use super::*;

    #[test]
    fn transformer_component_selection_matches_pipeline() {
        assert!(H3Studio::is_expected_transformer_component(
            std::path::Path::new("transformer"), Architecture::Fl2va,
        ));
        assert!(!H3Studio::is_expected_transformer_component(
            std::path::Path::new("transformer_ref"), Architecture::Fl2va,
        ));
        assert!(H3Studio::is_expected_transformer_component(
            std::path::Path::new("transformer_ref"), Architecture::Ref2va,
        ));
        assert!(!H3Studio::is_expected_transformer_component(
            std::path::Path::new("transformer"), Architecture::Ref2va,
        ));
    }
}

impl eframe::App for H3Studio {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("H3 Studio");
            ui.label("Native Windows model manager — FL2VA / Ref2VA");
            ui.separator();

            ui.horizontal(|ui| {
                ui.label("Pipeline:");
                egui::ComboBox::from_id_salt("architecture")
                    .selected_text(self.architecture.label())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.architecture, Architecture::Fl2va, "FL2VA");
                        ui.selectable_value(&mut self.architecture, Architecture::Ref2va, "Ref2VA");
                    });
            });
            if self.model_root.is_some() && self.model_config_architecture != Some(self.architecture) {
                if let Some(root) = self.model_root.clone() {
                    self.open_checkpoint(root);
                }
            }
            ui.horizontal(|ui| {
                ui.label("Model:");
                egui::ComboBox::from_id_salt("variant")
                    .selected_text(self.variant.label())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.variant, ModelVariant::Pruned20B, "Pruned 20B");
                        ui.selectable_value(&mut self.variant, ModelVariant::Original33B, "Original 33B");
                    });
            });
            ui.label(format!("Architecture ID: {}", self.architecture.id(self.variant)));
            ui.separator();

            ui.horizontal(|ui| {
                if ui.button("Select Safetensors file").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Safetensors", &["safetensors", "sft"]).pick_file() {
                        self.open_checkpoint(path);
                    }
                }
                if ui.button("Select sharded checkpoint folder").clicked() {
                    if let Some(path) = rfd::FileDialog::new().pick_folder() {
                        self.open_checkpoint(path);
                    }
                }
            });
            if let Some(path) = &self.checkpoint {
                ui.label(path.display().to_string());
            }
            if let Some(mapped) = &self.mapped_checkpoint {
                ui.label(format!("Mapped tensors available on demand: {}", mapped.tensor_count()));
            }
            ui.add(egui::TextEdit::multiline(&mut self.checkpoint_report).desired_rows(5).interactive(false));
            ui.add(egui::TextEdit::multiline(&mut self.model_config_report).desired_rows(4).interactive(false));
            if self.model_configs.is_some() {
                ui.label("Official transformer, visual VAE and audio VAE configs are loaded and validated.");
            }
            if let Some(mapped) = &self.mapped_checkpoint {
                ui.separator();
                ui.heading("Checkpoint tensor transfer");
                ui.label(format!("Example tensor names: {}", mapped.tensor_names().take(6).collect::<Vec<_>>().join(", ")));
                ui.horizontal(|ui| {
                    ui.label("Tensor name:");
                    ui.text_edit_singleline(&mut self.tensor_name);
                    if ui.add_enabled(self.native_cuda.is_some() && !self.tensor_name.is_empty(), egui::Button::new("Upload BF16 tensor to GPU")).clicked() {
                        match self.native_cuda.as_ref().expect("button requires CUDA runtime").upload_bf16_tensor(mapped, &self.tensor_name, 0) {
                            Ok(tensor) => {
                                self.upload_report = format!("RESIDENT ON GPU 0 — BF16 {:?}, {:.2} MiB", tensor.shape, tensor.bytes as f64 / 1_048_576.0);
                                self.uploaded_tensor = Some(tensor);
                            }
                            Err(error) => {
                                self.upload_report = format!("UPLOAD FAILED — {error:#}");
                                self.uploaded_tensor = None;
                            }
                        }
                    }
                });
                ui.label(&self.upload_report);
            }
            ui.separator();

            ui.heading("Native CUDA device");
            ui.add(egui::TextEdit::multiline(&mut self.cuda_report).desired_rows(7).interactive(false));
            ui.horizontal(|ui| {
                ui.label(&self.gpu_memory_report);
                if ui.button("Refresh VRAM").clicked() {
                    self.gpu_memory_report = if let Some(runtime) = self.native_cuda.as_ref() {
                        match runtime.memory_info(0) {
                            Ok((free, total)) => format!("GPU 0 memory: {:.2} GiB free / {:.2} GiB total", free as f64 / 1_073_741_824.0, total as f64 / 1_073_741_824.0),
                            Err(error) => format!("GPU memory query failed: {error:#}"),
                        }
                    } else { "CUDA memory unavailable.".to_owned() };
                }
            });
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run cuBLAS GPU self-test")).clicked() {
                self.cuda_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .self_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.cuda_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run CUDA tensor upload / GEMM / download test")).clicked() {
                self.tensor_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .tensor_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.tensor_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run BF16 Tensor Core GEMM test")).clicked() {
                self.bf16_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .bf16_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.bf16_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run BF16 PyTorch Linear layout test")).clicked() {
                self.linear_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .linear_bf16_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.linear_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run BF16 RMSNorm kernel test")).clicked() {
                self.rmsnorm_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .rmsnorm_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.rmsnorm_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run BF16 SwiGLU kernel test")).clicked() {
                self.swiglu_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .swiglu_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.swiglu_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run H3 three-axis RoPE kernel test")).clicked() {
                self.rope_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .rope_3axis_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.rope_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run packed BF16 self-attention test")).clicked() {
                self.attention_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .attention_reference_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.attention_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run pruned H3 AdaLN table test")).clicked() {
                self.adaln_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .pruned_adaln_table_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.adaln_test_report).interactive(false));
            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new("Run native H3 transformer block smoke test")).clicked() {
                self.block_test_report = self.native_cuda.as_ref()
                    .expect("button is enabled only when native CUDA is loaded")
                    .transformer_block_smoke_test()
                    .unwrap_or_else(|error| format!("FAIL — {error:#}"));
            }
            ui.add(egui::TextEdit::singleline(&mut self.block_test_report).interactive(false));
            ui.separator();
            ui.colored_label(egui::Color32::YELLOW,
                "CUDA runtime integration is in progress. This test validates GPU execution and cuBLAS only; H3 model inference and video generation are not implemented yet.");
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([800.0, 720.0]).with_min_inner_size([600.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native("H3 Studio", options, Box::new(|_cc| Ok(Box::<H3Studio>::default())))
}
