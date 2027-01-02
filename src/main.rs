#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod dtype;
mod convrot;
mod checkpoint;
mod model;
mod safetensors;
mod native_cuda;
pub mod audio_vae;
pub mod video_vae;
pub mod h3_projection;
pub mod h3_inference;
pub mod media_export;
pub mod token_refiner;
mod qwen3_vl;
mod app_config;
pub mod packing;
pub mod scheduler;

use eframe::egui;
use model::Architecture;
use std::{collections::HashMap, path::PathBuf, sync::mpsc::{self, Receiver, TryRecvError}};

#[derive(Clone, Debug)]
struct GenerationSettings {
    duration_seconds: f32,
    width: u32,
    height: u32,
    frame_rate: u32,
    inference_steps: u32,
    guidance_scale: f32,
    flow_shift: f32,
    sample_solver: String,
    sliding_window_size: u32,
    sliding_window_overlap: u32,
    discard_last_frames: u32,
    seed: i64,
}

impl Default for GenerationSettings {
    fn default() -> Self {
        Self {
            duration_seconds: 124.0 / 24.0,
            width: 832,
            height: 480,
            frame_rate: 24,
            inference_steps: 20,
            guidance_scale: 1.0,
            flow_shift: 12.0,
            sample_solver: "euler".to_owned(),
            sliding_window_size: 362,
            sliding_window_overlap: 18,
            discard_last_frames: 5,
            seed: -1,
        }
    }
}

impl GenerationSettings {
    fn frame_count(&self) -> u32 {
        (self.duration_seconds * self.frame_rate as f32).round().max(1.0) as u32
    }
}

enum GenerationWorkerMessage { Progress(String), Finished(std::result::Result<String, String>) }

struct H3Studio {
    app_paths: app_config::AppPaths,
    architecture: Architecture,
    logo_texture: Option<egui::TextureHandle>,
    checkpoint: Option<PathBuf>,
    checkpoint_report: String,
    visual_vae_path: Option<PathBuf>,
    audio_vae_path: Option<PathBuf>,
    text_encoder_path: Option<PathBuf>,
    vdn_module_path: Option<PathBuf>,
    transformer_candidates: Vec<PathBuf>,
    component_report: String,
    mapped_visual_vae: Option<safetensors::MappedSafetensorsSet>,
    mapped_audio_vae: Option<safetensors::MappedSafetensorsSet>,
    mapped_text_encoder: Option<safetensors::MappedSafetensorsSet>,
    mapped_vdn_module: Option<safetensors::MappedSafetensorsSet>,
    prompt: String,
    negative_prompt: String,
    generation: GenerationSettings,
    reference_images: Vec<PathBuf>,
    selected_reference: Option<usize>,
    show_preview_window: bool,
    preview_texture: Option<egui::TextureHandle>,
    preview_texture_path: Option<PathBuf>,
    reference_thumbnails: HashMap<PathBuf, egui::TextureHandle>,
    preparation_report: String,
    text_conditioning_report: String,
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
    generation_worker: Option<Receiver<GenerationWorkerMessage>>,
    generation_running: bool,
}

impl Default for H3Studio {
    fn default() -> Self {
        let app_paths = app_config::AppPaths::initialize().expect("H3 Studio could not initialize its portable application directory");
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
        let cuda_test_report = if let Some(runtime) = native_cuda.as_ref() {
            runtime.self_test().unwrap_or_else(|error| format!("cuBLAS self-test FAILED — {error:#}"))
        } else { "cuBLAS self-test unavailable because the CUDA backend did not load.".to_owned() };
        let mut app = Self {
            app_paths,
            architecture: Architecture::Fl2va,
            logo_texture: None,
            checkpoint: None,
            checkpoint_report: "No checkpoint inspected.".to_owned(),
            visual_vae_path: None,
            audio_vae_path: None,
            text_encoder_path: None,
            vdn_module_path: None,
            transformer_candidates: Vec::new(),
            component_report: "No model components discovered or selected.".to_owned(),
            mapped_visual_vae: None,
            mapped_audio_vae: None,
            mapped_text_encoder: None,
            mapped_vdn_module: None,
            prompt: String::new(),
            negative_prompt: String::new(),
            generation: GenerationSettings::default(),
            reference_images: Vec::new(),
            selected_reference: None,
            show_preview_window: true,
            preview_texture: None,
            preview_texture_path: None,
            reference_thumbnails: HashMap::new(),
            preparation_report: "Model not loaded. Select components, then run Load components.".to_owned(),
            text_conditioning_report: "Qwen3-VL text conditioning has not been executed.".to_owned(),
            model_root: None,
            model_config_architecture: None,
            model_config_report: "No official H3 model configuration loaded.".to_owned(),
            model_configs: None,
            mapped_checkpoint: None,
            native_cuda,
            cuda_report,
            gpu_memory_report,
            cuda_test_report,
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
            generation_worker: None,
            generation_running: false,
        };
        app.model_root = Some(app.app_paths.model_configs.clone());
        app.reload_model_configs();
        app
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
                        // Official HF layout is <repo>/<FL2VA|Ref2VA>/<components>.
                        // The VAE and transformer configs are relative to the task
                        // directory, not the repository root.
                        return (component_dir.to_path_buf(), Some(selected.to_path_buf()));
                    }
                }
            }
            if selected.join("config.json").is_file() {
                let component_name = selected.file_name().and_then(std::ffi::OsStr::to_str).unwrap_or("");
                let expected = match architecture { Architecture::Fl2va => component_name == "transformer", Architecture::Ref2va => component_name == "transformer" || component_name == "transformer_ref" };
                if expected {
                    if let Some(task_root) = selected.parent() {
                        if Self::is_h3_model_root(task_root) {
                            let repository_root = task_root.parent()
                                .filter(|parent| parent.join("FL2VA").is_dir() || parent.join("Ref2VA").is_dir())
                                .unwrap_or(task_root);
                            return (selected.to_path_buf(), Some(repository_root.to_path_buf()));
                        }
                    }
                }
            }
        } else if selected.is_file() {
            if let Some(component_dir) = selected.parent() {
                if component_dir.join("config.json").is_file() {
                    if let Some(root) = component_dir.parent() {
                        if Self::is_h3_model_root(root) {
                            // Selecting one shard of a Hugging Face checkpoint must
                            // map the complete indexed shard set, not silently load
                            // only the clicked file.
                            let has_index = component_dir.join("model.safetensors.index.json").is_file()
                                || std::fs::read_dir(component_dir).ok().into_iter().flatten()
                                    .filter_map(Result::ok)
                                    .any(|entry| entry.file_name().to_string_lossy().ends_with(".safetensors.index.json"));
                            let checkpoint = if has_index { component_dir.to_path_buf() } else { selected.to_path_buf() };
                            let repository_root = root.parent()
                                .filter(|parent| parent.join("FL2VA").is_dir() || parent.join("Ref2VA").is_dir())
                                .unwrap_or(root);
                            return (checkpoint, Some(repository_root.to_path_buf()));
                        }
                    }
                }
            }
        }
        if selected.is_file() && model::WanGpModelDefinition::from_checkpoint_path(selected).is_some() {
            if let Some(checkpoint_dir) = selected.parent() {
                // WanGP stores model weights in a flat ckpts directory and keeps
                // architecture definitions in its source registry, not beside
                // each .safetensors file. Cache the official component JSON here.
                return (selected.to_path_buf(), Some(checkpoint_dir.join(".h3studio-config")));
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
            "H3 CHECKPOINT CANDIDATE — one or more H3 projection anchors were found, but the key layout has not yet been structurally validated against the native loader. See tensor index diagnostics; this is not proof of an incomplete file.".to_owned()
        } else {
            "SAFETENSORS VALIDATED — file structure is valid, but no known H3 transformer anchors were found. Inspect tensor index diagnostics before classifying this checkpoint.".to_owned()
        }
    }

    fn reload_model_configs(&mut self) {
        let Some(repository_root) = self.model_root.as_ref() else {
            self.model_configs = None;
            self.model_config_architecture = None;
            self.model_config_report = "No official H3 model root detected; transformer/VAE configs were not loaded.".to_owned();
            return;
        };
        let config_path = self.architecture.transformer_config_candidates().iter()
            .map(|relative| repository_root.join(relative))
            .find(|candidate| candidate.is_file());
        let task_root = config_path.as_ref()
            .and_then(|path| path.parent())
            .and_then(std::path::Path::parent);
        let Some(task_root) = task_root else {
            self.model_configs = None;
            self.model_config_architecture = Some(self.architecture);
            self.model_config_report = format!("No {} transformer config found under {}. Reopen the correct task folder or the full H3 repository root.", self.architecture.label(), repository_root.display());
            return;
        };
        let task_name = task_root.file_name().and_then(std::ffi::OsStr::to_str).unwrap_or("");
        if (task_name.eq_ignore_ascii_case("FL2VA") && self.architecture == Architecture::Ref2va)
            || (task_name.eq_ignore_ascii_case("Ref2VA") && self.architecture == Architecture::Fl2va) {
            self.model_configs = None;
            self.model_config_architecture = Some(self.architecture);
            self.model_config_report = format!("The selected folder contains {task_name}, not {}. Reopen the full repository root to switch pipelines.", self.architecture.label());
            return;
        }
        match model::H3ModelConfigBundle::load(task_root, self.architecture) {
            Ok(configs) => {
                self.model_config_report = format!(
                    "EMBEDDED H3 CONFIGS VALIDATED — {}\nConfiguration directory: {}\nTransformer: {} layers, hidden {}, {} heads × {}, FFN {}\nVisual VAE: {} latent channels, {} mean/std values\nAudio VAE: {} latent channels, {} mean/std values at {} Hz",
                    self.architecture.label(),
                    repository_root.display(),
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

    fn load_components(&mut self) {
        self.mapped_visual_vae = None;
        self.mapped_audio_vae = None;
        self.mapped_text_encoder = None;
        self.mapped_vdn_module = None;
        let mut lines = Vec::new();
        let mut load = |label: &str, path: &Option<PathBuf>| -> Option<safetensors::MappedSafetensorsSet> {
            let Some(path) = path else { lines.push(format!("{label}: MISSING")); return None; };
            if path.extension().and_then(std::ffi::OsStr::to_str).is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) {
                lines.push(format!("{label}: UNSUPPORTED — GGUF reader is not implemented ({})", path.display()));
                return None;
            }
            match safetensors::MappedSafetensorsSet::open(path) {
                Ok(mapped) => { lines.push(format!("{label}: MEMORY-MAPPED — {} tensors, {} shard(s), {}", mapped.tensor_count(), mapped.shard_count(), path.display())); Some(mapped) },
                Err(error) => { lines.push(format!("{label}: FAILED — {} — {error:#}", path.display())); None }
            }
        };
        self.mapped_visual_vae = load("Visual VAE", &self.visual_vae_path);
        self.mapped_audio_vae = load("Audio VAE", &self.audio_vae_path);
        self.mapped_text_encoder = load("Text encoder", &self.text_encoder_path);
        self.mapped_vdn_module = load("Optional VDN module", &self.vdn_module_path);
        self.component_report = lines.join("\n");
        self.preparation_report = "Components indexed using memory-mapped safetensors. Tensor payloads remain file-backed; no VAE/text-encoder weights have been materialized on CPU or uploaded to CUDA. GGUF loading is not implemented.".to_owned();
    }


    fn run_text_conditioning(&mut self) {
        let result=(||->anyhow::Result<String>{
            let cuda=self.native_cuda.as_ref().ok_or_else(||anyhow::anyhow!("Native CUDA runtime is unavailable"))?;
            let qwen_checkpoint=self.mapped_text_encoder.as_ref().ok_or_else(||anyhow::anyhow!("Qwen3-VL text encoder checkpoint is not memory-mapped"))?;
            let h3_checkpoint=self.mapped_checkpoint.as_ref().ok_or_else(||anyhow::anyhow!("MiniMax H3 transformer checkpoint is not memory-mapped"))?;
            let h3_config=&self.model_configs.as_ref().ok_or_else(||anyhow::anyhow!("Official H3 transformer config is not loaded"))?.transformer;
            if self.prompt.trim().is_empty(){return Err(anyhow::anyhow!("Enter a prompt before running text conditioning"));}
            let folder=self.text_encoder_path.as_ref().and_then(|p|p.parent()).ok_or_else(||anyhow::anyhow!("Text encoder checkpoint has no parent directory"))?;
            let config_path=folder.join("config.json");
            let tokenizer_path=folder.join("tokenizer.json");
            let config_source=std::fs::read_to_string(&config_path).map_err(|e|anyhow::anyhow!("Reading {} failed: {e}",config_path.display()))?;
            let qwen_config=qwen3_vl::Qwen3VlTextConfig::from_json(&config_source)?;
            let tokenizer_path_string=tokenizer_path.to_string_lossy();
            let tokenizer=tokenizers::Tokenizer::from_file(tokenizer_path_string.as_ref()).map_err(|e|anyhow::anyhow!("Loading Qwen tokenizer {} failed: {e}",tokenizer_path.display()))?;
            let encoded=tokenizer.encode(self.prompt.as_str(),false).map_err(|e|anyhow::anyhow!("Qwen tokenization failed: {e}"))?;
            let token_ids=encoded.get_ids();
            let output=qwen3_vl::run_h3_text_prompt(cuda,qwen_checkpoint,&qwen_config,h3_checkpoint,h3_config,token_ids,0)?;
            Ok(format!("QWEN3-VL + H3 TEXT CONDITIONING\nSUCCESS\nTokens: {}\nQwen architecture: {} hidden / {} layers / {} attention heads / {} KV heads\nH3 context: {:?} BF16\nGPU: 0\nThis action validates text conditioning only. Use Generate video to run coupled denoising, visual/audio VAE decoding and FFmpeg MP4 export.",token_ids.len(),qwen_config.hidden_size,50,qwen_config.num_attention_heads,qwen_config.num_key_value_heads,output.shape))
        })();
        self.text_conditioning_report=match result{Ok(report)=>report,Err(error)=>format!("TEXT CONDITIONING FAILED\n{error:#}")};
    }

    fn run_generation(&mut self) {
        if self.generation_running {
            self.preparation_report = "H3 generation is already running.".to_owned();
            return;
        }
        let settings = self.generation.clone();
        let prompt = self.prompt.trim().to_owned();
        if prompt.is_empty() {
            self.preparation_report = "H3 GENERATION FAILED\\nEnter a prompt before generating video.".to_owned();
            return;
        }
        if settings.width == 0 || settings.height == 0 || settings.frame_rate == 0 {
            self.preparation_report = "H3 GENERATION FAILED\\nOutput width, height and frame rate must be nonzero.".to_owned();
            return;
        }
        if !self.negative_prompt.trim().is_empty() {
            self.preparation_report = "H3 GENERATION FAILED\\nNegative-prompt guidance is not implemented in this H3 inference path; clear the negative prompt.".to_owned();
            return;
        }
        if !self.reference_images.is_empty() {
            self.preparation_report = "H3 GENERATION FAILED\\nReference-image conditioning is not implemented yet; remove reference images for text-to-video generation.".to_owned();
            return;
        }
        if (settings.guidance_scale - 1.0).abs() > 1e-6 || (settings.flow_shift - 12.0).abs() > 1e-6 || !settings.sample_solver.eq_ignore_ascii_case("euler") {
            self.preparation_report = "H3 GENERATION FAILED\\nThis native path requires guidance 1.0, video flow shift 12.0 and the Euler solver.".to_owned();
            return;
        }
        let Some(transformer_path) = self.checkpoint.clone() else {
            self.preparation_report = "H3 GENERATION FAILED\\nMiniMax H3 transformer checkpoint is not selected.".to_owned();
            return;
        };
        let Some(visual_path) = self.visual_vae_path.clone() else {
            self.preparation_report = "H3 GENERATION FAILED\\nMiniMax H3 visual VAE checkpoint is not selected.".to_owned();
            return;
        };
        let Some(audio_path) = self.audio_vae_path.clone() else {
            self.preparation_report = "H3 GENERATION FAILED\\nMiniMax H3 audio VAE checkpoint is not selected.".to_owned();
            return;
        };
        let Some(qwen_path) = self.text_encoder_path.clone() else {
            self.preparation_report = "H3 GENERATION FAILED\\nQwen3-VL text encoder checkpoint is not selected.".to_owned();
            return;
        };
        let Some(bundle) = self.model_configs.clone() else {
            self.preparation_report = "H3 GENERATION FAILED\\nOfficial H3 model configs are not loaded.".to_owned();
            return;
        };
        let architecture = self.architecture;
        let output_dir = self.app_paths.outputs.clone();
        if let Err(error) = crate::media_export::ensure_ffmpeg_available() {
            self.preparation_report = format!("H3 GENERATION FAILED\\n{error:#}");
            return;
        }
        let (sender, receiver) = mpsc::channel();
        self.generation_worker = Some(receiver);
        self.generation_running = true;
        self.preparation_report = "H3 GENERATION RUNNING\\nPreparing isolated CUDA worker…".to_owned();
        std::thread::spawn(move || {
            let progress = |message: &str| { let _ = sender.send(GenerationWorkerMessage::Progress(message.to_owned())); };
            let result = (|| -> anyhow::Result<String> {
                progress("Initializing worker-owned CUDA runtime.");
                let cuda = crate::native_cuda::NativeCuda::load()
                    .map_err(|error| anyhow::anyhow!("Loading worker CUDA runtime failed: {error:#}"))?;
                let (transformer_file, _) = H3Studio::resolve_checkpoint_selection(&transformer_path, architecture);
                progress("Opening transformer, visual VAE, audio VAE and Qwen checkpoint mappings.");
                let transformer = crate::safetensors::MappedSafetensorsSet::open(&transformer_file)
                    .map_err(|error| anyhow::anyhow!("Opening transformer {} failed: {error:#}", transformer_file.display()))?;
                let visual = crate::safetensors::MappedSafetensorsSet::open(&visual_path)
                    .map_err(|error| anyhow::anyhow!("Opening visual VAE {} failed: {error:#}", visual_path.display()))?;
                let audio = crate::safetensors::MappedSafetensorsSet::open(&audio_path)
                    .map_err(|error| anyhow::anyhow!("Opening audio VAE {} failed: {error:#}", audio_path.display()))?;
                let qwen = crate::safetensors::MappedSafetensorsSet::open(&qwen_path)
                    .map_err(|error| anyhow::anyhow!("Opening Qwen encoder {} failed: {error:#}", qwen_path.display()))?;
                progress("Loading Qwen tokenizer and encoding prompt.");
                let folder = qwen_path.parent().ok_or_else(|| anyhow::anyhow!("Qwen checkpoint path has no parent directory"))?;
                let config_source = std::fs::read_to_string(folder.join("config.json"))
                    .map_err(|error| anyhow::anyhow!("Reading Qwen config failed: {error}"))?;
                let qwen_config = crate::qwen3_vl::Qwen3VlTextConfig::from_json(&config_source)?;
                let tokenizer_path = folder.join("tokenizer.json");
                let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path.to_string_lossy().as_ref())
                    .map_err(|error| anyhow::anyhow!("Loading Qwen tokenizer failed: {error}"))?;
                let encoded = tokenizer.encode(prompt.as_str(), false)
                    .map_err(|error| anyhow::anyhow!("Qwen tokenization failed: {error}"))?;
                progress(&format!("Running Qwen3-VL text encoder ({} prompt tokens).", encoded.get_ids().len()));
                let text_device = crate::qwen3_vl::run_h3_text_prompt(
                    &cuda, &qwen, &qwen_config, &transformer, &bundle.transformer, encoded.get_ids(), 0,
                )?;
                let text_hidden = cuda.download_bf16_tensor(&text_device)?;
                let fps = settings.frame_rate as usize;
                let frames = (settings.frame_count() as usize)
                    .saturating_sub(settings.discard_last_frames as usize).max(1);
                if frames > settings.sliding_window_size as usize {
                    return Err(anyhow::anyhow!(
                        "Requested {} frames exceed the currently supported non-windowed limit of {} frames.",
                        frames, settings.sliding_window_size
                    ));
                }
                let duration = frames as f64 / fps as f64;
                let sigma_points = (settings.inference_steps as usize).checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("inference step count overflow"))?;
                let seed = if settings.seed < 0 {
                    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs()
                } else { settings.seed as u64 };
                progress("Running coupled H3 video/audio denoising and VAE decoding.");
                let media = crate::h3_inference::run_h3_text_to_media(
                    &cuda, &transformer, &visual, &audio, &bundle, &text_hidden,
                    settings.width as usize, settings.height as usize, frames, fps, duration,
                    sigma_points, seed, 0,
                )?;
                progress("Encoding MP4 video and stereo audio with FFmpeg.");
                let timestamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
                let path = output_dir.join(format!("H3Studio-{timestamp}.mp4"));
                let saved = crate::media_export::export_h3_mp4(
                    &path, &media, settings.width as usize, settings.height as usize, fps,
                )?;
                Ok(format!(
                    "H3 TEXT-TO-VIDEO COMPLETE\\nOutput: {}\\nSeed: {}\\nVideo: {}x{} | {} frames | {} fps\\nAudio: stereo {} Hz | {} samples/channel\\nInference evaluations: {}\\nCUDA: GPU 0\\nExecution: dedicated worker thread",
                    saved.display(), media.resolved_seed, settings.width, settings.height,
                    media.geometry.pixel_frames, fps, media.audio_sample_rate,
                    media.audio_samples_per_channel, settings.inference_steps
                ))
            })();
            let message = match result { Ok(report) => Ok(report), Err(error) => Err(format!("{error:#}")) };
            let _ = sender.send(GenerationWorkerMessage::Finished(message));
        });
    }

    fn prepare_inference_dry_run(&mut self) {
        let mut checks = Vec::new();
        checks.push(format!("Transformer: {}", if self.mapped_checkpoint.is_some() { "memory-mapped" } else { "MISSING" }));
        checks.push(format!("Official H3 config: {}", if self.model_configs.is_some() { "loaded" } else { "MISSING" }));
        checks.push(format!("Visual VAE: {}", if self.mapped_visual_vae.is_some() { "memory-mapped" } else { "MISSING / unsupported" }));
        checks.push(format!("Audio VAE: {}", if self.mapped_audio_vae.is_some() { "memory-mapped" } else { "MISSING / unsupported" }));
        checks.push(format!("Text encoder: {}", if self.mapped_text_encoder.is_some() { "memory-mapped" } else { "MISSING / unsupported" }));
        checks.push(format!("Optional VDN module: {}", if self.mapped_vdn_module.is_some() { "memory-mapped (not integrated)" } else { "not selected" }));
        checks.push(format!("CUDA runtime: {}", if self.native_cuda.is_some() { "available" } else { "unavailable" }));
        let complete = self.mapped_checkpoint.is_some() && self.model_configs.is_some() && self.mapped_visual_vae.is_some() && self.mapped_audio_vae.is_some() && self.mapped_text_encoder.is_some() && self.native_cuda.is_some();
        let memory = self.native_cuda.as_ref().and_then(|cuda| cuda.memory_info(0).ok()).map(|(free,total)| format!("GPU memory available: {:.2} GiB / {:.2} GiB", free as f64 / 1_073_741_824.0, total as f64 / 1_073_741_824.0)).unwrap_or_else(|| "GPU memory query unavailable".to_owned());
        self.preparation_report = format!("H3 INFERENCE PREPARATION DRY RUN\n{}\n{}\nPrompt: {} characters\nReference images: {}\n\nGENERATION SETTINGS\nDuration: {:.2} seconds ({} frames)\nResolution: {}x{}\nFrame rate: {} fps\nInference steps: {}\nGuidance scale: {:.2}\nFlow shift: {:.2}\nSampler: {}\nSliding window: {} frames | overlap: {} frames\nDiscard last frames: {}\nSeed: {}\n\n{}\n\n{}", checks.join("\n"), memory, self.prompt.chars().count(), self.reference_images.len(), self.generation.duration_seconds, self.generation.frame_count(), self.generation.width, self.generation.height, self.generation.frame_rate, self.generation.inference_steps, self.generation.guidance_scale, self.generation.flow_shift, self.generation.sample_solver, self.generation.sliding_window_size, self.generation.sliding_window_overlap, self.generation.discard_last_frames, if self.generation.seed < 0 { "Random".to_owned() } else { self.generation.seed.to_string() }, if complete { "Component files are indexed. Text-to-video denoising, visual/audio VAE decoding, temporal/spatial stitching, FFmpeg MP4 export and the Generate video UI are connected. Reference conditioning, VAE encoding, long-clip sliding-window denoising and CPU offload remain unsupported." } else { "BLOCKED — one or more required components/configurations are missing or unsupported. No inference can start." }, "CPU offload status: NOT IMPLEMENTED. Memory mapping is file-backed access, not an actual CPU-offload execution engine.");
    }

    fn open_checkpoint(&mut self, selected: PathBuf) {
        let basename = selected.file_name().and_then(std::ffi::OsStr::to_str).unwrap_or_default().to_ascii_lowercase();
        if let Some(definition) = model::WanGpModelDefinition::from_checkpoint_path(&selected) {
            self.architecture = definition.architecture;
        }
        if basename.contains("vdn_module") {
            self.vdn_module_path = Some(selected.clone());
            self.checkpoint_report = format!("OPTIONAL VDN MODULE DETECTED — {}\nThis is an auxiliary VideoDeltaNet module, not the base H3 transformer. It must be paired with a compatible transformer and explicitly enabled by model configuration. It has not been integrated into the native inference path.", selected.display());
            return;
        }
        let (checkpoint_path, model_root) = Self::resolve_checkpoint_selection(&selected, self.architecture);
        let _selected_model_root = model_root;
        self.model_root = Some(self.app_paths.model_configs.clone());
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
                let registry_report = model::WanGpModelDefinition::from_checkpoint_path(&selected)
                    .map(|definition| format!(
                        "WAN-GP MODEL REGISTRY\n{}\nArchitecture ID: {}\nVariant: {}\nQKV splitting: {}\nQKV layout: {}\nVDN enabled: {}\nAudio output: {}\nFrame rate: {} fps\nText encoder: {} ({})",
                        definition.display_name, definition.model_id, definition.variant.label(),
                        definition.qkv_splitting, definition.qkv_layout, definition.vdn,
                        definition.returns_audio, definition.fps, definition.text_encoder_folder,
                        definition.text_encoder_variant
                    ))
                    .unwrap_or_else(|| "No matching WanGP model registry entry.".to_owned());
                self.checkpoint_report = format!(
                    "VALIDATED + MEMORY-MAPPED\nSource: {}\nMapped component: {}\n{} tensors across {} shard(s)\n{}\n{}\n{}\n{}\nPayload pages are loaded by Windows on demand; no full-checkpoint RAM copy.",
                    selected.display(), checkpoint_path.display(),
                    mapped.tensor_count(), mapped.shard_count(), mapped.summary(),
                    registry_report, compatibility, component_report
                );
                self.checkpoint_report.push_str("\\n\\n");
                self.checkpoint_report.push_str(&mapped.diagnostic_report(48));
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
    fn resolves_official_hugging_face_task_roots() {
        let base = std::env::temp_dir().join(format!("h3studio_hf_layout_{}", std::process::id()));
        let fl = base.join("FL2VA");
        let rf = base.join("Ref2VA");
        for task in [&fl, &rf] {
            std::fs::create_dir_all(task.join("transformer")).unwrap();
            std::fs::create_dir_all(task.join("visual_vae")).unwrap();
            std::fs::create_dir_all(task.join("audio_vae")).unwrap();
            std::fs::write(task.join("visual_vae/config.json"), "{}").unwrap();
            std::fs::write(task.join("audio_vae/config.json"), "{}").unwrap();
            std::fs::write(task.join("transformer/config.json"), "{}").unwrap();
        }
        let (fl_component, fl_root) = H3Studio::resolve_checkpoint_selection(&base, Architecture::Fl2va);
        let (rf_component, rf_root) = H3Studio::resolve_checkpoint_selection(&base, Architecture::Ref2va);
        assert_eq!(fl_component, fl.join("transformer"));
        assert_eq!(fl_root, Some(base.clone()));
        assert_eq!(rf_component, rf.join("transformer"));
        assert_eq!(rf_root, Some(base.clone()));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn transformer_component_candidates_cover_official_and_wangp_layouts() {
        assert!(Architecture::Fl2va.transformer_config_candidates().contains(&"FL2VA/transformer/config.json"));
        assert!(Architecture::Fl2va.transformer_config_candidates().contains(&"transformer/config.json"));
        assert!(Architecture::Ref2va.transformer_config_candidates().contains(&"Ref2VA/transformer/config.json"));
        assert!(Architecture::Ref2va.transformer_config_candidates().contains(&"transformer/config.json"));
        assert!(Architecture::Ref2va.transformer_config_candidates().contains(&"transformer_ref/config.json"));
    }
}

impl eframe::App for H3Studio {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(receiver) = self.generation_worker.as_ref() {
            loop {
                match receiver.try_recv() {
                    Ok(GenerationWorkerMessage::Progress(message)) => {
                        self.preparation_report = format!("H3 GENERATION RUNNING\\n{message}");
                    }
                    Ok(GenerationWorkerMessage::Finished(result)) => {
                        self.generation_running = false;
                        self.preparation_report = match result {
                            Ok(report) => report,
                            Err(error) => format!("H3 GENERATION FAILED\\n{error}"),
                        };
                        self.generation_worker = None;
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.generation_running = false;
                        self.preparation_report = "H3 GENERATION FAILED\\nWorker channel disconnected before a completion report was received.".to_owned();
                        self.generation_worker = None;
                        break;
                    }
                }
            }
        }
        if self.generation_running { ctx.request_repaint_after(std::time::Duration::from_millis(150)); }
        if self.logo_texture.is_none() {
            if let Ok(image) = image::load_from_memory(include_bytes!("../assets/legija-512.png")) {
                let rgba = image.into_rgba8();
                let size = [rgba.width() as usize, rgba.height() as usize];
                let color = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                self.logo_texture = Some(ctx.load_texture("h3studio-brand", color, egui::TextureOptions::LINEAR));
            }
        }
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::from_rgb(15, 17, 22);
        visuals.window_fill = egui::Color32::from_rgb(20, 22, 28);
        visuals.extreme_bg_color = egui::Color32::from_rgb(10, 12, 16);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(31, 34, 42);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(54, 47, 30);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(91, 68, 28);
        visuals.selection.bg_fill = egui::Color32::from_rgb(145, 105, 35);
        ctx.set_visuals(visuals);
        if self.show_preview_window {
            egui::Window::new("H3 Studio · Preview")
                .open(&mut self.show_preview_window)
                .default_size(egui::vec2(760.0, 620.0))
                .min_size(egui::vec2(420.0, 320.0))
                .resizable(true)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("Reference preview");
                        ui.separator();
                        ui.weak(format!("{} image(s)", self.reference_images.len()));
                    });
                    ui.separator();
                    if let Some(index) = self.selected_reference.filter(|i| *i < self.reference_images.len()) {
                        let path = self.reference_images[index].clone();
                        if self.preview_texture_path.as_ref() != Some(&path) {
                            self.preview_texture = image::open(&path).ok().map(|image| {
                                let image = image.thumbnail(1600, 1200).into_rgba8();
                                let size = [image.width() as usize, image.height() as usize];
                                let color = egui::ColorImage::from_rgba_unmultiplied(size, image.as_raw());
                                ctx.load_texture("h3studio-reference-preview", color, egui::TextureOptions::LINEAR)
                            });
                            self.preview_texture_path = Some(path.clone());
                        }
                        ui.label(path.file_name().unwrap_or_default().to_string_lossy());
                        if let Some(texture) = self.preview_texture.as_ref() {
                            let available = ui.available_size();
                            let source = texture.size_vec2();
                            let scale = (available.x / source.x).min((available.y - 42.0).max(1.0) / source.y).min(1.0);
                            ui.image((texture.id(), source * scale.max(0.01)));
                        } else {
                            ui.colored_label(egui::Color32::LIGHT_RED, "Could not decode this image. Check its format and file access.");
                        }
                    } else {
                        ui.centered_and_justified(|ui| ui.weak("Add a reference image and select its thumbnail to preview it here."));
                    }
                    ui.separator();
                    ui.horizontal(|ui| {
                        for (index, path) in self.reference_images.iter().enumerate() {
                            if ui.selectable_label(self.selected_reference == Some(index), format!("{}", index + 1)).on_hover_text(path.file_name().unwrap_or_default().to_string_lossy()).clicked() {
                                self.selected_reference = Some(index);
                                self.preview_texture_path = None;
                            }
                        }
                    });
                    ui.separator();
                    ui.weak("Output preview will appear here when the native generation and video decoding pipeline is implemented.");
                });
        }
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(logo) = self.logo_texture.as_ref() {
                        ui.image((logo.id(), egui::vec2(36.0, 36.0)));
                    }
                    ui.heading("H3 Studio");
                    ui.separator();
                    ui.label("MiniMax H3 · FL2VA / Ref2VA");
                    ui.weak(format!("v{}", env!("CARGO_PKG_VERSION")));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Preview window").clicked() { self.show_preview_window = !self.show_preview_window; }
                        if ui.button("Copy all logs").clicked() {
                            ctx.copy_text(format!(
                                "CHECKPOINT\n{}\n\nMODEL CONFIG\n{}\n\nCOMPONENTS\n{}\n\nPREPARATION\n{}\n\nCUDA\n{}\n{}\n\nTESTS\ncuBLAS: {}\nTensor: {}\nBF16: {}\nLinear: {}\nRMSNorm: {}\nSwiGLU: {}\nRoPE: {}\nAttention: {}\nAdaLN: {}\nBlock: {}\n\nUPLOAD\n{}",
                                self.checkpoint_report, self.model_config_report, self.component_report, self.preparation_report, self.cuda_report, self.gpu_memory_report,
                                self.cuda_test_report, self.tensor_test_report, self.bf16_test_report, self.linear_test_report,
                                self.rmsnorm_test_report, self.swiglu_test_report, self.rope_test_report,
                                self.attention_test_report, self.adaln_test_report, self.block_test_report, self.upload_report
                            ));
                        }
                    });
                });
                ui.separator();

                // Wide-screen production workspace: model setup left, generation workflow right.
                ui.columns(2, |columns| {
                    columns[0].vertical(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.heading("01  ·  MODEL");
                            ui.add_space(5.0);
                            egui::Grid::new("model_selection_grid").num_columns(2).spacing([14.0, 9.0]).show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.strong("Pipeline");
                                    egui::ComboBox::from_id_salt("architecture")
                                        .width(ui.available_width())
                                        .selected_text(self.architecture.label())
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(&mut self.architecture, Architecture::Fl2va, "FL2VA");
                                            ui.selectable_value(&mut self.architecture, Architecture::Ref2va, "Ref2VA");
                                        });
                                });
                                ui.vertical(|ui| {
                                    ui.strong("Model directory");
                                    if ui.button("Browse model directory…").clicked() {
                                        if let Some(root) = rfd::FileDialog::new().pick_folder() {
                                            let found = checkpoint::discover_model_components(&root);
                                            self.visual_vae_path = found.visual_vae.clone();
                                            self.audio_vae_path = found.audio_vae.clone();
                                            self.text_encoder_path = found.text_encoder.clone();
                                            self.vdn_module_path = found.vdn_module.clone();
                                            self.transformer_candidates = found.transformer_candidates.clone();
                                            self.component_report = found.report;
                                            let preferred = self.transformer_candidates.iter().find(|path| {
                                                let name = path.file_name().and_then(std::ffi::OsStr::to_str).unwrap_or("").to_ascii_lowercase();
                                                match self.architecture { Architecture::Fl2va => name.contains("fl2va"), Architecture::Ref2va => name.contains("ref2va") }
                                            }).cloned();
                                            if let Some(transformer) = preferred.or(found.transformer) { self.open_checkpoint(transformer); }
                                            self.load_components();
                                        }
                                    }
                                });
                                ui.end_row();
                            });
                            ui.add_space(8.0);
                            ui.heading("Model files");
                            ui.small("Each model component has its own full-width row. Browse opens only that component's file picker.");

                            let row_width = ui.available_width();
                            let label_width = 112.0;
                            let button_width = 142.0;
                            let name_width = (row_width - label_width - button_width - 20.0).max(120.0);

                            ui.horizontal(|ui| {
                                ui.add_sized([label_width, 28.0], egui::Label::new("Base model"));
                                if ui.add_sized([button_width, 28.0], egui::Button::new("Open file…")).clicked() {
                                    if let Some(path) = rfd::FileDialog::new().add_filter("Safetensors", &["safetensors", "sft"]).pick_file() {
                                        self.open_checkpoint(path);
                                    }
                                }
                                let name = self.checkpoint.as_ref().and_then(|p| p.file_name()).map(|p| p.to_string_lossy().to_string()).unwrap_or_else(|| "No base model selected".to_owned());
                                ui.add_sized([name_width, 28.0], egui::Label::new(name).truncate());
                            });
                            ui.horizontal(|ui| {
                                ui.add_sized([label_width, 28.0], egui::Label::new("VDN module"));
                                if ui.add_sized([button_width, 28.0], egui::Button::new("Open file…")).clicked() {
                                    if let Some(path) = rfd::FileDialog::new().add_filter("Safetensors", &["safetensors", "sft"]).pick_file() {
                                        self.vdn_module_path = Some(path);
                                    }
                                }
                                let name = self.vdn_module_path.as_ref().and_then(|p| p.file_name()).map(|p| p.to_string_lossy().to_string()).unwrap_or_else(|| "Not selected (optional)".to_owned());
                                ui.add_sized([name_width, 28.0], egui::Label::new(name).truncate());
                            });
                            ui.horizontal(|ui| {
                                ui.add_sized([label_width, 28.0], egui::Label::new("Audio VAE"));
                                if ui.add_sized([button_width, 28.0], egui::Button::new("Open file…")).clicked() {
                                    if let Some(path) = rfd::FileDialog::new().add_filter("Safetensors", &["safetensors", "sft"]).pick_file() {
                                        self.audio_vae_path = Some(path);
                                    }
                                }
                                let name = self.audio_vae_path.as_ref().and_then(|p| p.file_name()).map(|p| p.to_string_lossy().to_string()).unwrap_or_else(|| "Not selected".to_owned());
                                ui.add_sized([name_width, 28.0], egui::Label::new(name).truncate());
                            });
                            ui.horizontal(|ui| {
                                ui.add_sized([label_width, 28.0], egui::Label::new("Video VAE"));
                                if ui.add_sized([button_width, 28.0], egui::Button::new("Open file…")).clicked() {
                                    if let Some(path) = rfd::FileDialog::new().add_filter("Safetensors", &["safetensors", "sft"]).pick_file() {
                                        self.visual_vae_path = Some(path);
                                    }
                                }
                                let name = self.visual_vae_path.as_ref().and_then(|p| p.file_name()).map(|p| p.to_string_lossy().to_string()).unwrap_or_else(|| "Not selected".to_owned());
                                ui.add_sized([name_width, 28.0], egui::Label::new(name).truncate());
                            });
                            ui.horizontal(|ui| {
                                ui.add_sized([label_width, 28.0], egui::Label::new("Text encoder"));
                                if ui.add_sized([button_width, 28.0], egui::Button::new("Open file…")).clicked() {
                                    if let Some(path) = rfd::FileDialog::new().add_filter("Weights", &["safetensors", "sft", "gguf"]).pick_file() {
                                        self.text_encoder_path = Some(path);
                                    }
                                }
                                let name = self.text_encoder_path.as_ref().and_then(|p| p.file_name()).map(|p| p.to_string_lossy().to_string()).unwrap_or_else(|| "Not selected".to_owned());
                                ui.add_sized([name_width, 28.0], egui::Label::new(name).truncate());
                            });
                            ui.add_space(4.0);
                            egui::CollapsingHeader::new("Component paths and validation").default_open(false).show(ui, |ui| {
                                ui.add(egui::TextEdit::multiline(&mut self.component_report).desired_rows(5).desired_width(ui.available_width()).interactive(true));
                                if ui.button("Copy component paths").clicked() { ctx.copy_text(self.component_report.clone()); }
                            });
                        });

                        egui::CollapsingHeader::new("Checkpoint report").default_open(false).show(ui, |ui| {
                            ui.add(egui::TextEdit::multiline(&mut self.checkpoint_report).desired_rows(7).desired_width(ui.available_width()).interactive(true));
                            if ui.button("Copy checkpoint report").clicked() { ctx.copy_text(self.checkpoint_report.clone()); }
                        });
                        egui::CollapsingHeader::new("Model configuration").default_open(false).show(ui, |ui| {
                            ui.add(egui::TextEdit::multiline(&mut self.model_config_report).desired_rows(5).desired_width(ui.available_width()).interactive(true));
                            if ui.button("Copy model configuration").clicked() { ctx.copy_text(self.model_config_report.clone()); }
                        });
                    });

                    columns[1].vertical(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.heading("03  ·  PROMPT");
                            ui.label("Describe the video");
                            ui.add(egui::TextEdit::multiline(&mut self.prompt)
                                .hint_text("Describe the scene, subjects, camera movement and action…")
                                .desired_rows(6).desired_width(ui.available_width()));
                            ui.add_space(5.0);
                            ui.label("Negative prompt");
                            ui.add(egui::TextEdit::multiline(&mut self.negative_prompt)
                                .hint_text("Optional exclusions…")
                                .desired_rows(2).desired_width(ui.available_width()));
                        });

                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.heading("04  ·  GENERATION");
                            egui::Grid::new("generation_primary_grid").num_columns(4).spacing([10.0, 10.0]).striped(true).show(ui, |ui| {
                                ui.label("Duration");
                                ui.add(egui::DragValue::new(&mut self.generation.duration_seconds).speed(0.1).clamp_range(4.0..=120.0).suffix(" s"));
                                ui.label("Frames");
                                ui.strong(self.generation.frame_count().to_string());
                                ui.end_row();
                                ui.label("Width");
                                ui.add(egui::DragValue::new(&mut self.generation.width).clamp_range(256..=4096).speed(8).suffix(" px"));
                                ui.label("Height");
                                ui.add(egui::DragValue::new(&mut self.generation.height).clamp_range(256..=4096).speed(8).suffix(" px"));
                                ui.end_row();
                                ui.label("Frame rate");
                                ui.add(egui::DragValue::new(&mut self.generation.frame_rate).clamp_range(12..=60).suffix(" fps"));
                                ui.label("Steps");
                                ui.add(egui::DragValue::new(&mut self.generation.inference_steps).clamp_range(1..=100));
                                ui.end_row();
                                ui.label("Guidance");
                                ui.add(egui::DragValue::new(&mut self.generation.guidance_scale).speed(0.05).clamp_range(0.0..=20.0));
                                ui.label("Flow shift");
                                ui.add(egui::DragValue::new(&mut self.generation.flow_shift).speed(0.1).clamp_range(0.1..=50.0));
                                ui.end_row();
                                ui.label("Sampler");
                                egui::ComboBox::from_id_salt("h3_sample_solver")
                                    .width(150.0)
                                    .selected_text(match self.generation.sample_solver.as_str() { "res_multistep" => "RES Multistep", "ralston_2s" => "Ralston 2S", _ => "Euler" })
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut self.generation.sample_solver, "euler".to_owned(), "Euler");
                                        ui.selectable_value(&mut self.generation.sample_solver, "res_multistep".to_owned(), "RES Multistep");
                                        ui.selectable_value(&mut self.generation.sample_solver, "ralston_2s".to_owned(), "Ralston 2S (slower)");
                                    });
                                ui.label("Seed");
                                ui.add(egui::DragValue::new(&mut self.generation.seed).speed(1.0).clamp_range(-1..=i64::MAX));
                                ui.end_row();
                            });
                            egui::CollapsingHeader::new("Long-video windowing").default_open(false).show(ui, |ui| {
                                egui::Grid::new("generation_window_grid").num_columns(4).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                                    ui.label("Window size");
                                    ui.add(egui::DragValue::new(&mut self.generation.sliding_window_size).clamp_range(17..=362).suffix(" frames"));
                                    ui.label("Overlap");
                                    ui.add(egui::DragValue::new(&mut self.generation.sliding_window_overlap).clamp_range(1..=107).suffix(" frames"));
                                    ui.end_row();
                                    ui.label("Discard tail");
                                    ui.add(egui::DragValue::new(&mut self.generation.discard_last_frames).clamp_range(0..=30).suffix(" frames"));
                                    ui.label("");
                                    ui.label("");
                                    ui.end_row();
                                });
                                ui.small("WanGP-compatible overlap values are rounded to supported increments (1, 18, 35 or 52 frames).");
                            });
                        });
                    });
                });

                ui.add_space(8.0);
                ui.columns(2, |columns| {
                    columns[0].vertical(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.heading("05  ·  REFERENCE IMAGES");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.button("Clear all").clicked() { self.reference_images.clear(); self.reference_thumbnails.clear(); self.selected_reference = None; self.preview_texture = None; self.preview_texture_path = None; }
                                    if ui.button("Add images…").clicked() {
                                        self.reference_images.extend(rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp"]).pick_files().unwrap_or_default());
                                        self.reference_images.sort();
                                        self.reference_images.dedup();
                                        if self.selected_reference.is_none() && !self.reference_images.is_empty() { self.selected_reference = Some(0); }
                                        self.preview_texture_path = None;
                                        self.preview_texture = None;
                                    }
                                });
                            });
                            if self.reference_images.is_empty() {
                                ui.weak("No reference images selected. Add images to preview them here and in the floating Preview window.");
                            } else {
                                let mut remove = Vec::new();
                                egui::ScrollArea::horizontal().max_height(156.0).show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        for (index, path) in self.reference_images.iter().enumerate() {
                                            ui.vertical(|ui| {
                                                let selected = self.selected_reference == Some(index);
                                                if let Some(texture) = self.reference_thumbnails.get(path) {
                                                    if ui.add(egui::ImageButton::new((texture.id(), egui::vec2(112.0, 112.0)))).clicked() {
                                                        self.selected_reference = Some(index);
                                                        self.preview_texture_path = None;
                                                    }
                                                } else if ui.add_sized([112.0, 112.0], egui::Button::new("Load\npreview")).clicked() {
                                                    if let Ok(image) = image::open(path) {
                                                        let thumb = image.thumbnail(224, 224).into_rgba8();
                                                        let size = [thumb.width() as usize, thumb.height() as usize];
                                                        let color = egui::ColorImage::from_rgba_unmultiplied(size, thumb.as_raw());
                                                        self.reference_thumbnails.insert(path.clone(), ctx.load_texture(format!("reference-thumb-{}", index), color, egui::TextureOptions::LINEAR));
                                                    }
                                                    self.selected_reference = Some(index);
                                                    self.preview_texture_path = None;
                                                }
                                                ui.add_sized([116.0, 34.0], egui::Label::new(path.file_name().unwrap_or_default().to_string_lossy()).wrap());
                                                if selected { ui.weak("Selected"); }
                                                if ui.small_button("Remove").clicked() { remove.push(index); }
                                            });
                                        }
                                    });
                                });
                                for index in remove.into_iter().rev() {
                                    let removed_path = self.reference_images.remove(index);
                                    self.reference_thumbnails.remove(&removed_path);
                                    if self.selected_reference == Some(index) { self.selected_reference = None; }
                                    else if self.selected_reference.is_some_and(|selected| selected > index) { self.selected_reference = self.selected_reference.map(|selected| selected - 1); }
                                }
                                if self.reference_images.is_empty() { self.selected_reference = None; }
                                else if self.selected_reference.is_none_or(|i| i >= self.reference_images.len()) { self.selected_reference = Some(0); }
                                if ui.button("Open large preview").clicked() { self.show_preview_window = true; }
                            }
                        });
                    });
                    columns[1].vertical(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.heading("06  ·  RUN");
                            ui.horizontal(|ui| {
                                if ui.button("Load components").clicked() { self.load_components(); }
                                if ui.button("Prepare inference").clicked() { self.prepare_inference_dry_run(); }
                                if ui.button("Run Qwen3-VL + H3 text conditioning").clicked() { self.run_text_conditioning(); }
                                let can_generate=self.native_cuda.is_some()&&self.mapped_checkpoint.is_some()&&self.mapped_visual_vae.is_some()&&self.mapped_audio_vae.is_some()&&self.mapped_text_encoder.is_some()&&self.model_configs.is_some();
                                if ui.add_enabled(can_generate && !self.generation_running,egui::Button::new(if self.generation_running { "Generating…" } else { "Generate video" })).clicked(){self.run_generation();}
                            });
                            ui.add_space(5.0);
                            ui.add(egui::TextEdit::multiline(&mut self.preparation_report).desired_rows(7).desired_width(ui.available_width()).interactive(true));
                            ui.add(egui::TextEdit::multiline(&mut self.text_conditioning_report).desired_rows(5).desired_width(ui.available_width()).interactive(true));
                        });
                    });
                });

                ui.separator();
                ui.horizontal(|ui| {
                    ui.heading("CUDA");
                    if ui.button("Detect / reload CUDA").clicked() {
                        match native_cuda::NativeCuda::load() {
                            Ok(runtime) => {
                                self.cuda_report = runtime.report().to_owned();
                                self.cuda_test_report = runtime.self_test()
                                    .unwrap_or_else(|error| format!("cuBLAS self-test FAILED — {error:#}"));
                                self.native_cuda = Some(runtime);
                                self.gpu_memory_report = match self.native_cuda.as_ref().unwrap().memory_info(0) {
                                    Ok((free, total)) => format!("VRAM: {:.2} GiB free / {:.2} GiB total", free as f64 / 1_073_741_824.0, total as f64 / 1_073_741_824.0),
                                    Err(error) => format!("VRAM query failed: {error:#}"),
                                };
                            }
                            Err(error) => {
                                self.native_cuda = None;
                                self.cuda_report = format!("CUDA unavailable: {error:#}");
                                self.cuda_test_report = format!("cuBLAS self-test unavailable: {error:#}");
                                self.gpu_memory_report = "VRAM unavailable".to_owned();
                            }
                        }
                    }
                });
                ui.label(if self.native_cuda.is_some() { "Native CUDA backend loaded" } else { "Native CUDA backend not loaded" });
                ui.label(&self.gpu_memory_report);
                ui.label(&self.cuda_test_report);
                egui::CollapsingHeader::new("CUDA details and errors").default_open(false).show(ui, |ui| {
                    ui.add(egui::TextEdit::multiline(&mut self.cuda_report)
                        .desired_rows(6).desired_width(ui.available_width()).interactive(true));
                    if ui.button("Copy CUDA report").clicked() { ctx.copy_text(self.cuda_report.clone()); }
                });

                if let Some(mapped) = &self.mapped_checkpoint {
                    egui::CollapsingHeader::new("Advanced tensor tools").default_open(false).show(ui, |ui| {
                        ui.label(format!("Tensor examples: {}", mapped.tensor_names().take(8).collect::<Vec<_>>().join(", ")));
                        ui.horizontal(|ui| {
                            ui.label("Tensor");
                            ui.text_edit_singleline(&mut self.tensor_name);
                            if ui.add_enabled(self.native_cuda.is_some() && !self.tensor_name.is_empty(),
                                egui::Button::new("Upload BF16 to GPU")).clicked() {
                                match self.native_cuda.as_ref().unwrap().upload_bf16_tensor(mapped, &self.tensor_name, 0) {
                                    Ok(tensor) => {
                                        self.upload_report = format!("GPU 0 resident — BF16 {:?}, {:.2} MiB", tensor.shape, tensor.bytes as f64 / 1_048_576.0);
                                        self.uploaded_tensor = Some(tensor);
                                    }
                                    Err(error) => {
                                        self.upload_report = format!("UPLOAD FAILED — {error:#}");
                                        self.uploaded_tensor = None;
                                    }
                                }
                            }
                        });
                        ui.add(egui::TextEdit::multiline(&mut self.upload_report).desired_rows(2).interactive(true));
                    });
                }

                egui::CollapsingHeader::new("GPU kernel diagnostics").default_open(false).show(ui, |ui| {
                    let tests: [(&str, &mut String, fn(&native_cuda::NativeCuda) -> anyhow::Result<String>); 10] = [
                        ("cuBLAS", &mut self.cuda_test_report, native_cuda::NativeCuda::self_test),
                        ("Tensor transfer / GEMM", &mut self.tensor_test_report, native_cuda::NativeCuda::tensor_test),
                        ("BF16 Tensor Core GEMM", &mut self.bf16_test_report, native_cuda::NativeCuda::bf16_test),
                        ("BF16 Linear layout", &mut self.linear_test_report, native_cuda::NativeCuda::linear_bf16_test),
                        ("RMSNorm", &mut self.rmsnorm_test_report, native_cuda::NativeCuda::rmsnorm_test),
                        ("SwiGLU", &mut self.swiglu_test_report, native_cuda::NativeCuda::swiglu_test),
                        ("Three-axis RoPE", &mut self.rope_test_report, native_cuda::NativeCuda::rope_3axis_test),
                        ("Packed attention", &mut self.attention_test_report, native_cuda::NativeCuda::attention_reference_test),
                        ("AdaLN table", &mut self.adaln_test_report, native_cuda::NativeCuda::pruned_adaln_table_test),
                        ("Transformer block", &mut self.block_test_report, native_cuda::NativeCuda::transformer_block_smoke_test),
                    ];
                    for (label, report, test) in tests {
                        ui.horizontal(|ui| {
                            if ui.add_enabled(self.native_cuda.is_some(), egui::Button::new(format!("Run {label}"))).clicked() {
                                *report = test(self.native_cuda.as_ref().unwrap()).unwrap_or_else(|error| format!("FAIL — {error:#}"));
                            }
                            ui.add(egui::TextEdit::singleline(report).desired_width(ui.available_width()).interactive(true));
                        });
                    }
                    if ui.button("Copy kernel test results").clicked() {
                        ctx.copy_text(format!("cuBLAS: {}\nTensor: {}\nBF16: {}\nLinear: {}\nRMSNorm: {}\nSwiGLU: {}\nRoPE: {}\nAttention: {}\nAdaLN: {}\nBlock: {}",
                            self.cuda_test_report, self.tensor_test_report, self.bf16_test_report, self.linear_test_report,
                            self.rmsnorm_test_report, self.swiglu_test_report, self.rope_test_report,
                            self.attention_test_report, self.adaln_test_report, self.block_test_report));
                    }
                });
                ui.add_space(8.0);
                ui.label("Checkpoint inspection and CUDA primitives are available; end-to-end H3 video inference is not yet implemented.");
            });
        });
    }
}

fn main() -> eframe::Result<()> {
    let icon = image::load_from_memory(include_bytes!("../assets/legija-512.png")).ok().map(|image| {
        let rgba = image.into_rgba8();
        let (width, height) = rgba.dimensions();
        egui::IconData { rgba: rgba.into_raw(), width, height }
    });
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([1600.0, 900.0])
        .with_min_inner_size([1280.0, 720.0]);
    if let Some(icon) = icon { viewport = viewport.with_icon(icon); }
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    eframe::run_native("H3 Studio", options, Box::new(|_cc| Ok(Box::<H3Studio>::default())))
}
