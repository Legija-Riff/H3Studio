#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod model;
mod safetensors;
mod cuda;

use backend::GenerationConfig;
use eframe::egui;
use model::{Architecture, ModelVariant};
use std::{
    path::PathBuf,
    sync::mpsc::{self, Receiver},
};

struct H3Studio {
    architecture: Architecture,
    variant: ModelVariant,
    wangp_root: String,
    python_exe: String,
    output_dir: String,
    image_start: String,
    image_end: String,
    image_refs: Vec<PathBuf>,
    video_source: String,
    audio_guide: String,
    prompt: String,
    duration: f32,
    fps: u32,
    checkpoint: Option<PathBuf>,
    checkpoint_report: String,
    cuda_report: String,
    backend_log: Vec<String>,
    backend_rx: Option<Receiver<String>>,
    generating: bool,
    branding: Option<egui::TextureHandle>,
}

impl Default for H3Studio {
    fn default() -> Self {
        Self {
            architecture: Architecture::Fl2va,
            variant: ModelVariant::Pruned20B,
            wangp_root: String::new(),
            python_exe: "python".to_owned(),
            output_dir: String::new(),
            image_start: String::new(),
            image_end: String::new(),
            image_refs: Vec::new(),
            video_source: String::new(),
            audio_guide: String::new(),
            prompt: String::new(),
            duration: 5.0,
            fps: 24,
            checkpoint: None,
            checkpoint_report: "No checkpoint inspected.".to_owned(),
            cuda_report: cuda::probe().unwrap_or_else(|e| format!("CUDA unavailable: {e:#}")),
            backend_log: vec![
                "Inference is provided by a separately installed WanGP runtime.".to_owned(),
                "Set the WanGP folder containing shared/api.py, then submit a generation.".to_owned(),
            ],
            backend_rx: None,
            generating: false,
            branding: None,
        }
    }
}

impl H3Studio {
    fn start_generation(&mut self) {
        let (tx, rx) = mpsc::channel();
        let config = GenerationConfig {
            python: self.python_exe.trim().to_owned(),
            wangp_root: PathBuf::from(self.wangp_root.trim()),
            model_type: self.architecture.id(self.variant).to_owned(),
            prompt: self.prompt.clone(),
            duration_seconds: self.duration,
            fps: self.fps,
            output_dir: if self.output_dir.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(self.output_dir.trim()))
            },
            image_start: if self.image_start.trim().is_empty() { None } else { Some(PathBuf::from(self.image_start.trim())) },
            image_end: if self.image_end.trim().is_empty() { None } else { Some(PathBuf::from(self.image_end.trim())) },
            image_refs: self.image_refs.clone(),
            video_source: if self.video_source.trim().is_empty() { None } else { Some(PathBuf::from(self.video_source.trim())) },
            audio_guide: if self.audio_guide.trim().is_empty() { None } else { Some(PathBuf::from(self.audio_guide.trim())) },
        };
        match backend::start_generation(config, tx) {
            Ok(()) => {
                self.backend_rx = Some(rx);
                self.generating = true;
                self.backend_log.clear();
                self.backend_log.push("Starting WanGP inference session…".to_owned());
            }
            Err(error) => self.backend_log.push(format!("Cannot start: {error:#}")),
        }
    }

    fn poll_backend(&mut self) {
        let mut finished = false;
        if let Some(rx) = &self.backend_rx {
            while let Ok(message) = rx.try_recv() {
                if message == "__H3STUDIO_JOB_FINISHED__" {
                    finished = true;
                } else {
                    self.backend_log.push(message);
                }
            }
        }
        if finished {
            self.generating = false;
            self.backend_rx = None;
        }
        if self.backend_log.len() > 300 {
            self.backend_log.drain(0..self.backend_log.len() - 300);
        }
    }
}

impl eframe::App for H3Studio {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_backend();
        if self.branding.is_none() {
            let decoded = image::load_from_memory(include_bytes!("../assets/legija-512.png"))
                .expect("shared Legija branding PNG must be present in the build");
            let rgba = decoded.to_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let pixels = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            self.branding = Some(ctx.load_texture("legija-branding", pixels, egui::TextureOptions::LINEAR));
        }
        if self.generating {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                if let Some(branding) = &self.branding {
                    ui.image((branding.id(), egui::vec2(68.0, 68.0)));
                }
                ui.vertical(|ui| {
                    ui.heading("H3 Studio");
                    ui.label("MiniMax H3 · FL2VA / Ref2VA · Native Windows front end");
                });
            });
            ui.separator();

            ui.heading("Inference runtime");
            ui.horizontal(|ui| {
                ui.label("WanGP folder:");
                ui.text_edit_singleline(&mut self.wangp_root);
                if ui.button("Browse…").clicked() {
                    if let Some(path) = rfd::FileDialog::new().pick_folder() {
                        self.wangp_root = path.display().to_string();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Python:");
                ui.text_edit_singleline(&mut self.python_exe);
                ui.label("Output:");
                ui.text_edit_singleline(&mut self.output_dir);
                if ui.button("…").clicked() {
                    if let Some(path) = rfd::FileDialog::new().pick_folder() {
                        self.output_dir = path.display().to_string();
                    }
                }
            });
            ui.separator();

            ui.heading("Model");
            ui.horizontal(|ui| {
                ui.label("Pipeline:");
                egui::ComboBox::from_id_salt("architecture")
                    .selected_text(self.architecture.label())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.architecture, Architecture::Fl2va, "FL2VA");
                        ui.selectable_value(&mut self.architecture, Architecture::Ref2va, "Ref2VA");
                    });
                ui.label("Variant:");
                egui::ComboBox::from_id_salt("variant")
                    .selected_text(self.variant.label())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.variant, ModelVariant::Pruned20B, "Pruned 20B");
                        ui.selectable_value(&mut self.variant, ModelVariant::Original33B, "Original 33B");
                    });
            });
            ui.label(format!("WanGP model type: {}", self.architecture.id(self.variant)));
            ui.separator();

            ui.heading("Reference media (optional)");
            ui.horizontal(|ui| {
                ui.label("First frame:");
                ui.text_edit_singleline(&mut self.image_start);
                if ui.button("Browse##start").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg", "webp"]).pick_file() {
                        self.image_start = path.display().to_string();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Last frame:");
                ui.text_edit_singleline(&mut self.image_end);
                if ui.button("Browse##end").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg", "webp"]).pick_file() {
                        self.image_end = path.display().to_string();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Reference images:");
                if ui.button("Add images…").clicked() {
                    if let Some(paths) = rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg", "webp"]).pick_files() {
                        self.image_refs.extend(paths);
                    }
                }
                if ui.button("Clear").clicked() {
                    self.image_refs.clear();
                }
                ui.label(format!("{} selected", self.image_refs.len()));
            });
            for path in &self.image_refs {
                ui.label(path.display().to_string());
            }
            ui.horizontal(|ui| {
                ui.label("Reference video:");
                ui.text_edit_singleline(&mut self.video_source);
                if ui.button("Browse##video").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Video", &["mp4", "mov", "webm"]).pick_file() {
                        self.video_source = path.display().to_string();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Audio guide:");
                ui.text_edit_singleline(&mut self.audio_guide);
                if ui.button("Browse##audio").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Audio", &["wav", "mp3", "flac", "m4a"]).pick_file() {
                        self.audio_guide = path.display().to_string();
                    }
                }
            });
            ui.separator();

            ui.heading("Generation");
            ui.label("Prompt");
            ui.add(egui::TextEdit::multiline(&mut self.prompt).desired_rows(6).hint_text("Describe the video and synchronized audio…"));
            ui.horizontal(|ui| {
                ui.label("Duration (seconds):");
                ui.add(egui::DragValue::new(&mut self.duration).range(1.0..=120.0).speed(0.5));
                ui.label("FPS:");
                ui.add(egui::DragValue::new(&mut self.fps).range(1..=60));
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(!self.generating, egui::Button::new("Generate video")).clicked() {
                    self.start_generation();
                }
                if self.generating {
                    ui.spinner();
                    ui.label("WanGP is processing…");
                }
            });
            ui.separator();

            ui.heading("Backend activity");
            egui::ScrollArea::vertical().max_height(170.0).stick_to_bottom(true).show(ui, |ui| {
                for line in &self.backend_log {
                    ui.label(line);
                }
            });
            ui.separator();

            ui.collapsing("Checkpoint header inspector", |ui| {
                if ui.button("Select Safetensors checkpoint").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Safetensors", &["safetensors", "sft"]).pick_file() {
                        self.checkpoint_report = match safetensors::inspect(&path) {
                            Ok(report) => format!("VALID HEADER\n{} tensors\n{}", report.tensor_count, report.summary),
                            Err(error) => format!("INVALID CHECKPOINT\n{error:#}"),
                        };
                        self.checkpoint = Some(path);
                    }
                }
                if let Some(path) = &self.checkpoint {
                    ui.label(path.display().to_string());
                }
                ui.label(&self.checkpoint_report);
            });
            ui.collapsing("CUDA device diagnostics", |ui| {
                ui.label(&self.cuda_report);
                ui.label("CUDA detection is diagnostic only; model execution is performed by WanGP.");
            });
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 820.0])
            .with_min_inner_size([680.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native("H3 Studio", options, Box::new(|_cc| Ok(Box::<H3Studio>::default())))
}
