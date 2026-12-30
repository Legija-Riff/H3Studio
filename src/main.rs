#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod model;
mod safetensors;
mod cuda;

use eframe::egui;
use model::{Architecture, ModelVariant};
use std::path::PathBuf;

struct H3Studio {
    architecture: Architecture,
    variant: ModelVariant,
    checkpoint: Option<PathBuf>,
    checkpoint_report: String,
    cuda_report: String,
}

impl Default for H3Studio {
    fn default() -> Self {
        Self {
            architecture: Architecture::Fl2va,
            variant: ModelVariant::Pruned20B,
            checkpoint: None,
            checkpoint_report: "No checkpoint inspected.".to_owned(),
            cuda_report: cuda::probe().unwrap_or_else(|e| format!("CUDA unavailable: {e:#}")),
        }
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

            if ui.button("Select Safetensors checkpoint").clicked() {
                if let Some(path) = rfd::FileDialog::new().add_filter("Safetensors", &["safetensors", "sft"]).pick_file() {
                    self.checkpoint_report = match safetensors::inspect(&path) {
                        Ok(report) => format!("VALID HEADER\n{} tensors\n{}\n", report.tensor_count, report.summary),
                        Err(error) => format!("INVALID CHECKPOINT\n{error:#}"),
                    };
                    self.checkpoint = Some(path);
                }
            }
            if let Some(path) = &self.checkpoint {
                ui.label(path.display().to_string());
            }
            ui.add(egui::TextEdit::multiline(&mut self.checkpoint_report).desired_rows(5).interactive(false));
            ui.separator();
            ui.heading("CUDA device");
            ui.add(egui::TextEdit::multiline(&mut self.cuda_report).desired_rows(3).interactive(false));
            ui.separator();
            ui.colored_label(egui::Color32::YELLOW,
                "Inference backend is not yet implemented. This build validates checkpoint headers and detects the NVIDIA CUDA driver; it does not generate video.");
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([760.0, 600.0]).with_min_inner_size([600.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native("H3 Studio", options, Box::new(|_cc| Ok(Box::<H3Studio>::default())))
}
