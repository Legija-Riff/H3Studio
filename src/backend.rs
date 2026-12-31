use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::{Command, Stdio},
    sync::mpsc::Sender,
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

const BRIDGE_SOURCE: &str = include_str!("../backend/wangp_bridge.py");

#[derive(Clone, Debug)]
pub struct GenerationConfig {
    pub python: String,
    pub wangp_root: PathBuf,
    pub model_type: String,
    pub prompt: String,
    pub duration_seconds: f32,
    pub fps: u32,
    pub output_dir: Option<PathBuf>,
    pub image_start: Option<PathBuf>,
    pub image_end: Option<PathBuf>,
    pub image_refs: Vec<PathBuf>,
    pub video_source: Option<PathBuf>,
    pub audio_guide: Option<PathBuf>,
}

pub fn start_generation(config: GenerationConfig, tx: Sender<String>) -> Result<()> {
    if config.python.trim().is_empty() {
        anyhow::bail!("Python executable is empty");
    }
    if !config.wangp_root.join("shared").join("api.py").is_file() {
        anyhow::bail!("WanGP root does not contain shared/api.py");
    }
    if config.prompt.trim().is_empty() {
        anyhow::bail!("Prompt cannot be empty");
    }
    if !config.duration_seconds.is_finite() || config.duration_seconds <= 0.0 {
        anyhow::bail!("Duration must be a positive number of seconds");
    }
    let mut settings = json!({
        "model_type": config.model_type,
        "prompt": config.prompt,
        "video_length": format!("{}s", config.duration_seconds),
        "force_fps": config.fps,
    });
    if let Some(path) = config.image_start.as_ref() {
        settings["image_start"] = json!(path.to_string_lossy().to_string());
    }
    if let Some(path) = config.image_end.as_ref() {
        settings["image_end"] = json!(path.to_string_lossy().to_string());
    }
    if !config.image_refs.is_empty() {
        settings["image_refs"] = json!(config.image_refs.iter().map(|p| p.to_string_lossy().to_string()).collect::<Vec<_>>());
    }
    if let Some(path) = config.video_source.as_ref() {
        settings["video_source"] = json!(path.to_string_lossy().to_string());
    }
    if let Some(path) = config.audio_guide.as_ref() {
        settings["audio_guide"] = json!(path.to_string_lossy().to_string());
    }
    let settings_bytes = serde_json::to_vec_pretty(&settings)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let temp = std::env::temp_dir();
    let settings_path = temp.join(format!("h3studio-settings-{nonce}.json"));
    let bridge_path = temp.join(format!("h3studio-wangp-bridge-{nonce}.py"));
    fs::write(&settings_path, settings_bytes).context("writing temporary WanGP settings")?;
    fs::write(&bridge_path, BRIDGE_SOURCE).context("writing embedded WanGP bridge")?;

    thread::spawn(move || {
        let mut command = Command::new(&config.python);
        command
            .arg(&bridge_path)
            .arg("--root")
            .arg(&config.wangp_root)
            .arg("--settings")
            .arg(&settings_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(output) = config.output_dir.as_ref() {
            command.arg("--output-dir").arg(output);
        }

        let result = (|| -> Result<()> {
            let mut child = command.spawn().context("starting WanGP Python bridge")?;
            let stdout = child.stdout.take().context("opening bridge stdout")?;
            for line in BufReader::new(stdout).lines() {
                let line = line?;
                if let Ok(value) = serde_json::from_str::<Value>(&line) {
                    let kind = value.get("kind").and_then(Value::as_str).unwrap_or("message");
                    let display = match kind {
                        "progress" => format!(
                            "PROGRESS {}% — {} — {} / {}",
                            value.get("progress").and_then(Value::as_i64).unwrap_or(0),
                            value.get("phase").and_then(Value::as_str).unwrap_or(""),
                            value.get("current_step").map(Value::to_string).unwrap_or_default(),
                            value.get("total_steps").map(Value::to_string).unwrap_or_default(),
                        ),
                        "completed" => format!("COMPLETED: {}", value.get("files").map(Value::to_string).unwrap_or_default()),
                        "error" => format!("ERROR: {}", value.get("message").and_then(Value::as_str).unwrap_or("Unknown backend error")),
                        "log" => format!("{}: {}", value.get("level").and_then(Value::as_str).unwrap_or("LOG"), value.get("message").and_then(Value::as_str).unwrap_or("")),
                        _ => value.get("message").and_then(Value::as_str).unwrap_or(&line).to_owned(),
                    };
                    let _ = tx.send(display);
                } else {
                    let _ = tx.send(line);
                }
            }
            let status = child.wait().context("waiting for WanGP bridge")?;
            if !status.success() {
                let _ = tx.send(format!("BACKEND EXITED WITH CODE {:?}", status.code()));
            } else {
                let _ = tx.send("Backend process exited successfully.".to_owned());
            }
            Ok(())
        })();
        if let Err(error) = result {
            let _ = tx.send(format!("ERROR: {error:#}"));
        }
        let _ = fs::remove_file(settings_path);
        let _ = fs::remove_file(bridge_path);
        let _ = tx.send("__H3STUDIO_JOB_FINISHED__".to_owned());
    });
    Ok(())
}
