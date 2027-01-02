use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// All mutable application data stays beside the executable for portable installs.
#[derive(Clone, Debug)]
pub struct AppPaths {
    pub root: PathBuf,
    pub conf: PathBuf,
    pub model_configs: PathBuf,
    pub models: PathBuf,
    pub outputs: PathBuf,
    pub cache: PathBuf,
    pub logs: PathBuf,
}

impl AppPaths {
    pub fn initialize() -> Result<Self> {
        let executable = std::env::current_exe().context("locating H3 Studio executable")?;
        let root = executable.parent().context("executable has no parent directory")?.to_path_buf();
        Self::initialize_at(root)
    }

    fn initialize_at(root: PathBuf) -> Result<Self> {
        let conf = root.join("conf");
        let model_configs = conf.join("model-configs");
        let paths = Self {
            root: root.clone(),
            conf: conf.clone(),
            model_configs: model_configs.clone(),
            models: root.join("models"),
            outputs: root.join("outputs"),
            cache: root.join("cache"),
            logs: root.join("logs"),
        };
        for directory in [&paths.conf, &paths.model_configs, &paths.models, &paths.outputs, &paths.cache, &paths.logs] {
            std::fs::create_dir_all(directory).with_context(|| format!("creating portable directory {}", directory.display()))?;
        }

        // These are exact configuration files shipped with the application.
        // They are materialized once; user edits are never overwritten.
        let embedded = [
            ("FL2VA/transformer/config.json", include_str!("../assets/config/FL2VA/transformer/config.json")),
            ("Ref2VA/transformer/config.json", include_str!("../assets/config/Ref2VA/transformer/config.json")),
            ("FL2VA/vae/config.json", include_str!("../assets/config/FL2VA/vae/config.json")),
            ("FL2VA/audio_vae/config.json", include_str!("../assets/config/FL2VA/audio_vae/config.json")),
            ("Ref2VA/vae/config.json", include_str!("../assets/config/Ref2VA/vae/config.json")),
            ("Ref2VA/audio_vae/config.json", include_str!("../assets/config/Ref2VA/audio_vae/config.json")),
        ];
        for (relative, contents) in embedded {
            write_once(&model_configs.join(relative), contents)?;
        }
        write_once(&conf.join("app.json"), include_str!("../assets/config/app.json"))?;
        Ok(paths)
    }
}

fn write_once(path: &Path, contents: &str) -> Result<()> {
    if path.exists() { return Ok(()); }
    let parent = path.parent().context("configuration path has no parent")?;
    std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, contents).with_context(|| format!("writing {}", temporary.display()))?;
    match std::fs::rename(&temporary, path) {
        Ok(()) => Ok(()),
        Err(_error) if path.exists() => { let _ = std::fs::remove_file(&temporary); Ok(()) },
        Err(error) => Err(error).with_context(|| format!("installing {}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_start_materializes_portable_configuration_and_preserves_edits() {
        let root = std::env::temp_dir().join(format!("h3studio_portable_config_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let paths = AppPaths::initialize_at(root.clone()).unwrap();
        for relative in [
            "FL2VA/transformer/config.json", "FL2VA/vae/config.json", "FL2VA/audio_vae/config.json",
            "Ref2VA/transformer/config.json", "Ref2VA/vae/config.json", "Ref2VA/audio_vae/config.json",
        ] {
            assert!(paths.model_configs.join(relative).is_file(), "missing {relative}");
        }
        let app_json = paths.conf.join("app.json");
        std::fs::write(&app_json, "{\"user_setting\":true}").unwrap();
        AppPaths::initialize_at(root.clone()).unwrap();
        assert_eq!(std::fs::read_to_string(&app_json).unwrap(), "{\"user_setting\":true}");
        std::fs::remove_dir_all(root).unwrap();
    }
}
