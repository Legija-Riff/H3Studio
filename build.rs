fn main() {
    println!("cargo:rerun-if-changed=assets/legija.ico");
    #[cfg(target_os = "windows")]
    {
        let mut resources = winres::WindowsResource::new();
        resources.set_icon("assets/legija.ico");
        resources
            .compile()
            .expect("failed to embed Legija application icon");
    }
}
