fn main() {
    #[cfg(target_os = "windows")]
    {
        let mut resource = winres::WindowsResource::new();
        resource.set_icon("assets/legija.ico");
        resource.set("FileDescription", "H3 Studio — Native MiniMax H3");
        resource.set("ProductName", "H3 Studio");
        resource.set("OriginalFilename", "h3-studio.exe");
        if let Err(error) = resource.compile() {
            panic!("failed to embed H3 Studio application icon: {error}");
        }
    }
    println!("cargo:rerun-if-changed=assets/legija.ico");
}
