fn main() {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    println!("cargo:rustc-link-search={dir}");
    println!("cargo:rustc-link-arg-bins=-Tlink.x");
    println!("cargo:rerun-if-changed=link.x");
    println!("cargo:rerun-if-changed=src/generated.rs");
    println!("cargo:rustc-check-cfg=cfg(text_sink)");
    let src = std::fs::read_to_string(format!("{dir}/src/generated.rs")).unwrap_or_default();
    if src.contains("pub const TEXT_SINK: bool = true;") {
        println!("cargo:rustc-cfg=text_sink");
    }
}
