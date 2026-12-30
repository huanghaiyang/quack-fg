//! 构建脚本：把 assets/icon.ico 作为 Windows 可执行文件图标与版本资源嵌入 exe。

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let icon = manifest_dir.join("assets").join("icon.ico");
    if icon.exists() {
        #[cfg(target_os = "windows")]
        {
            let mut res = winresource::WindowsResource::new();
            res.set_icon(icon.to_str().unwrap());
            res.set("ProductName", "quack-fg");
            res.set("FileDescription", "quack-fg — Windows 实时帧生成叠加层（GPU 光流插帧）");
            res.set("CompanyName", "quack-fg");
            res.set("LegalCopyright", "MIT License");
            if let Err(e) = res.compile() {
                println!("cargo:warning=嵌入 Windows 图标失败: {e}");
            }
        }
    }
}