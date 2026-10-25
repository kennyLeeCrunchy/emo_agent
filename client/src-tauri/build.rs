fn main() {
    // 为自定义命令生成 allow-<command> 权限，供 capabilities/desktop.json 引用
    let attrs = tauri_build::Attributes::default().app_manifest(
        tauri_build::AppManifest::new().commands(&["get_deepseek_key", "set_deepseek_key"]),
    );
    tauri_build::try_build(attrs).expect("failed to run tauri-build");
}
