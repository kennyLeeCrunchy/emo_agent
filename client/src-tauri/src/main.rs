// Emo Agent desktop shell: spawn the Python backend, wait for /api/health,
// then show the backend-hosted web UI in a native window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const HEALTH_TIMEOUT: Duration = Duration::from_secs(120);
const POLL_INTERVAL: Duration = Duration::from_millis(500);

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("client/src-tauri must sit two levels below the repo root")
}

fn python_exe() -> PathBuf {
    if let Ok(path) = std::env::var("EMO_CLIENT_PYTHON") {
        return PathBuf::from(path);
    }
    let venv = repo_root().join(".venv/Scripts/python.exe");
    if venv.exists() {
        return venv;
    }
    // shortcut: dev machines run the backend from this conda env; packaged builds set EMO_CLIENT_PYTHON
    let conda = PathBuf::from("D:/Anaconda/envs/emotion-agent/python.exe");
    if conda.exists() {
        return conda;
    }
    venv
}

// 优先用固定端口段，让 IPC 权限白名单可以枚举这些 URL；全被占用才回退随机端口
const PREFERRED_PORTS: [u16; 9] = [7861, 7862, 7863, 7864, 7865, 7866, 7867, 7868, 7869];

fn port_is_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

fn free_port() -> u16 {
    for port in PREFERRED_PORTS {
        if port_is_free(port) {
            return port;
        }
    }
    let listener = TcpListener::bind("127.0.0.1:0").expect("cannot bind a local port");
    let port = listener.local_addr().expect("no local address").port();
    drop(listener);
    port
}

fn settings_path() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| repo_root().to_path_buf());
    let dir = base.join("EmoAgent");
    let _ = std::fs::create_dir_all(&dir);
    dir.join("settings.json")
}

fn read_deepseek_key() -> Option<String> {
    let data = std::fs::read_to_string(settings_path()).ok()?;
    let key = serde_json::from_str::<serde_json::Value>(&data)
        .ok()?
        .get("deepseek_api_key")?
        .as_str()?
        .trim()
        .to_string();
    if key.is_empty() { None } else { Some(key) }
}

#[tauri::command]
fn get_deepseek_key() -> Option<String> {
    read_deepseek_key()
}

#[tauri::command]
fn set_deepseek_key(key: String) -> Result<(), String> {
    let value = serde_json::json!({ "deepseek_api_key": key.trim() });
    let text = serde_json::to_string_pretty(&value).map_err(|err| err.to_string())?;
    std::fs::write(settings_path(), text).map_err(|err| err.to_string())
}

fn spawn_backend(port: u16, token: &str) -> std::io::Result<Child> {
    let mut command = Command::new(python_exe());
    command
        .args(["-m", "backend.run_fastapi", "--host", "127.0.0.1", "--port", &port.to_string()])
        .current_dir(repo_root())
        .env("EMO_AGENT_DESKTOP", "1")
        .env("EMO_AGENT_PUBLIC_MODE", "0")
        .env("EMO_AGENT_LOCAL_TOKEN", token)
        .env("PYTHONUNBUFFERED", "1");
    // 客户端设置里配置的 Key 优先于继承的环境变量
    if let Some(key) = read_deepseek_key() {
        command.env("DEEPSEEK_API_KEY", key);
    }
    #[cfg(windows)]
    command.creation_flags(CREATE_NO_WINDOW);
    command.spawn()
}

fn health_ok(port: u16) -> bool {
    // std-only probe: uvicorn answers /api/health with 200 once the app is importable
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let request = format!("GET /api/health HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n\r\n");
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut head = [0u8; 16];
    let Ok(n) = stream.read(&mut head) else {
        return false;
    };
    n >= 12 && &head[..7] == b"HTTP/1." && &head[9..12] == b"200"
}

fn kill_backend(mut child: Child) {
    let pid = child.id();
    drop(child.kill());
    #[cfg(windows)]
    {
        // kill the whole tree in case uvicorn spawned helpers
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
}

// release 构建没有控制台，启动失败必须用原生弹窗告知，否则表现为"双击没反应"
#[cfg(windows)]
fn fatal_messagebox(message: &str) {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    let wide = |text: &str| -> Vec<u16> {
        OsStr::new(text).encode_wide().chain(std::iter::once(0)).collect()
    };
    unsafe {
        windows_sys::Win32::UI::WindowsAndMessaging::MessageBoxW(
            std::ptr::null_mut(),
            wide(message).as_ptr(),
            wide("Emo Agent 客户端").as_ptr(),
            0x0000_0010, // MB_ICONERROR
        );
    }
}

#[cfg(not(windows))]
fn fatal_messagebox(_message: &str) {}

fn main() {
    let port = free_port();
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("Windows random source unavailable");
    let token: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    let mut child = match spawn_backend(port, &token) {
        Ok(child) => child,
        Err(err) => {
            let message = format!("无法启动 Python 后端: {err}");
            eprintln!("{message}");
            fatal_messagebox(&message);
            std::process::exit(1);
        }
    };

    let deadline = std::time::Instant::now() + HEALTH_TIMEOUT;
    loop {
        if health_ok(port) {
            break;
        }
        if let Ok(Some(status)) = child.try_wait() {
            let message = format!("后端进程提前退出: {status}");
            eprintln!("{message}");
            fatal_messagebox(&message);
            std::process::exit(1);
        }
        if std::time::Instant::now() >= deadline {
            eprintln!("后端 {HEALTH_TIMEOUT:?} 内未就绪，放弃");
            fatal_messagebox("后端 2 分钟内未就绪，已退出。请检查 Python 环境是否完整后重试。");
            kill_backend(child);
            std::process::exit(1);
        }
        std::thread::sleep(POLL_INTERVAL);
    }

    let url = format!("http://127.0.0.1:{port}/#emo-token={token}");
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![get_deepseek_key, set_deepseek_key])
        .manage(Mutex::new(Some(child)))
        .setup(move |app| {
            let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url.parse().expect("valid url")))
                .title("Emo Agent · 情绪陪伴")
                .decorations(false)
                .inner_size(1280.0, 860.0)
                .min_inner_size(960.0, 640.0)
                // WebView2 默认拒绝媒体权限；本应用只加载本地后端页面，录音授权是安全的
                .on_permission_request(|_webview, request| match request {
                    tauri::webview::PermissionKind::Microphone => tauri::webview::PermissionResponse::Allow,
                    _ => tauri::webview::PermissionResponse::Deny,
                })
                .build()?;
            // WebView2 下销毁最后一个窗口不一定结束事件循环，收到关闭请求时显式退出
            let handle = app.handle().clone();
            window.on_window_event(move |event| {
                if !matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                    return;
                }
                eprintln!("client: close requested, exiting");
                handle.exit(0);
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                let guard = app.state::<Mutex<Option<Child>>>();
                let child = guard.lock().unwrap().take();
                if let Some(child) = child {
                    kill_backend(child);
                }
            }
        });
}
