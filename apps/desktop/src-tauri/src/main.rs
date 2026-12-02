#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod job;
mod runtime;

use std::io;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use tauri::webview::{NewWindowResponse, Url};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    IDYES, MB_ICONERROR, MB_ICONWARNING, MB_OK, MB_TOPMOST, MB_YESNO, MessageBoxW,
};

use runtime::{Backend, StopState};

fn allowed_navigation(url: &Url, port: u16) -> bool {
    url.scheme() == "http"
        && url.host_str() == Some("127.0.0.1")
        && url.port_or_known_default() == Some(port)
        && url.username().is_empty()
        && url.password().is_none()
}

fn native_message(text: &str, flags: u32) -> i32 {
    let caption: Vec<u16> = "NeuralForge Studio".encode_utf16().chain([0]).collect();
    let text: Vec<u16> = text.encode_utf16().chain([0]).collect();
    unsafe {
        MessageBoxW(
            null_mut(),
            text.as_ptr(),
            caption.as_ptr(),
            flags | MB_TOPMOST,
        )
    }
}

fn request_shutdown(backend: &Mutex<Backend>) -> io::Result<bool> {
    let mut backend = backend
        .lock()
        .map_err(|_| io::Error::other("Runtime state is unavailable"))?;
    if backend.stop(false)? == StopState::Stopped {
        return Ok(true);
    }
    let answer = native_message(
        "Training is active. Cancel the run and close Studio?",
        MB_YESNO | MB_ICONWARNING,
    );
    if answer != IDYES {
        return Ok(false);
    }
    Ok(backend.stop(true)? == StopState::Stopped)
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }))
        .setup(|app| {
            let backend = Backend::start()?;
            let port = backend.port();
            let url = Url::parse(&format!("http://127.0.0.1:{port}/"))?;
            let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("NeuralForge Studio")
                .inner_size(1440.0, 900.0)
                .min_inner_size(940.0, 660.0)
                .on_navigation(move |url| allowed_navigation(url, port))
                .on_new_window(|_, _| NewWindowResponse::Deny)
                .build()?;
            let runtime = Arc::new(Mutex::new(backend));
            let closing = Arc::new(AtomicBool::new(false));
            let closing_window = window.clone();
            window.on_window_event(move |event| {
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    if closing.swap(true, Ordering::AcqRel) {
                        return;
                    }
                    let runtime = runtime.clone();
                    let closing_window = closing_window.clone();
                    let closing = closing.clone();
                    thread::spawn(move || {
                        match request_shutdown(&runtime) {
                            Ok(true) if closing_window.destroy().is_ok() => return,
                            Ok(false) => {}
                            _ => {
                                native_message(
                                    "Studio could not finish runtime shutdown. Try closing again.",
                                    MB_OK | MB_ICONERROR,
                                );
                            }
                        }
                        closing.store(false, Ordering::Release);
                    });
                }
            });
            Ok(())
        })
        .run(tauri::generate_context!());

    if let Err(error) = app {
        eprintln!("NeuralForge Desktop: {error}");
        native_message(
            "Studio could not start. Check its configured Python runtime and Studio assets.",
            MB_OK | MB_ICONERROR,
        );
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_navigation_is_limited_to_the_owned_origin() {
        let accepts = |href: &str| allowed_navigation(&Url::parse(href).unwrap(), 8765);
        assert!(accepts("http://127.0.0.1:8765/projects"));
        for foreign in [
            "http://127.0.0.1:8766/",
            "https://127.0.0.1:8765/",
            "http://localhost:8765/",
            "http://127.0.0.1.example:8765/",
            "http://guest@127.0.0.1:8765/",
            "file:///C:/file.html",
        ] {
            assert!(!accepts(foreign));
        }
    }
}
