# Shell Tauri untuk Windows

Shell ini mengelola proses Studio untuk pengembangan internal. Tauri membuka WebView2 setelah runtime menyelesaikan handshake nonce melalui pipa privat dan menjawab pemeriksaan kesehatan HTTP. Navigasi dibatasi ke origin loopback yang diumumkan runtime. Renderer memakai API Studio melalui origin yang sama. Shell membuka satu jendela Studio dan mengarahkan peluncuran berikutnya ke jendela yang aktif. [Dokumentasi Tauri](https://v2.tauri.app/security/capabilities/)

Windows Job Object memiliki handle proses backend dan worker. Saat pengguna menutup jendela, shell meminta shutdown normal. Jika training masih aktif, pengguna dapat membatalkan training untuk menutup Studio atau membiarkan jendela tetap terbuka. [Windows Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)

## Jalankan dari source

Gunakan Windows x64 dengan WebView2, Rust MSVC, serta C++ Build Tools dan Windows SDK. Jalankan dari root repositori setelah environment Python terpasang dan Studio dibangun. Contoh ini memakai environment proyek yang dipilih secara eksplisit dan direktori data desktop tersendiri. [Prasyarat Tauri Windows](https://v2.tauri.app/start/prerequisites/)

```powershell
uv sync --locked
npm --prefix studio ci
npm --prefix studio run build

$env:NEURALFORGE_DESKTOP_PYTHON = (Resolve-Path '.venv/Scripts/python.exe').Path
$env:NEURALFORGE_DESKTOP_ASSETS = (Resolve-Path 'studio/dist').Path
$env:NEURALFORGE_DESKTOP_EXAMPLES = (Resolve-Path 'examples').Path
$env:NEURALFORGE_DESKTOP_STATE = Join-Path $env:LOCALAPPDATA 'NeuralForge/DesktopPreview'

Push-Location 'apps/desktop/src-tauri'
cargo test --locked --target x86_64-pc-windows-msvc
cargo run --locked --target x86_64-pc-windows-msvc
Pop-Location
```

## Status verifikasi

Konfigurasi diperiksa terhadap skema resmi Tauri v2. `cargo metadata --locked --no-deps` dan pemeriksaan format Rust berhasil dengan alat portable Rust 1.100.1. Build dan uji native masih membutuhkan C++ Build Tools serta library Windows SDK. Installer, pemilihan runtime otomatis, dan bootstrap cookie khusus WebView masih terbuka.
