# Phase 04 Professional Product

Fondasi desktop internal memperluas Studio yang sudah terpasang di workspace. Preview Windows membuka build Studio yang sama dalam mode aplikasi Microsoft Edge. Host Tauri tersedia sebagai source untuk validasi toolchain dan installer berikutnya.

## Host dan batas keamanan

Host menggunakan mutex Windows berdasarkan direktori state, lalu memulai interpreter absolut yang disetujui. Runtime membaca nonce dan versi protokol lewat stdin privat, memesan port loopback dari OS, dan mengirim readiness setelah layanan serta katalog siap. Host mencocokkan nonce dan memeriksa health lewat HTTP loopback sebelum membuka UI. Sesi HTTP memakai token dan pemeriksaan Host serta Origin dari Studio.

Job Object Windows menahan proses Python dan worker yang dimilikinya. Permintaan shutdown memeriksa lease training sebelum menolak pekerjaan baru. Preview menunggu training aktif selesai saat jendela ditutup. Kontrol backend menyediakan respons busy dan menerima pembatalan hanya ketika host mengirim izin eksplisit. Host Tauri memerlukan verifikasi bootstrap WebView dan perilaku jendela tersendiri.

Preview menggunakan state terpisah dari `.neural-forge` workspace. Pembukaan otomatis atau migrasi draft dan dataset lama masih tercatat sebagai pekerjaan Phase 04.

## Runtime CPU

Builder Windows memilih wheel dari `uv.lock`, membuat wheel NEURALFORGE, dan menyusun manifest hash bersama base Python. Runtime Manager menerima digest manifest dari operator, memeriksa file yang dijanjikan, membuat venv di lokasi final kandidat, lalu memasang wheel secara offline. Update pointer aktif terjadi setelah smoke test CPU. Driver dan pemilihan perangkat CUDA tetap menjadi jalur tersendiri.

Panduan dan batas distribusi internal ada di [Runtime Manager](../../distribution/windows/RUNTIME.md). Bukti smoke test dan hasil verifikasi tersimpan di [evidence desktop](../../evidence/desktop-preview/README.md).

## Status milestone

| Milestone | Hasil dan pekerjaan terbuka |
| --- | --- |
| M4.1 Desktop foundation | Host backend, preview Windows, dan provisioning CPU tersedia. Build Tauri/MSVC, NSIS, signing, clean VM, dan CUDA masih terbuka. |
| M4.2 Resilience & jobs | Shutdown menjaga lease worker. Migrasi, pemulihan lintas restart, dan antrean durable masih terbuka. |
| M4.3 Model portability | Ekspor arsitektur Python Phase 02 tersedia. Bundle terlatih, model registry, inference dari checkpoint, dan ONNX masih terbuka. |
| M4.4 Product experience | Help lokal dan latihan XOR tersedia. Audit aksesibilitas dan lokalisasi menyeluruh masih terbuka. |
| M4.5–M4.6 Beta dan review | Gate G1–G4 dan uji eksternal masih terbuka. |
