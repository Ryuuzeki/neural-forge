[English](README.md) · Bahasa Indonesia

# NEURALFORGE

NEURALFORGE adalah alat lokal untuk merancang, memeriksa, melatih, dan mengekspor arsitektur neural network berbasis PyTorch. Di **Visual Architecture Studio**, pengguna menyusun layer pada kanvas, melihat shape di setiap port, dan menemukan kesalahan koneksi sebelum menjalankan training. Engine yang sama tersedia lewat CLI dan API Python sehingga pemeriksaan dapat diulang di skrip atau CI.

NFIR (*Neural Forge Intermediate Representation*) menyimpan graph sebagai JSON deklaratif. Satu graph bisa ditinjau sebagai diff Git, divalidasi, lalu dibangun menjadi `torch.nn.Module`. Untuk eksperimen tabular, Studio juga mengimpor CSV, membagi dataset, menghitung preprocessing dari subset train, dan menjalankan training CPU lokal. ZIP ekspor berisi definisi arsitektur PyTorch beserta metadata. Bobot terlatih dan statistik preprocessing memerlukan artefak tersendiri.

![Visual Architecture Studio menampilkan graph dan shape model](evidence/studio/studio.png)

## Mulai dalam lima perintah

Siapkan Git, `uv` ≥ 0.10, dan Node.js yang memenuhi `^20.19.0 || >=22.12.0`. `uv` dapat menyediakan Python 3.11. Profil CPU dari lockfile ditujukan untuk Windows x64 serta Linux x86-64. Unduhan pertama memerlukan akses ke registry dependensi.

```powershell
git clone https://github.com/Ryuuzeki/neural-forge.git
cd neural-forge
uv sync --locked
npm --prefix studio ci
npm --prefix studio run build
```

Jalankan `uv run --locked nf studio`, lalu buka [Studio lokal](http://127.0.0.1:8765). Pilih **Workspace → XOR classifier**, tunggu **Validated**, lalu buka **Training** untuk menjalankan eksperimen CPU awal. Pengguna repo privat perlu masuk dengan akun GitHub yang memiliki akses untuk mengkloningnya.

## Dokumentasi

| Dokumen | Isi |
| --- | --- |
| [Panduan penggunaan](docs/panduan/penggunaan.md) | Prasyarat, Studio, CLI, integrasi Python, NFIR, data lokal, desktop, pengujian dan pemecahan masalah. |
| [Referensi modul](docs/panduan/modul.md) | Tanggung jawab modul Python, frontend, shell Windows, distribusi, serta hubungan antarkomponen. |
| [Studi kasus](docs/panduan/studi-kasus.md) | Masalah, pendekatan, langkah yang bisa diulang, hasil terukur, dan batas kesimpulan. |
| [Spesifikasi NFIR](src/neural_forge/graph/nfir.schema.json) dan [contoh graph](examples/) | Kontrak JSON dan contoh siap pakai untuk graph minimal, MLP, CNN, residual, XOR dan regresi. |
| [Keputusan arsitektur](docs/decisions.md) dan [status Phase 05](docs/phase-05/README.md) | Evolusi desain, batas verifikasi rilis, dan [bukti pengujian](evidence/release-foundation/README.md). |

## Pemeriksaan cepat dari terminal

```powershell
uv run --locked nf doctor --json
uv run --locked nf validate examples/mlp.nfir.json --json
uv run --locked nf inspect examples/residual.nfir.json --json
uv run --locked nf compile examples/mlp.nfir.json --device cpu --seed 42
```

Repo ini berstatus kandidat internal Phase 05. Studio memakai loopback dan worker training CPU. Preview desktop Windows tersedia dari source, sementara installer publik, update bertanda tangan, dan validasi CUDA untuk Studio masih terbuka. Hak distribusi aplikasi dan bundel tercatat dalam [inventaris distribusi](docs/phase-05/LICENSE_INVENTORY.md).
