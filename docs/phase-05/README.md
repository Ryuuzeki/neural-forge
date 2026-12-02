# Phase 05 Free Public Release

Amendment P5-A01 menetapkan akses gratis tanpa akun, aktivasi, atau pembatasan berdasarkan tier. Studio tetap memakai sesi loopback. Panel status menunjukkan alasan teknis seperti runtime belum diperiksa, worker sedang dipakai, atau perangkat di luar cakupan yang didukung.

## Fondasi lokal

- Pemeriksaan runtime dilakukan sesuai permintaan. Probe mengompilasi fixture NFIR dan memverifikasi forward dan backward CPU dalam proses terisolasi. Probe memakai lease yang sama dengan trainer. Pemeriksaan CUDA memerlukan pilihan eksplisit dan dicatat terpisah.
- Preferensi privasi tersimpan atomik di profil app. Default update manual dan diagnostic sharing off. Unduhan diagnostik membutuhkan pratinjau dan persetujuan tersendiri. Isi laporan dibatasi pada versi, status dan kode yang diizinkan. Code path ini tidak mengirimkan laporan.
- Pack Windows CPU internal dibangun dari base Python terverifikasi dan 29 wheel yang dikunci. Inventaris membedakan berkas aktual pack, metadata lisensi wheel, dan kandidat dependensi npm/Cargo. Bukti tersebut tersedia untuk peninjauan pemilik.
- Uji offline memakai runtime CPU terkelola yang dipasang dari pack Phase 05. Uji membatasi Chrome ke origin Studio dan memblokir akses jaringan eksternal pada socket yang digunakan proses Python fixture. Skenario meliputi save/reopen, validasi, dua epoch CPU, ekspor ZIP, dan unduhan diagnostik.

## Status rilis

| Area | Status |
| --- | --- |
| Fondasi produk gratis | Endpoint capability dan readiness, panel UI, inventaris, dan pack CPU internal tersedia. |
| Kepercayaan dan privasi | Preferensi lokal, review dan unduhan diagnostik tersedia. Signing publisher dan updater terverifikasi masih terbuka. |
| Distribusi publik | Installer, peninjauan hak distribusi dan syarat aplikasi, website, serta kanal unduhan publik masih terbuka. |
| G5 dan GA | G1–G4, audit security, matriks perangkat, uji eksternal, dan persetujuan pemilik masih terbuka. |

Repo ini berstatus kandidat internal. Inventaris belum memberikan keputusan hak redistribusi. Lihat [bukti Phase 05](../../evidence/release-foundation/README.md).
