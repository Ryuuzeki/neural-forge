# Phase 03 Training & Research Laboratory

Implementasi ini mengikuti data foundation M3.1 dari NF-P3-001. Studio menerima CSV tabular yang dipilih pengguna. Label klasifikasi dipetakan dengan urutan kosakata yang stabil. Kolom group dan waktu numerik dapat digunakan sebagai dasar split.

## Provenance dan preprocessing

- Katalog SQLite menyimpan salinan byte CSV, SHA-256 sumber, dan manifest berisi skema, jumlah sampel, kosakata kelas serta lisensi. Nama tampilan berada di luar digest. Penyimpanan BLOB dengan transaksi yang sama membuat sumber dan manifest terbit bersama. Worker memverifikasi checksum sumber sebelum memproses baris.
- Split menyimpan ID sampel eksplisit untuk train, validation, dan test. Katalog mendukung random ber-seed, stratifikasi, batas group, serta urutan waktu numerik. Sampel dengan konten identik tidak dapat melintasi partisi. Split temporal ini bekerja pada baris dan menyatukan timestamp yang sama.
- Statistik FP64 dihitung dari anggota train melalui Welford. Kebijakan missing mencakup penolakan, mean, dan median. Fitted transform menyimpan parameter dan digest keanggotaan train. Validation memakai parameter yang sudah dibekukan.
- Worker CPU menerima snapshot graph dan ID dataset, split, serta transform. Graph untuk regresi dan biner menghasilkan satu nilai per sampel. Multiclass menghasilkan satu logit per kelas. Dataset worker berisi train dan validation. Split test tetap tercatat di katalog.

## Operasi lokal

| Operasi | Rute |
| --- | --- |
| Daftar versi CSV | GET /api/v1/datasets |
| Impor CSV dan skema kolom | POST /api/v1/datasets/import |
| Buat split dan fit preprocessing | POST /api/v1/splits dan POST /api/v1/transforms |
| Lihat persiapan tersimpan | GET /api/v1/datasets/{version_id}/preparations |
| Training terisolasi | POST /api/v1/runs dengan dataset managed_csv |

Rute memakai token sesi dan pemeriksaan Host serta Origin Studio. Upload CSV dibatasi 16 MiB, 50.000 baris dan 128 feature. Respons katalog memuat metadata dan jumlah anggota. Konten dataset dan ID sampel disimpan di bawah root lokal yang dikonfigurasi server. Profil worker CSV memakai Adam, learning rate 0,01, batch 32, seed 42, dan 1–100 epoch.

## Status milestone

| Milestone | Status |
| --- | --- |
| M3.1 Data foundation | Impor tabular, split, preprocessing, dan training CPU dari CSV tersedia. Image, sequence windowing, augmentasi, dan audit test-lock formal masih terbuka. |
| M3.2 Training instrumentation | Metrik dasar train/validation dan pembatalan worker tersedia. Capture gradient, weight, aktivasi serta feature map masih terbuka. |
| M3.3–M3.5 | Evolusi NFIR 1.1, research orchestration, evaluasi final, report, dan explainability masih terbuka. |
| M3.6 Private beta verification | Gate G1, G2, dan G3 masih terbuka. |

Lihat [hasil pengujian](../../evidence/data-foundation/README.md).
