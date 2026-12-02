# Bukti fondasi rilis Phase 05

Di Windows x64, 432 tes Python CPU dan 21 tes frontend lulus. Dua tes CUDA dipisahkan dari suite CPU. Build Studio lulus pada lockfile saat ini.

Uji Chrome menggunakan runtime CPU terkelola yang dipasang offline dari pack Phase 05. Uji membatasi koneksi browser ke loopback. Audit fixture Python juga memblokir akses socket eksternal. Skenarionya membuka Studio, menjalankan probe forward/backward CPU, menyimpan preferensi, memeriksa dan mengunduh diagnostik dengan persetujuan, menyimpan dan membuka ulang draft, menjalankan dua epoch XOR, lalu mengunduh ZIP Python. Kedua pengaman tersebut mencatat nol percobaan koneksi eksternal.

Pack kandidat CPU berisi base Python dan 29 wheel. Inventaris memeriksa byte pack terhadap pin manifest serta mencatat metadata lisensi yang ditemukan. Hak aplikasi dan redistribusi komponen masih menunggu review.

- [JUnit Python](junit.xml)
- [Smoke loopback Chrome](offline-browser.json) dan [panel runtime](runtime-panel.png)
- [Pin manifest pack CPU](private-pack.json)
- [Hasil pemasangan offline dan pemeriksaan runtime CPU](private-runtime.json)
- [Inventaris pack dan masukan lockfile](license-inventory-phase05.json)
- [Gambaran Phase 05](../../docs/phase-05/README.md)

Untuk mengulang alur offline, gunakan build Studio yang ada, Chrome dan Playwright. Jalankan `tests/product/offline_host.py` dengan interpreter yang akan diuji. Jalankan `node tests/product/offline_browser.cjs` dari root proyek di terminal lain. Atur `NF_PHASE05_SMOKE_GUARD_LOG` ke path log absolut yang sama di kedua terminal. Gunakan path log dan direktori `NF_PHASE05_SMOKE_OUTPUT` baru untuk setiap uji. Port fixture default 8766. Atur `NF_PHASE05_MANAGED=1` pada driver browser bila host memakai runtime CPU terkelola. Path modul Playwright opsional dapat diberikan lewat `NF_PLAYWRIGHT_PATH`.

G5 masih terbuka. Signing, installer bersih, uji CUDA, audit keamanan menyeluruh, persetujuan hak, dan publikasi tetap tercatat sebagai pekerjaan rilis.
