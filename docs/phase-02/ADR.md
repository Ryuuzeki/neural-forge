# Keputusan implementasi Studio

| ADR | Keputusan | Konsekuensi dan pemicu peninjauan |
| --- | --- | --- |
| 008 | Gunakan React Flow DOM/SVG. | Node dan port dapat menggunakan kontrol keyboard. Profil ulang jika fixture 256 node melampaui target render. |
| 009 | Jadikan Zustand pemilik graph dan pisahkan proyeksi React Flow. | Perubahan domain dapat memakai satu jalur validasi. Tinjau granularitas selector jika profiling menunjukkan render meluas. |
| 010 | Simpan draft sebagai sidecar UUID dengan CAS. | Draft belum lengkap dapat dibuka kembali. Format publish menunggu kontrak ProjectSpec P1 terverifikasi. |
| 011 | Kirim revisi dan request ID dengan validasi dari engine. | UI dapat menolak hasil yang terlambat. Tambahkan cache digest hanya setelah kebutuhan latensi terukur. |
| 012 | Jalankan FastAPI hanya pada loopback dengan frontend dari build Vite. | Host/Origin dan sesi dapat diperiksa secara konsisten. Integrasi proxy development membutuhkan konfigurasi eksplisit. |
| 013 | Gunakan satu worker proses CPU dengan histori event terbatas. | Validasi editor tetap tersedia selama training. Persistence dan replay lintas restart memerlukan integrasi checkpoint. |
| 014 | Ekspor Python memakai execution plan, AST allowlist, dan arsip deterministik. | Ekspor dapat diuji dengan memetakan nama parameter ke module registry. Penambahan operator harus lulus parity ekspor. |
| 015 | Simpan koordinat di metadata tampilan. | Pemindahan node mempertahankan identitas komputasi. Migrasi metadata tampilan menggunakan versi draft. |
| 016 | Sediakan alternatif keyboard untuk koneksi. | Aksi yang sama bisa dilakukan melalui dialog. Gate aksesibilitas tetap memerlukan audit manual dan otomatis. |
| 017 | Pertahankan batas graph dan parameter P1 serta batasi permintaan yang aktif. | Permintaan besar atau berlebih mendapat diagnostik. Pengukuran RSS dan respons pada fixture besar menentukan revisi batas selanjutnya. |
