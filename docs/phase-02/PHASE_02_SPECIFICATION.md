# Visual Architecture Studio

Spesifikasi implementasi ini mengikuti NF-P2-001 rev 1.0 dan memakai format NFIR 1.0 dari NF-P1-001. Status acceptance dicatat per fitur dan profil perangkat di [backlog Phase 02](BACKLOG_P2.md).

## Arsitektur

React dan React Flow merender graph dari state domain Zustand. Posisi node dan state tampilan berada di luar NFIR. FastAPI menyajikan build Vite dan API pada origin loopback yang sama. Python engine tetap menjadi otoritas schema, shape, resource limit, dan digest. Validasi topologi memakai Kahn FIFO deterministik dan analisis reachability dari Input serta menuju Output.

Server menyajikan katalog dan JSON Schema dari registry engine. Frontend menjalankan precheck koneksi dan meminta validasi semantik setelah perubahan domain. Respons membawa ID request, revisi draft semantik, dan revisi registry. Shape serta jumlah parameter dihitung secara statis. Estimasi MAC yang tersedia memakai perhitungan per sampel. Peak memory dan latensi membutuhkan pengukuran terpisah.

## Kontrak HTTP

| Rute | Fungsi |
| --- | --- |
| `GET /api/v1/health` | Kesiapan API dan revisi registry |
| `GET /api/v1/session` | Cookie sesi HttpOnly dan token request |
| `GET /api/v1/registry` | NFIR JSON Schema, atribut, dan port operator |
| `GET /api/v1/examples` | Snapshot contoh yang dikirim engine |
| `POST /api/v1/graphs/validate` | Validasi NFIR untuk revisi tertentu, diagnostik, dan inspeksi static jika valid |
| `POST /api/v1/graphs/export` | ZIP arsitektur PyTorch mandiri dari snapshot tervalidasi dan digest yang cocok |
| `GET/POST /api/v1/projects` | Daftar draft dan pembuatan UUID server |
| `GET/PUT /api/v1/projects/{id}/draft` | Buka draft dan simpan dengan ETag `If-Match` |
| `POST /api/v1/projects/{id}/duplicate` | Salin draft menjadi proyek baru |
| `POST /api/v1/runs` | Mulai training CPU dari graph tervalidasi dan dataset sintetis lokal |
| `GET /api/v1/runs/{id}` | Snapshot status, metrik epoch, dan event yang tersimpan dalam memori |
| `POST /api/v1/runs/{id}/cancel` | Minta pembatalan di batas batch |

Batas API meliputi Host dan Origin loopback, header token dan request ID untuk operasi data, ukuran byte aktual, dan kapasitas validasi yang terbatas. Draft berisi graph kandidat dan metadata tampilan. Draft yang belum lengkap dapat tersimpan dengan UUID dan revisi sendiri. Jalur file berasal dari server. Publikasi format proyek P1 bergantung pada penyimpanan proyek Phase 01.

Training menggunakan satu worker CPU dengan snapshot graph dan konfigurasi. ID idempotensi mencegah pengiriman ulang membuat run kedua. XOR mengukur kecocokan pada empat sampel latih, sedangkan regresi sintetis memakai split validasi dan uji terpisah. Penyimpanan checkpoint dan pemulihan run memerlukan implementasi persistence Phase 01.

## Verifikasi

- Uji parser, topologi, shape, parity operator, dan kompiler di Python.
- Uji kontrak HTTP, batas input, sesi, dan perlindungan revision conflict.
- Bangun frontend dari lockfile, uji state editor, dan jalankan smoke browser di aplikasi yang disajikan server lokal.
- Gate G2 memerlukan bukti G1 serta workflow eksekusi, aksesibilitas, dan performa sesuai handbook.

Keputusan teknis untuk implementasi ini dicatat dalam [ADR Studio](ADR.md).
