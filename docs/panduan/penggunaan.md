# Panduan penggunaan NEURALFORGE

[Kembali ke README](../../README.md) · [Referensi modul](modul.md) · [Studi kasus](studi-kasus.md)

## 1. Pilih alur kerja

| Kebutuhan | Jalur |
| --- | --- |
| Merancang graph dan mencari port bermasalah secara visual | Buka Studio, gunakan **Workspace**, **Layer library**, **Connect ports**, dan **Validate**. |
| Memeriksa sekumpulan graph dari terminal atau CI | Jalankan `nf validate` dan `nf inspect` dengan `--json`. |
| Memakai graph di notebook atau aplikasi PyTorch | Panggil `load_graph`, `validate`, `compile_graph`, dan `predict` dari Python. |
| Menguji training kecil sebelum memakai data sendiri | Gunakan contoh **XOR classifier** atau **Synthetic regression** dari Studio. |
| Melatih prototipe dari tabel numerik | Gunakan **Datasets → Import → Prepare → Train** dan graph yang cocok dengan skema CSV. |
| Membuka Studio dalam jendela aplikasi Windows | Jalankan preview `nf desktop` atau bangun shell Tauri dari source. |

## 2. Instalasi dari source

Profil default CPU memakai Python 3.11, PyTorch 2.10.0 CPU, dan dependensi pengujian dari `uv.lock`. Siapkan Windows x64 atau Linux x86-64, Git, `uv` ≥ 0.10, serta Node.js `^20.19.0 || >=22.12.0` dan npm bila menggunakan Studio. `uv` dapat memasang Python 3.11; langkah pertama mengunduh paket Python dan npm. Semua perintah di bawah dijalankan dari root repo setelah `git clone`.

```powershell
uv sync --locked
uv run --locked nf doctor --json
npm --prefix studio ci
npm --prefix studio run build
uv run --locked nf studio
```

Buka [Studio di port bawaan](http://127.0.0.1:8765). Browser mengakses backend FastAPI melalui origin lokal yang sama. Jaga terminal backend tetap berjalan selama menggunakan Studio. Tekan `Ctrl+C` untuk menghentikannya setelah training dan penyimpanan selesai. Bila port dipakai proses lain, jalankan `uv run --locked nf studio --port 8770` dan buka [Studio di port 8770](http://127.0.0.1:8770).

Setelah environment terpasang dan UI dibangun, alur inti Studio dapat dipakai tanpa layanan eksternal. Bootstrap dari source tetap memerlukan paket yang tersedia lewat jaringan atau cache lokal. Distribusi runtime offline internal adalah alur tersendiri. [Dokumentasi pack Windows CPU](../../distribution/windows/RUNTIME.md)

## 3. Merancang, menyimpan, dan mengekspor di Studio

1. Buka **Workspace** dan pilih **MLP classifier** untuk memeriksa contoh yang sudah tersambung. Pilih **New draft** untuk mulai dari graph dasar.
2. Cari operator di **Layer library**. Pilih node di kanvas lalu atur atributnya di **Inspector**. Dimensi batch dinamis ditulis sebagai `null` dalam JSON NFIR.
3. Tarik antar-handle port pada kanvas atau gunakan **Connect ports**. Pilih **Source output**, kemudian **Target input** dan **Connect**. Setiap port input yang diwajibkan menerima satu edge.
4. Pilih **Validate**. Periksa **Problems** untuk diagnosis yang terkait node dan gunakan **Inspector** untuk membaca shape. Ringkasan model menampilkan parameter statis dan informasi MAC saat tersedia. Nilai MAC merupakan estimasi operasi per sampel, sehingga latensi aktual perlu diukur pada perangkat tujuan.
5. Pilih **Save draft** untuk menyimpan arsitektur dan posisi node. Buka **Workspace → Saved projects** untuk melanjutkan atau gunakan tombol duplikasi pada proyek tersimpan jika ingin membandingkan perubahan.
6. Pilih **Export Python** setelah graph aktif valid. Ekstrak ZIP ke direktori terpisah dan baca `README.md` di dalamnya. Paket berisi `model.py`, `manifest.json` dengan digest graph dan kontrak tensor, serta `requirements.txt`. Simpan graph NFIR, bobot terlatih, dan parameter preprocessing secara terpisah bila eksperimen Anda memerlukannya.

Studio dapat menyimpan salinan pemulihan di browser saat engine tidak tersambung. Untuk menyimpan ke katalog proyek, validasi, ekspor, mengimpor data, serta training, sambungkan kembali proses backend dan pilih **Reconnect engine**. Panel **Help** berisi bantuan Inggris/Indonesia, katalog operator, dan latihan XOR yang tersedia setelah halaman dimuat.

## 4. Training CPU dengan data contoh

1. Pilih **Workspace → XOR classifier** dan tunggu status **Validated**.
2. Buka **Training** dan pilih dataset XOR. Masukkan epoch atau biarkan preset, lalu pilih **Start training**.
3. Ikuti progres, loss, dan akurasi di panel run. Gunakan **Cancel run** untuk meminta pembatalan pada batas yang aman. Hanya satu operasi worker berat yang bisa menggunakan supervisor yang sama pada satu waktu.
4. Untuk melihat metrik validation pada contoh lain, pilih **Synthetic regression** dan dataset yang sesuai.

XOR mengukur empat titik latih sehingga akurasinya menunjukkan keberhasilan mempelajari fungsi XOR pada contoh itu. Regresi sintetis mempunyai pembagian data untuk validation. [Eksperimen lengkap beserta hasil](studi-kasus.md)

## 5. Eksperimen dari CSV sendiri

CSV harus berupa UTF-8 dengan header dan nama kolom yang cocok dengan formulir. Studio menerima hingga 16 MiB, 50.000 baris, dan 128 fitur numerik. Target regresi berupa angka. Target klasifikasi dipetakan ke indeks kelas secara stabil. Kolom grup opsional dipakai untuk memisahkan kelompok, sedangkan kolom waktu opsional harus numerik untuk split temporal.

1. Buka **Workspace → Synthetic regression** untuk contoh satu fitur, lalu masuk **Datasets → Import**.
2. Beri nama dataset, pilih [CSV contoh](../../examples/regression-research.csv), atur **Task** ke **Regression**, isi **Feature columns** dengan `x` dan **Target column** dengan `y`, lalu klik **Import CSV**.
3. Buka **Prepare** dan pilih versi dataset. Pilih kebijakan split yang sesuai. Gunakan **Seeded random** untuk baseline sederhana, **Stratified** untuk menjaga komposisi kelas, **Group** agar satu grup utuh berada dalam satu partisi, atau **Temporal** untuk memisahkan berdasarkan urutan waktu. Atur seed untuk split yang dapat diulang, lalu klik **Create 70 / 15 / 15 split**. Jumlah aktual mengikuti aturan split, termasuk pengelompokan sampel identik.
4. Pilih perlakuan nilai hilang, yaitu penolakan, imputasi mean, atau median. Aktifkan **Standardize from train statistics** bila diinginkan lalu klik **Fit preprocessing**. Statistik dihitung dari train dan diterapkan kembali ke validation. Pemisahan ini mencegah statistik validation ikut membentuk transform.
5. Buka **Train** dan pilih **Start dataset training**. Graph harus menerima `[batch, jumlah_fitur]`. Untuk regresi atau biner, graph menghasilkan `[batch, 1]`. Untuk multiclass, graph menghasilkan `[batch, jumlah_kelas]`. Baca loss train dan validation. Partisi test tetap disisihkan dari worker di alur ini.

Setiap versi mengikat checksum sumber, skema dan metadata. Split dan preprocessing tersimpan sebagai hasil terpisah dalam katalog SQLite lokal. Model, graph, dataset, dan statistik transform mempunyai peran yang berbeda saat eksperimen perlu diulang. [Kontrak Phase 03](../phase-03/README.md)

## 6. CLI dan diagnostik

| Perintah dari root repo | Operasi |
| --- | --- |
| `uv run --locked nf doctor --json` | Merekam versi Python/PyTorch, kapabilitas CPU dan status ketersediaan CUDA. |
| `uv run --locked nf validate examples/mlp.nfir.json --json` | Memeriksa format, topologi, port, atribut, shape dan batas resource. |
| `uv run --locked nf validate examples/mlp.nfir.json --structure-only --json` | Memeriksa bentuk dokumen NFIR dan kompatibilitas schema tanpa menjalankan validasi semantik penuh. |
| `uv run --locked nf inspect examples/residual.nfir.json --json` | Menampilkan digest, shape per port, jumlah parameter, dan estimasi MAC jika tersedia. |
| `uv run --locked nf compile examples/mlp.nfir.json --device cpu --seed 42` | Membuat modul PyTorch di proses CLI dan melaporkan hasil kompilasi. |
| `uv run --locked nf --help` | Menampilkan subperintah dan parameter. Gunakan `nf <perintah> --help` untuk detail. |

Exit code `0` berarti berhasil, `2` untuk input tidak valid, `3` untuk kegagalan runtime/perangkat, `4` untuk kegagalan membaca file, `5` untuk pembatalan, dan `70` untuk kesalahan internal. Output `--json` menyediakan kode diagnostik dan lokasi konteks saat tersedia. [Definisi diagnostik](../../src/neural_forge/diagnostics/)

## 7. Integrasi Python dan format NFIR

Simpan contoh berikut sebagai skrip Python dari root repo dan jalankan dengan `uv run --locked python path-ke-skrip.py`. Kode membangun MLP dengan seed 42 lalu memeriksa bentuk output untuk 32 sampel. Parameter diinisialisasi dari seed sehingga contoh ini belum mengukur akurasi model.

```python
import torch

from neural_forge import compile_graph, load_graph, parse_graph, predict, validate
from neural_forge.runtime import TensorPolicy, TensorSpec, validate_tensor

graph = load_graph("examples/mlp.nfir.json")
restored = parse_graph(graph.to_json())
assert restored.graph_digest == graph.graph_digest

inputs = torch.zeros((32, 784), dtype=torch.float32)
validate_tensor(inputs, TensorSpec((None, 784), dtype="float32"), TensorPolicy(device="cpu"))
compiled = compile_graph(validate(graph).require_valid(), device="cpu", seed=42)
assert predict(compiled.model, inputs).shape == (32, 10)
```

NFIR 1.0 adalah dokumen JSON UTF-8 hingga 1 MiB. Empat bidang utama ialah `schema_version`, `name`, `nodes`, dan `edges`. Node mempunyai `id`, `type`, dan `attrs`; edge memakai pasangan `from` dan `to`, masing-masing dengan `node` dan `port`. Graph mendeklarasikan satu `Input` dengan shape `[null, ...]` dan satu `Output`.

| Node | Port masuk | Port keluar |
| --- | --- | --- |
| `Input` | — | `out` |
| `Output` | `in` | — |
| `Add` | `a`, `b` | `out` |
| `Concat` | `in0` hingga jumlah dari `inputs_count` | `out` |
| `Split` | `in` | `out0` hingga jumlah elemen `sizes` |
| Operator unary | `in` | `out` |

Digest SHA-256 mengidentifikasi komputasi. Versi skema, revisi registry, node beserta atribut ternormalisasi, dan edge berkontribusi pada digest. Mengubah nama tampilan atau mengurutkan ulang node dan edge mempertahankan digest. Lihat [schema](../../src/neural_forge/graph/nfir.schema.json) dan [graph minimal](../../examples/minimal.nfir.json) sebelum membuat format eksternal.

## 8. Perangkat, desktop, dan privasi

- **Baseline CPU.** Studio menggunakan worker CPU untuk contoh dan CSV. Buka ikon perisai **Status and privacy → Runtime → Run runtime check** untuk mengecek manifest runtime bila terkelola, akses workspace, ruang disk, koneksi lokal, dan uji forward serta backward CPU.
- **Probe CUDA.** Jika ingin menguji ketersediaan, centang **Include a CUDA check** secara eksplisit. Profil CLI CUDA 12.8 ditargetkan ke Windows x64 dengan driver NVIDIA yang sesuai. Untuk memasangnya, jalankan `uv sync --locked --no-default-groups --group cuda --group dev`, lalu `uv run --no-sync nf doctor --require-cuda --json`. Hasil `doctor` perlu diperiksa pada mesin tersebut. Profil GPU ini terpisah dari kemampuan training Studio.
- **Preview desktop.** Setelah build UI, jalankan `uv run --locked nf desktop` di Windows untuk membuka mode aplikasi Microsoft Edge. `uv run --locked nf desktop --smoke --json` memeriksa handshake, health, dan shutdown tanpa membuka jendela. Preview memakai port dinamis serta direktori profil Windows tersendiri. Shell Tauri memiliki prasyarat tambahan. [Panduan shell Windows](../../apps/desktop/README.md)
- **Preferensi dan diagnostik.** Dari **Status and privacy → Privacy**, simpan pilihan lokal dengan **Save preferences**. **Preview diagnostics** menampilkan laporan sebelum unduhan. Untuk menyimpannya, centang konfirmasi pada pratinjau lalu pilih **Download diagnostics**. Persetujuan berlaku pada laporan itu. Pengaturan awal pemeriksaan update manual dan preferensi berbagi diagnostik nonaktif. Kanal update bertanda tangan masih terbuka.

## 9. Pengujian dan pemecahan masalah

```powershell
uv lock --check
uv run --locked pytest -m 'not cuda'
npm --prefix studio test
npm --prefix studio run build
```

| Gejala | Pemeriksaan |
| --- | --- |
| Server menampilkan UI belum dibangun | Jalankan `npm --prefix studio ci` dan `npm --prefix studio run build` dari root proyek. |
| **Engine offline** atau sesi terputus | Pastikan proses `nf studio` hidup, gunakan alamat loopback dan port yang sama, lalu pilih **Reconnect engine**. |
| Port 8765 sudah dipakai | Pilih port lain dengan `nf studio --port <port>` dan gunakan alamat yang baru. |
| **Export Python** atau **Start training** belum aktif | Validasi graph, periksa pesan **Problems**, lalu cocokkan dimensi input dan output dengan dataset. |
| Training CSV belum bisa dimulai | Pilih versi dataset, split, dan fitted preprocessing yang berpasangan. Pastikan graph telah tervalidasi dan sesuai skema. |
| CUDA tidak tersedia | Periksa hasil `doctor`, profil lockfile, dan kompatibilitas perangkat pada mesin tersebut. Studio tetap dapat menjalankan worker CPU. |

CI menjalankan suite CPU di Windows dan Ubuntu serta tes dan build frontend di Ubuntu. [Workflow CI](../../.github/workflows/ci.yml) · [Bukti validasi Phase 05](../../evidence/release-foundation/README.md)
