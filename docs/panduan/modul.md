# Referensi modul NEURALFORGE

NEURALFORGE mengubah spesifikasi arsitektur deklaratif dalam format NFIR menjadi graph yang bisa diperiksa, dijalankan dengan PyTorch, atau diekspor sebagai kode sumber. Pengguna dapat bekerja melalui **Visual Architecture Studio**, perintah `nf`, atau API Python. Ketiganya menggunakan kontrak graph dan registry operator yang sama.

## Peta alur

```mermaid
flowchart LR
  A["NFIR JSON / graph Studio"] --> B["Parser dan skema"]
  B --> C["Topologi, inferensi shape, dan batas resource"]
  C --> D["Graph tervalidasi"]
  D --> E["Kompiler PyTorch"]
  D --> F["Eksportir arsitektur ZIP"]
  G["CSV lokal"] --> H["Katalog SQLite"]
  H --> I["Split dan preprocessing dari data latih"]
  I --> J["Worker training CPU"]
  E --> J
  E --> K["Inferensi Python"]
  J --> L["Metrik train / validation"]
```

Ada tiga identitas yang berguna untuk melacak eksperimen. `graph_digest` menandai struktur komputasi ternormalisasi. Revisi draft melacak perubahan proyek Studio, termasuk tata letak node. ID versi dataset, split, dan transform menandai persiapan data yang dipakai worker. Nama tampilan graph dan posisi node berada di luar digest komputasi. Graph yang valid juga perlu cocok dengan shape input, output dan task yang dipilih sebelum training.

## Python API, graph, dan runtime

| Modul | Tanggung jawab dan cara masuk |
| --- | --- |
| [`neural_forge`](../../src/neural_forge/__init__.py) dan [`__main__.py`](../../src/neural_forge/__main__.py) | Namespace Python untuk `load_graph`, `parse_graph`, `validate`, `compile_graph`, dan `predict`. Impor PyTorch untuk kompilasi dilakukan sesuai kebutuhan. `python -m neural_forge` membuka CLI yang sama dengan perintah `nf`. |
| [`cli/__init__.py`](../../src/neural_forge/cli/__init__.py) | Antarmuka terminal untuk `doctor`, `validate`, `inspect`, `compile`, `studio`, dan `desktop`. Mengubah hasil engine menjadi output terminal atau JSON sesuai opsi. `desktop-backend` adalah jalur privat untuk launcher. |
| [`cli/_doctor.py`](../../src/neural_forge/cli/_doctor.py) | Probe lingkungan Python/PyTorch dari terminal. `nf doctor --require-cuda --json` memberikan status gagal jika CUDA yang diminta tidak tersedia. Panel readiness Studio memiliki probe dan cakupan yang terpisah. |
| [`graph/nfir.schema.json`](../../src/neural_forge/graph/nfir.schema.json), [`_schema.py`](../../src/neural_forge/graph/_schema.py) | Skema NFIR 1.0 serta pemuatan validator skema. Skema mendefinisikan format node, nama port dan struktur atribut yang dapat diperiksa sebelum graph dieksekusi. |
| [`graph/parser.py`](../../src/neural_forge/graph/parser.py) | `parse_graph(str/bytes)` dan `load_graph(path)` membaca NFIR UTF-8 hingga 1 MiB, menolak kunci JSON duplikat dan nilai nonfinite, memeriksa skema, serta menormalisasi atribut yang dideklarasikan. |
| [`graph/model.py`](../../src/neural_forge/graph/model.py) | Menyimpan `GraphSpec`, `NodeSpec`, `EdgeSpec`, dan `Endpoint`. `GraphSpec.to_json()` menyerialkan kembali graph. `graph_digest` memasukkan versi skema, revisi registry, node ternormalisasi, dan edge. |
| [`graph/topology.py`](../../src/neural_forge/graph/topology.py) | `analyze_topology()` memeriksa endpoint, kardinalitas input, jalur dari Input ke Output dan siklus. Urutan topologis deterministik dipakai untuk inferensi dan kompilasi. |
| [`graph/validation.py`](../../src/neural_forge/graph/validation.py) | `validate(graph, policy=...)` menerapkan topologi, inferensi shape setiap port, `ResourcePolicy`, serta estimasi parameter dan MAC. `require_valid()` memberikan `ValidatedGraph` siap dikompilasi atau mengangkat diagnostik. Angka MAC adalah estimasi statis per sampel untuk operasi yang dihitung. |
| [`ops/__init__.py`](../../src/neural_forge/ops/__init__.py), [`ops/inference.py`](../../src/neural_forge/ops/inference.py) | Registry tetap mendefinisikan operator, port serta jenis atribut. `infer_operator()` menghasilkan shape/dtype keluaran dan biaya statis untuk keluarga operator yang didukung. Contohnya dimensi ruang konvolusi, validitas `Add`, sumbu `Concat`, dan ukuran `Split`. Registry yang sama mengisi layer library Studio. |
| [`runtime/tensor.py`](../../src/neural_forge/runtime/tensor.py) | `TensorSpec` memuat shape/dtype, dengan `None` untuk batch dinamis. `TensorPolicy` mengatur perangkat dan validasi. `validate_tensor`, `move_batch`, `finite_summary`, dan `estimate_tensor_bytes` menangani shape, device, label, nilai finite, dan ukuran logis tensor. |
| [`runtime/compiler.py`](../../src/neural_forge/runtime/compiler.py) | `compile_graph()` membangun rencana eksekusi dan `ForgeModule` berbasis PyTorch dari graph valid. `CompiledGraph` menyimpan model dan metadata. `predict()` menjalankan inferensi dan `backward_loss()` menyediakan jalur backward untuk loss. Gunakan CPU sebagai baseline dan seed saat membandingkan run. |
| [`diagnostics/__init__.py`](../../src/neural_forge/diagnostics/__init__.py), [`diagnostics/events.py`](../../src/neural_forge/diagnostics/events.py) | `NFError` dan `ValidationReport` mengemas kode kesalahan, lokasi, nilai yang diharapkan atau diterima, serta petunjuk jika tersedia. `RunEventWriter` memberi abstraksi penulisan event JSONL berurutan untuk stream yang dipilih pemanggil. |

Format NFIR membatasi graph ke satu `Input` dan satu `Output`, dengan port bernama. Ketika menambahkan operator baru, sinkronkan skema, registry, inferensi, kompiler, dan eksportir jika operator itu akan diekspor. Gunakan [contoh NFIR](../../examples/) dan [catatan arsitektur](../decisions.md) sebagai referensi implementasi.

## Training dan dataset

| Modul | Tanggung jawab dan cara masuk |
| --- | --- |
| [`training/data.py`](../../src/neural_forge/training/data.py) | `DatasetSplit` dan `TrainingDataset` membawa tensor dan task. `xor_dataset()` menyediakan empat contoh biner. `regression_dataset()` membuat data regresi sintetis ber-seed dengan split terpisah. |
| [`training/engine.py`](../../src/neural_forge/training/engine.py) | `TrainConfig`, `train()`, dan `evaluate()` menangani batch, optimizer, loss, callback per epoch, serta pembatalan. Task biner memakai binary cross entropy dengan logit, multiclass memakai cross entropy, dan regresi memakai MSE. Metrik mencakup loss serta accuracy atau MAE sesuai task. |
| [`datasets/catalog.py`](../../src/neural_forge/datasets/catalog.py) | `CSVSpec` menyatakan feature, target, task, dan kolom opsional. `DatasetStore.import_csv()` menyimpan byte CSV dan metadata versi ber-hash dalam SQLite. `iter_samples()` membaca ulang sampel dengan pemeriksaan checksum. Batas impor mencakup 16 MiB, 50.000 baris, 128 feature, dan 128 kelas. |
| [`datasets/preparation.py`](../../src/neural_forge/datasets/preparation.py) | `PreparationStore` menyimpan `SplitSpec` dan `FittedTransform`. Metode split yang tersedia adalah random ber-seed, stratified, group, dan temporal. Fit menghitung imputasi dan standardisasi pada anggota train. Transform yang dibekukan dipakai kembali untuk validation. |
| [`datasets/training.py`](../../src/neural_forge/datasets/training.py) | `PreparedData` membawa `version_id`, `split_id`, dan `transform_id`. `training_config()` memeriksa kesesuaian dengan graph. `load_training_data()` menghubungkan katalog dan training melalui tensor train serta validation. |

Untuk regresi dan biner, graph training CSV menghasilkan satu nilai per sampel. Untuk multiclass, graph menghasilkan satu logit per kelas katalog. Split test disimpan di katalog untuk pemakaian terpisah dan tetap di luar alur training Studio saat ini. Cakupan persiapan data adalah CSV tabular. Lihat [status Phase 03](../phase-03/README.md).

## Backend Studio

| Modul | Tanggung jawab dan cara masuk |
| --- | --- |
| [`studio/__init__.py`](../../src/neural_forge/studio/__init__.py) | `create_app()` membangun FastAPI untuk UI, sesi dan rute Studio. `serve(port)` menjalankan server pada loopback. Middleware memeriksa Host serta Origin. Rute terlindungi memakai cookie sesi, `X-Session-Token`, dan `X-Request-ID`. |
| [`studio/catalog.py`](../../src/neural_forge/studio/catalog.py) | `registry_payload()` menyajikan definisi operator dan skema field yang digunakan UI. |
| [`studio/drafts.py`](../../src/neural_forge/studio/drafts.py) | `DraftStore` menyimpan kandidat graph dan posisi node secara lokal. Draft boleh berisi pekerjaan yang belum valid. Revisi menjaga perubahan dari tab atau editor lain agar terdeteksi sebagai konflik. Duplikasi membuat proyek tersendiri. |
| [`studio/export.py`](../../src/neural_forge/studio/export.py) | `export_graph(validated)` menghasilkan ZIP deterministik dari rencana eksekusi yang valid, dengan `model.py`, `requirements.txt`, `manifest.json`, dan panduan kecil. Manifest memuat digest graph, kontrak tensor, dan hash file. Isi ZIP merupakan arsitektur PyTorch dengan bobot yang diinisialisasi saat model dibuat. |
| [`studio/runs.py`](../../src/neural_forge/studio/runs.py) | `RunSupervisor` memvalidasi konfigurasi, mencocokkan snapshot dan digest graph, memulai satu worker CPU, menyediakan polling metrik dan pembatalan, dan menangani request idempoten. Lease worker juga dipakai probe sehingga operasi berat tidak bertabrakan. Snapshot run hidup dalam proses Studio. |
| [`studio/research.py`](../../src/neural_forge/studio/research.py) | Validasi permintaan impor CSV, daftar katalog, split dan fit transform sebelum delegasi ke modul data. Panel Datasets menggunakan rute ini. |
| [`studio/readiness.py`](../../src/neural_forge/studio/readiness.py) | `Readiness` memeriksa profil runtime, manifest bila terkelola, akses tulis, ruang disk, serta forward dan backward CPU di proses terisolasi. Probe CUDA hanya berjalan jika dipilih. Status probe dan ketersediaan training CUDA di Studio memiliki arti berbeda. |
| [`studio/privacy.py`](../../src/neural_forge/studio/privacy.py) | `PrivacyStore` menyimpan preferensi lokal. `safe_diagnostics()` membatasi isi laporan ke field yang diizinkan. Ekspor membutuhkan pratinjau, digest yang cocok, dan persetujuan eksplisit dari sesi yang sama. Rute menyajikan JSON sebagai unduhan lokal. |

Rute berikut memakai awalan `/api/v1`. API ini digunakan oleh klien Studio pada origin loopback yang sama.

| Rute | Operasi |
| --- | --- |
| `GET /health`, `/session`, `/registry`, `/examples` | Periksa server, buka sesi, baca registry, dan daftar graph contoh. |
| `POST /graphs/validate`, `/graphs/export` | Validasi kandidat dengan revisi, lalu ekspor snapshot dengan digest yang cocok. |
| `GET/POST /projects`, `GET/PUT /projects/{id}/draft`, `POST /projects/{id}/duplicate` | Daftar, buat, buka, simpan, atau duplikasi draft. |
| `GET /datasets`, `/datasets/{version_id}/versions`, `/datasets/{version_id}/preparations` | Baca metadata dataset dan persiapan tersimpan. |
| `POST /datasets/import`, `/splits`, `/transforms` | Impor CSV, tetapkan partisi sampel, dan fit preprocessing lokal. |
| `POST /runs`, `GET /runs/{id}`, `POST /runs/{id}/cancel` | Mulai, pantau, dan batalkan training. |
| `GET /capabilities`, `POST /readiness` | Baca status fitur dan jalankan pemeriksaan runtime sesuai permintaan. |
| `GET/PATCH /settings/privacy`, `POST /diagnostics/preview`, `/diagnostics/export` | Baca/simpan preferensi, minta pratinjau, dan unduh laporan yang disetujui. |

## Frontend Studio

| Modul | Tanggung jawab |
| --- | --- |
| [`main.tsx`](../../studio/src/main.tsx), [`App.tsx`](../../studio/src/App.tsx), [`styles.css`](../../studio/src/styles.css) | Bootstrap React, perakitan workspace dan toolbar, alur buka/simpan/validasi/ekspor, serta gaya UI. |
| [`GraphCanvas.tsx`](../../studio/src/GraphCanvas.tsx), [`Inspector.tsx`](../../studio/src/Inspector.tsx), [`Modal.tsx`](../../studio/src/Modal.tsx) | Rendering React Flow, manipulasi node dan port, edit atribut berbasis registry, pembacaan diagnostik dan shape, serta wadah dialog yang digunakan panel. |
| [`store.ts`](../../studio/src/store.ts), [`domain.ts`](../../studio/src/domain.ts), [`types.ts`](../../studio/src/types.ts), [`validation.ts`](../../studio/src/validation.ts) | State workspace Zustand, model TypeScript, operasi port/layout, dan antrean validasi yang menangani pembaruan bertumpuk. Hasil Python tetap menjadi hasil validasi resmi. |
| [`api.ts`](../../studio/src/api.ts), [`TrainingControl.tsx`](../../studio/src/TrainingControl.tsx), [`runState.ts`](../../studio/src/runState.ts) | Klien sesi, graph, draft dan run, kontrol training built-in, serta pemeriksaan shape dan penggabungan snapshot status di sisi UI. |
| [`ResearchControl.tsx`](../../studio/src/ResearchControl.tsx), [`researchApi.ts`](../../studio/src/researchApi.ts) | Form impor CSV, pemilihan skema, split, fit preprocessing, dan awal training dari persiapan tersimpan. |
| [`ProductControl.tsx`](../../studio/src/ProductControl.tsx), [`productApi.ts`](../../studio/src/productApi.ts) | Panel **Status and privacy**, trigger pemeriksaan CPU/CUDA, penyimpanan preferensi, serta pratinjau dan unduhan diagnostik. |
| [`HelpControl.tsx`](../../studio/src/HelpControl.tsx), [`help.ts`](../../studio/src/help.ts) | Bantuan lokal Indonesia/Inggris, pencarian topik, dan latihan XOR yang menyimpan progres di browser. |

## Desktop, distribusi, dan operasi

| Modul | Tanggung jawab dan cara masuk |
| --- | --- |
| [`desktop/preview.py`](../../src/neural_forge/desktop/preview.py), [`desktop/_windows.py`](../../src/neural_forge/desktop/_windows.py) | `nf desktop` memulai preview Windows berbasis Edge mode aplikasi. Host mengelola satu instance per state root dan memakai Job Object untuk proses runtime dan worker. `nf desktop --smoke --json` memeriksa startup dan shutdown tanpa membuka jendela. |
| [`desktop/backend.py`](../../src/neural_forge/desktop/backend.py) | `serve_desktop()` memakai handshake nonce lewat stdin privat, memesan port loopback, lalu mengumumkan readiness dan menangani permintaan shutdown dari host. Profil desktop memiliki direktori draft, dataset dan privasi tersendiri. |
| [`apps/desktop`](../../apps/desktop/README.md) | Shell Tauri untuk development Windows. [`main.rs`](../../apps/desktop/src-tauri/src/main.rs) mengelola jendela dan batas navigasi. [`runtime.rs`](../../apps/desktop/src-tauri/src/runtime.rs) mengelola handshake proses. [`job.rs`](../../apps/desktop/src-tauri/src/job.rs) mengelola Job Object. Build native masih memerlukan verifikasi dengan toolchain Windows. |
| [`distribution/windows/build_runtime_pack.py`](../../distribution/windows/build_runtime_pack.py) | Merakit pack Windows x64 CPU dari base Python yang disetujui dan wheel profil CPU yang dipilih dari lockfile. Proses ini menghasilkan manifest ukuran dan hash file. |
| [`distribution/runtime.py`](../../src/neural_forge/distribution/runtime.py) | `RuntimeManager.provision()` memverifikasi pack berpin hash, membuat environment dari wheel lokal, menjalankan uji CPU, lalu memperbarui pointer aktif setelah lulus. Entrypoint `python -m neural_forge.distribution.runtime` menyediakan operasi `verify`, `provision`, dan `active`. [Panduan runtime](../../distribution/windows/RUNTIME.md). |
| [`distribution/release_inventory.py`](../../distribution/release_inventory.py) | Memeriksa anggota pack dan pin, mencocokkan hash wheel ke lockfile, membaca metadata lisensi/notice, serta mencatat npm dan Cargo sebagai kandidat masukan build. Status publikasi menunggu keputusan hak dan artefak installer. [Inventaris Phase 05](../phase-05/LICENSE_INVENTORY.md). |
| [`pyproject.toml`](../../pyproject.toml), [`uv.lock`](../../uv.lock), [`studio/package.json`](../../studio/package.json), [`studio/package-lock.json`](../../studio/package-lock.json) | Mendefinisikan versi alat, kelompok dependensi CPU/CUDA, entrypoint Python dan script npm. Lockfile mempertahankan dependensi yang dipilih untuk instalasi dan pengujian. |

## Peta pengujian

| Lapisan | Bukti dan lokasi |
| --- | --- |
| Engine dan CLI | [`tests/`](../../tests/) memuat tes parser, graph, topologi, inferensi operator, tensor, kompilasi, diagnostik, dan CLI. [Bukti M1](../../evidence/m1/README.md). |
| Studio dan data | Tes API, draft, ekspor, worker, dan penelitian CSV ada di direktori Python yang sama. Tes state, domain, validasi, training, help, dan status/privasi klien ada di [`studio/tests/`](../../studio/tests/). [Bukti Studio](../../evidence/studio/README.md) · [Bukti data](../../evidence/data-foundation/README.md). |
| Desktop dan rilis | Tes preview, runtime terkelola, inventaris, privasi, serta readiness ada di `tests/`. [`tests/product/`](../../tests/product/) memuat fixture dan driver Chrome untuk alur loopback. [Bukti preview desktop](../../evidence/desktop-preview/README.md) · [Bukti Phase 05](../../evidence/release-foundation/README.md). |
| CI | [`ci.yml`](../../.github/workflows/ci.yml) menjalankan suite CPU pada Windows dan Ubuntu, merekam status runtime, lalu menguji dan membangun Studio di Ubuntu. |

CPU adalah baseline pengujian. Audit rilis, installer bertanda tangan, updater terverifikasi, validasi eksternal, serta matriks CUDA tetap tercatat sebagai pekerjaan terbuka. [Status Phase 05](../phase-05/README.md).
