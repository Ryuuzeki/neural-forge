# Studi kasus NEURALFORGE

Keempat studi kasus menggunakan graph atau data sintetis yang tersedia di repo. Jalankan perintah dari root proyek setelah menyelesaikan [instalasi di README](../../README.md). Langkah Studio memakai contoh bawaan dan label UI berbahasa Inggris. Untuk contoh Python, salin blok kode ke berkas lokal dengan nama bebas, lalu jalankan `uv run --locked python <nama-berkas>.py` dari root proyek.

| Studi kasus | Pertanyaan yang dijawab | Hasil utama di Windows x64 dengan PyTorch 2.10.0 CPU |
| --- | --- | --- |
| Validasi arsitektur dan ekspor | Apakah bentuk tensor cocok dan model hasil ekspor bisa dijalankan sendiri? | Cabang residual yang salah ditandai. MLP menghasilkan tensor `(2, 10)` dari model ekspor. |
| Klasifikasi XOR | Apakah graph nonlinear sederhana bisa dilatih melalui engine? | Empat dari empat sampel latih terklasifikasi benar setelah 500 epoch. |
| Regresi dari CSV | Bagaimana mengevaluasi model dengan preprocessing yang dipelajari hanya dari set latih? | Split 17/4/4. MSE validasi 0,04737 setelah 50 epoch. |
| Pemeriksaan runtime dan diagnostik | Bagaimana operator memverifikasi CPU dan meninjau laporan lokal sebelum mengunduhnya? | Probe berhasil. Berkas unduhan cocok dengan pratinjau dan pengaman uji mencatat nol percobaan koneksi eksternal. |

## 1. Menangkap kesalahan shape sebelum training dan mengekspor arsitektur

**Masalah.** Pada graph residual, cabang utama dan pintasan bertemu di `Add`. Jika layer `Linear` mengubah lebar cabang utama dari delapan menjadi tujuh, `Add` tidak dapat menjumlahkan kedua tensor. Pada graph klasifikasi lain, tim juga perlu memastikan output yang dijanjikan oleh graph dapat dibuat dari Python hasil ekspor.

**Pendekatan.** Lakukan validasi semantik untuk menelusuri shape melalui port. Studio dan CLI memakai engine yang sama. Setelah graph valid, inspeksi shape dan statistik, lalu ekspor kode PyTorch dan jalankan `forward` dengan input sintetis.

**Cara mengerjakan.**

1. Buka **Workspace → Residual branch**. Pilih node `dense`, ubah `out_features` dari `8` ke `7`, lalu pilih **Validate**. Periksa diagnostik pada input cabang `merge`. Kembalikan nilainya ke `8` dan validasi ulang.
2. Buka **Workspace → MLP classifier**, validasi, lalu pilih **Export Python**. Ekstrak `neural-forge-model.zip` untuk melihat `model.py`, `manifest.json`, `requirements.txt`, dan `README.md`.
3. Dari root proyek, periksa graph MLP melalui CLI. Mode `--structure-only` berguna untuk memeriksa format, sedangkan perintah di bawah menjalankan validasi semantik penuh.

```powershell
uv run --locked nf validate examples/mlp.nfir.json --json
uv run --locked nf inspect examples/mlp.nfir.json --json
uv run --locked nf compile examples/mlp.nfir.json --device cpu --seed 42 --json
```

Untuk mengulang kedua pemeriksaan tanpa membuka Studio, jalankan contoh ini. Perubahan pada graph residual hanya berlaku pada objek di memori. Berkas hasil ekspor diekstrak dari arsip buatan contoh ini ke direktori sementara.

```python
import io
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from neural_forge import load_graph, parse_graph, validate
from neural_forge.studio.export import export_graph

residual = Path("examples/residual.nfir.json")
broken = json.loads(residual.read_text(encoding="utf-8"))
dense = next(node for node in broken["nodes"] if node["id"] == "dense")
dense["attrs"]["out_features"] = 7
report = validate(parse_graph(json.dumps(broken)))
assert not report.ok
print(report.to_dict())

valid = validate(load_graph(residual)).require_valid()
print(valid.to_dict()["output"], valid.parameter_count)

graph = validate(load_graph("examples/mlp.nfir.json")).require_valid()
with TemporaryDirectory() as folder:
    with ZipFile(io.BytesIO(export_graph(graph))) as archive:
        print(sorted(archive.namelist()))
        archive.extractall(folder)
    module = runpy.run_path(str(Path(folder) / "model.py"))
    model = module["NeuralForgeModel"]().eval()
    with torch.inference_mode():
        output = model(torch.zeros((2, 784), dtype=torch.float32))
    print(tuple(output.shape), torch.isfinite(output).all().item())
```

**Hasil.** Validator mengembalikan `E300_SHAPE_MISMATCH` pada `merge.b` dengan shape yang diharapkan `[null, 8]` dan shape aktual `[null, 7]`. `E300_SHAPE_BLOCKED` menunjukkan bentuk output hilir belum bisa ditentukan. Graph residual yang valid memiliki 72 parameter dan output `[null, 8]`. MLP memiliki 101.770 parameter dan 101.632 estimasi MAC per sampel. Output hasil ekspor berukuran `(2, 10)` dengan semua nilai finite. Angka MAC adalah estimasi operasi yang dihitung engine. ZIP membawa arsitektur dan model dengan inisialisasi baru. Kualitas klasifikasi memerlukan data berlabel dan bobot yang dilatih. [Graph residual](../../examples/residual.nfir.json) · [Graph MLP](../../examples/mlp.nfir.json) · [Tes ekspor](../../tests/test_studio_export.py)

## 2. Melatih classifier XOR pada CPU

**Masalah.** Untuk input biner `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`, target XOR adalah `0, 1, 1, 0`. Pemisah linear tunggal tidak dapat memisahkan dua kelas tersebut.

**Pendekatan.** Gunakan `Linear(2, 8) → Tanh → Linear(8, 1)`. Aktivasi pada hidden layer memungkinkan batas keputusan nonlinear. Head menghasilkan satu logit per sampel. Training biner memakai loss logit dan kelas positif dipilih pada logit `>= 0`.

**Cara mengerjakan.**

1. Buka **Workspace → XOR classifier**. Tunggu status **Validated**.
2. Buka **Training**, pilih **XOR classification**, isi **Epochs** dengan `500`, lalu pilih **Start training**. Preset memakai Adam dengan learning rate `0.05`, batch `4`, dan seed `42`.
3. Tunggu status **Completed**, lalu catat jumlah sampel, loss dan akurasi. Gunakan contoh Python untuk mencetak prediksi masing-masing sampel.

```python
import torch

from neural_forge import compile_graph, load_graph, predict, validate
from neural_forge.training import TrainConfig, evaluate, train, xor_dataset

torch.set_num_threads(1)
graph = validate(load_graph("examples/xor.nfir.json")).require_valid()
compiled = compile_graph(graph, device="cpu", seed=42)
data = xor_dataset()
config = TrainConfig("binary", 0.05, "adam", epochs=500, batch_size=4, seed=42)
result = train(compiled, data, config)
fit = evaluate(compiled, data.train, config)
classes = (predict(compiled.model, data.train.inputs).flatten() >= 0).to(torch.int64)

print(result.status, compiled.parameter_count, len(result.epochs))
print(result.epochs[0].train.loss, result.epochs[-1].train.loss)
print(fit.accuracy, classes.tolist())
```

**Hasil.** Model memiliki 33 parameter. Pada pengulangan, statusnya `COMPLETED` setelah 500 epoch dan loss turun dari sekitar `0.70656` menjadi `0.00022759`. Prediksi `[0, 1, 1, 0]` cocok dengan keempat label dan akurasi train mencapai 100%. Semua angka berasal dari empat sampel latih sintetis. Studi ini memeriksa mekanisme training, tanpa pengukuran generalisasi atau evaluasi pada split terpisah. [Graph XOR](../../examples/xor.nfir.json) · [Bukti training Studio](../../evidence/studio/README.md)

## 3. Menyiapkan dan melatih regresi dari CSV dengan split terpisah

**Masalah.** Saat melatih model prediksi angka dari CSV, menghitung normalisasi dari seluruh data akan membocorkan informasi validation dan test ke proses training. Hasil eksperimen juga sulit diulang apabila versi CSV dan anggota split berubah tanpa catatan.

**Pendekatan.** Gunakan CSV sintetis 25 baris dengan hubungan `y = x + 0.20`. Katalog menyimpan byte sumber dan versi dataset. Buat split ber-seed, hitung mean dan skala hanya pada anggota train, lalu terapkan transform yang sama pada validation. Training memakai model affine dengan satu fitur, satu nilai output, dan dua parameter. Untuk data produksi yang memiliki unit pengamatan berulang atau urutan waktu, Studio juga menyediakan kebijakan **Group** dan **Temporal** jika kolom terkait didefinisikan ketika impor.

**Cara mengerjakan.**

1. Buka **Workspace → Synthetic regression** dan validasi graph.
2. Pilih **Datasets → Import**. Masukkan nama `Regresi demo`, unggah [`examples/regression-research.csv`](../../examples/regression-research.csv), pilih **Regression**, isi **Feature columns** dengan `x` dan **Target column** dengan `y`, lalu pilih **Import CSV**.
3. Di **Prepare**, pilih dataset tersebut, atur **Split policy** ke **Seeded random** dengan **Split seed** `42`, lalu pilih **Create 70 / 15 / 15 split**. Pastikan ringkasannya menunjukkan 17 train, 4 validation, dan 4 test.
4. Pilih **Reject missing values**, aktifkan **Standardize from train statistics**, lalu pilih **Fit preprocessing**.
5. Di **Train**, pastikan dataset, split, dan preprocessing aktif. Isi **Epochs** dengan `50` dan pilih **Start dataset training**. Worker CSV memakai Adam, learning rate `0.01`, batch `32` dan seed `42`.

Versi Python di bawah memakai katalog sementara dan konfigurasi yang sama dengan worker Studio. Bisa digunakan untuk membandingkan hasil tanpa mengubah dataset pada profil Studio yang sedang berjalan.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from neural_forge import compile_graph, load_graph, validate
from neural_forge.datasets import CSVSpec, DatasetStore, PreparationStore
from neural_forge.datasets.training import PreparedData, load_training_data, training_config
from neural_forge.training import TrainConfig, train

torch.set_num_threads(1)
with TemporaryDirectory() as folder:
    root = Path(folder)
    store = DatasetStore(root)
    with Path("examples/regression-research.csv").open("rb") as stream:
        version = store.import_csv(stream, name="Regresi demo", spec=CSVSpec(("x",), "y", "regression"))

    preparation = PreparationStore(store)
    split = preparation.create_split(
        version.version_id, method="random", seed=42, fractions=(0.70, 0.15, 0.15),
    )
    transform = preparation.create_transform(
        version.version_id, split.split_id, imputation="error", standardize=True,
    )
    reference = PreparedData(version.version_id, split.split_id, transform.transform_id)
    graph = validate(load_graph("examples/regression.nfir.json")).require_valid()
    profile = training_config(root, graph, reference, 50)
    model = compile_graph(graph, device=profile["device"], seed=profile["seed"])
    prepared = load_training_data(root, reference, dtype="float32")
    config_keys = ("task", "learning_rate", "optimizer", "epochs", "batch_size", "seed")
    config = TrainConfig(**{name: profile[name] for name in config_keys})
    result = train(model, prepared, config)
    last = result.epochs[-1]

    print(profile["train_count"], profile["val_count"], profile["test_count"])
    print(result.status, last.epoch)
    print(last.train.loss, last.train.mae)
    print(last.validation.loss, last.validation.mae)
    print(result.test)
```

**Hasil.** Run menyelesaikan 50 epoch. MSE train `0.0381966` dan MAE train `0.184561`. MSE validation `0.0473719` dan MAE validation `0.198775`. Split test tetap tercatat dengan empat anggota dan tidak diserahkan ke dataset yang dipakai training. Hasil test karena itu `None`. Angka tersebut adalah baseline pipeline pada dataset kecil. Evaluasi kualitas untuk penggunaan nyata memerlukan data yang representatif dan prosedur evaluasi yang sesuai. [Hasil browser dan provenance](../../evidence/data-foundation/browser-run.json) · [Tes pemisahan dan preprocessing](../../tests/test_research_data.py)

## 4. Memeriksa runtime dan meninjau diagnostik sebelum mengunduh

**Masalah.** Pengguna perlu membedakan runtime yang benar-benar dapat menjalankan model dari runtime yang sekadar berhasil membuka UI. Untuk mendiagnosis masalah, pengguna juga perlu mengetahui isi laporan sebelum membuat salinan yang bisa dibagikan.

**Pendekatan.** Jalankan probe dengan graph NFIR kecil. Probe menguji forward dan backward CPU serta melaporkan status workspace, ruang disk, dan koneksi loopback. Studio membatasi bidang laporan diagnostik dan mengikat unduhan ke pratinjau yang disetujui dalam sesi yang sama.

**Cara mengerjakan.**

1. Buka tombol perisai **Status and privacy** di toolbar. Pada tab **Runtime**, biarkan **Include a CUDA check** kosong dan pilih **Run runtime check**. Periksa **CPU ready** dan `CPU_PROBE_OK`.
2. Pada tab **Privacy**, pilih **Preview diagnostics**. Tinjau JSON. Tombol **Download diagnostics** baru aktif setelah **I reviewed this report and choose to download it** dicentang.
3. Unduh `neuralforge-diagnostics.json` dan bandingkan isinya dengan pratinjau. Pada profil uji yang baru, preferensi berbagi diagnostik mulai dalam keadaan mati. Mengubah preferensi tersimpan dan memberikan persetujuan untuk satu berkas adalah dua tindakan terpisah.
4. Jalankan tes backend yang menggunakan state sementara bila ingin memeriksa penolakan ekspor tanpa persetujuan, preview kedaluwarsa atau berubah, dan hasil probe CPU.

```powershell
uv run --locked pytest -q tests/test_studio_privacy.py tests/test_studio_readiness.py
```

**Hasil.** Sebanyak 17 tes backend lulus. Pada smoke test Chrome dengan runtime CPU terkelola, statusnya `READY_CPU`, CUDA tercatat `NOT_REQUESTED`, preferensi bertahan setelah reload, dan isi diagnostik unduhan cocok dengan pratinjau. Fixture membatasi Chrome ke origin lokal dan memblokir socket eksternal Python. Kedua pengaman mencatat nol percobaan koneksi eksternal selama rangkaian uji. Cakupan pengamatan mengikuti kedua pengaman fixture tersebut. [Hasil smoke test Chrome](../../evidence/release-foundation/offline-browser.json) · [Cara mengulang uji Chrome](../../evidence/release-foundation/README.md)
