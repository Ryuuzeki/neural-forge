# Bukti verifikasi M1 Foundation

Instalasi bersih di Windows x64 lulus 123 tes CPU. Dua tes CUDA dipisahkan dari suite CPU. Cakupan baris adalah 97,5% dan cakupan cabang 95,8%. Uji digest kanonis dan numerik float64 diulang tiga kali dengan hasil yang sama. Skema NFIR tersedia dalam instalasi non-editable.

| Pemeriksaan | Hasil |
| --- | --- |
| `uv lock --check` dan `uv sync --locked --no-editable` di environment baru | Lulus. Versi runtime dan hash lockfile tercatat. |
| CPU `doctor`, `validate` MLP, dan `inspect` residual | Lulus. `doctor --require-cuda` pada build CPU mengembalikan exit code 3 dan `E500_CUDA_UNAVAILABLE`. |
| PyTorch CUDA pada RTX 3050 Laptop GPU | `NOT RUN`. Driver mengenali perangkat. Unduhan wheel 2,7 GiB berhenti dan percobaan ulang terputus sebelum instalasi selesai. |
| GitHub Actions Windows dan Linux | `NOT RUN`. Workflow tersedia di `.github/workflows/ci.yml`. |
| Gate G1 | `NOT RUN`. Gate penuh dijadwalkan pada M6. |

- [Environment dan hash lockfile](environment.json)
- [JUnit CPU](junit.xml)
- [Cakupan CPU](coverage.xml)
- [Laporan doctor CPU](doctor-cpu.json)
- [Laporan permintaan CUDA pada build CPU](doctor-cpu-require-cuda.json)

Perintah untuk menghasilkan laporan CPU dari root proyek.

```powershell
uv sync --locked
uv run --locked pytest -m 'not cuda' --cov --cov-report=xml:evidence/m1/coverage.xml --junitxml=evidence/m1/junit.xml
```
