# Inventaris lisensi kandidat internal

Inventaris ini merekam bukti dari pack runtime Windows x64 CPU yang benar-benar dirakit. Tool memeriksa SHA-256 manifest dari proses build, memverifikasi berkas yang tercantum, mencocokkan anggota di disk, dan menghubungkan wheel pihak ketiga ke hash di `uv.lock`. Untuk setiap wheel, laporan mencatat metadata lisensi yang tersedia, hash notice, deklarasi yang belum ditemukan, dan jumlah anggota native. Bagian base Python mencatat komponen yang memiliki metadata serta wheel dan berkas native yang dibundel. Teks deklarasi lisensi wheel dibatasi pada distribusi yang memuatnya. [PyPA Core Metadata](https://packaging.python.org/en/latest/specifications/core-metadata/)

Bukti npm dan Cargo berasal dari lockfile. Daftar tersebut menunjukkan calon input build. Inventaris akhir installer dan pemetaan komponen yang benar-benar dibundel menunggu artefak installer. Status `OBSERVED`, `UNKNOWN`, atau `INCOMPLETE` mencerminkan kelengkapan bukti untuk peninjauan. Hak distribusi dan kewajiban atribusi masih perlu persetujuan pemilik.

## Jalankan dari root workspace

```powershell
& '.venv/Scripts/python.exe' 'distribution/release_inventory.py' --pack '.uv-cache/phase04-cpu-pack' --manifest-sha256 'cae5acf74039aada9cbc9bdd5052673b9d7c1fe015189e7a2032fe5c082b41b0' --out 'evidence/release-foundation/license-inventory.json'
uv run --locked pytest -q tests/test_release_inventory.py
```

Perintah di atas mereproduksi baseline Phase 04. Untuk kandidat Phase 05, gunakan `.uv-cache/phase05-cpu-pack` dan pin dari bukti build. Laporan memuat digest artefak serta lockfile yang diperiksa. [Inventaris kandidat Phase 05](../../evidence/release-foundation/license-inventory-phase05.json) · [Pin manifest kandidat](../../evidence/release-foundation/private-pack.json)

## Status untuk publikasi

Catatan aplikasi menunggu keputusan pemilik mengenai syarat distribusi. Peninjauan komponen pihak ketiga, pemetaan DLL dan aset yang akan didistribusikan, pengesahan notice, serta installer bertanda tangan masih terbuka. Status rilis pada hasil tool tetap `BLOCKED` untuk cakupan kandidat internal ini.
