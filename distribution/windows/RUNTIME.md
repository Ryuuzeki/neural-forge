# Runtime Windows CPU terkelola

Tooling NF-050 menyiapkan pack internal dari CPython 3.11 x64 yang telah disetujui dan wheel yang dipilih dari CPU profile di `uv.lock`. Build tooling memakai Python lingkungan pengembangan, `uv`, dan paket `packaging`. Pembentukan pack dapat mengunduh wheel terkunci untuk mengisi cache. [Ekspor lockfile uv](https://docs.astral.sh/uv/concepts/projects/export/)

Dari root proyek, gunakan direktori base Python yang telah disetujui. Direktori pack tujuan harus baru.

```powershell
& '.venv/Scripts/python.exe' 'distribution/windows/build_runtime_pack.py' --base '<base Python 3.11 x64>' --out '.uv-cache/phase04-cpu-pack'
```

Manifest mencatat kunci ABI, versi Python dan Torch CPU, SHA-256 lockfile, serta SHA-256 setiap file base dan wheel. Simpan digest `manifest.json` dari proses build yang disetujui sebagai pin terpisah. Hash memverifikasi integritas terhadap pin tersebut. Distribusi eksternal memerlukan kanal kepercayaan dan proses signing yang diverifikasi.

```powershell
$nfPack = '.uv-cache/phase04-cpu-pack'
$nfState = '.neural-forge/runtime-preview'
& '.venv/Scripts/python.exe' -m neural_forge.distribution.runtime verify --pack $nfPack --manifest-sha256 '<approved SHA-256>'
& '.venv/Scripts/python.exe' -m neural_forge.distribution.runtime provision --root $nfState --pack $nfPack --manifest-sha256 '<approved SHA-256>'
& '.venv/Scripts/python.exe' -m neural_forge.distribution.runtime active --root $nfState
```

Provisioning menyalin payload terverifikasi ke direktori final baru, membangun venv di sana, lalu memasang hanya wheel lokal dengan hash terverifikasi. Probe CPU menjalankan validasi NFIR, kompilasi, forward dan backward. Pointer `active.json` baru dipublikasikan setelah probe lulus. Kandidat gagal ditandai `FAILED` dan runtime lama tetap tersedia. [Dokumentasi Python venv](https://docs.python.org/3/library/venv.html) · [Pemasangan pip dengan hash](https://pip.pypa.io/en/stable/topics/secure-installs/)

Setelah provisioning lulus, jalankan preview dari interpreter aktif. Perintah ini memakai build UI dan contoh yang sudah ada di root workspace.

```powershell
$nfActive = (& '.venv/Scripts/python.exe' -m neural_forge.distribution.runtime active --root '.neural-forge/runtime-preview') | ConvertFrom-Json
& $nfActive.interpreter -I -m neural_forge desktop
```

Gunakan `desktop --smoke --json` untuk pemeriksaan tanpa membuka jendela.

Cakupan ini adalah provisioning CPU lokal. Uji installer pada VM bersih, penandatanganan, dan pack CUDA berada pada backlog G4.
