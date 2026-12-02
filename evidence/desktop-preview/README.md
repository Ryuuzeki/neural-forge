# Bukti preview desktop Windows

Suite lokal Windows meluluskan 407 tes Python CPU dan 18 tes frontend. Dua tes CUDA dipisahkan. Build produksi Studio lulus.

| Pemeriksaan | Hasil |
| --- | --- |
| Host runtime | Nonce dan versi protokol diverifikasi, port loopback dialokasikan OS, state dengan path Unicode terbuka, dan instance kedua untuk state yang sama ditolak. |
| Provisioning CPU | Pack berisi 29 wheel dan base Python. Instalasi offline mengaktifkan interpreter terkelola setelah validasi NFIR, kompilasi, forward dan backward CPU lulus. |
| Proses dan training | Permintaan shutdown biasa mengembalikan busy saat training aktif. Pembatalan eksplisit menutup runtime. Saat proses induk fixture dihentikan, endpoint backend ikut tertutup. |
| UI Studio | Chrome membuka Help dan memvalidasi salinan XOR lewat backend desktop yang berjalan dari interpreter terkelola. Uji Help terpisah memeriksa navigasi keyboard, pilihan bahasa Indonesia, training singkat, unduhan ZIP, dan pemulihan progres setelah reload. |
| Tauri dan installer | Source shell, konfigurasi yang lolos skema resmi, dan Cargo lockfile tersedia. Build native dan NSIS menunggu toolchain MSVC dan Windows SDK. Uji VM bersih, signing, CUDA, dan beta eksternal masih terbuka. |

- [JUnit Python](junit.xml)
- [Smoke lifecycle Windows](host-lifecycle.json)
- [Provisioning dan smoke runtime CPU](runtime-cpu.json)
- [Peluncuran dari interpreter terkelola](managed-launch.json)
- [Smoke browser lewat desktop host](desktop-browser.json)
- [Tampilan Help](help.png)
- [Status Phase 04](../../docs/phase-04/README.md)

Gate G4 dan verifikasi penerimaan fase sebelumnya masih terbuka.
