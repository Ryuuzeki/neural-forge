# Bukti pengujian Studio lokal

Verifikasi pada Windows x64, Python 3.11.18, PyTorch 2.10.0 CPU, dan Chrome. Server menyajikan build Vite dan API dari origin loopback yang sama.

| Pemeriksaan | Hasil |
| --- | --- |
| Suite Python dengan profil CPU | 376 lulus. Dua tes CUDA dikeluarkan dari suite CPU. |
| Instalasi npm dari lockfile, Vitest, dan build Vite | Build berhasil dan 14 tes frontend lulus. Vite melaporkan peringatan directive dependensi dan ukuran chunk JavaScript. |
| Chrome dengan backend dan draft store nyata | Edit Linear memperbarui parameter dari 101.770 menjadi 50.890. Node terputus menghasilkan diagnostik. CNN menampilkan 31.530 parameter. Draft tersimpan, diduplikasi dan dibuka dari sesi browser baru. Ekspor menghasilkan ZIP mandiri. |
| Chrome dengan worker CPU nyata | XOR selesai pada 500 epoch dengan 4/4 sampel latih. Run regresi dapat dibatalkan. |
| Regresi sintetis melalui engine | MSE validasi 3,02 × 10⁻¹² dan MSE uji 2,61 × 10⁻¹² pada split terpisah. |

- [JUnit Python](junit.xml) dan [coverage](coverage.xml)
- [Versi lingkungan dan hash lockfile](environment.json)
- [Metrik XOR dan regresi](synthetic-training.json) dan [hasil HTTP worker](worker-smoke.json)
- [Tampilan editor](studio.png) dan [tampilan training](training.png)

Gate G1 dan G2 masih terbuka. Bukti di folder ini mencakup aplikasi lokal dan fixture CPU sintetis. CUDA, run MNIST, checkpoint dan resume, prediksi dari run, publikasi proyek P1, riwayat dan grouping canvas, serta audit performa dan aksesibilitas penuh tercatat di [backlog Phase 02](../../docs/phase-02/BACKLOG_P2.md).
