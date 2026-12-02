# NEURALFORGE

Spesifikasi dasar proyek adalah *NEURAL FORGE Phase 01 Handbook*, revisi 1.0 (NF-P1-001). Lihat [backlog](docs/backlog.md) untuk urutan milestone dan [catatan keputusan](docs/decisions.md) untuk alasan pemilihan desain.

- Implementasikan kontrak yang berlaku untuk milestone aktif. Tinjau perubahan skema, batas keamanan, dan toleransi numerik terhadap handbook.
- Jaga aliran dependensi dari CLI dan service ke kontrak inti. Parser memproses data deklaratif dengan registry internal. Eksekusi tensor memakai PyTorch.
- Jalankan pengujian yang relevan untuk tiap perubahan. Catat lingkungan, pengujian kondisional yang dilewati, kegagalan, dan lokasi bukti. Tandai tiket `PASS` setelah kriteria penerimaannya terpenuhi dan buktinya tersedia.
- Gunakan CPU sebagai baseline. Klaim dukungan CUDA memerlukan probe dan pengujian aktual pada lingkungan CUDA. Verifikasi batas penyimpanan dan bandwidth sebelum mengunduh dataset.
- Perbarui contoh dan dokumentasi ketika kontrak publik berubah. Catat perubahan acceptance criteria melalui ADR sesuai handbook.
