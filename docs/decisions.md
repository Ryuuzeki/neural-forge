# Keputusan arsitektur Phase 01

Acuan setiap keputusan adalah NF-P1-001 revisi 1.0, terutama bagian 02–04. Keputusan yang masuk milestone berikutnya mendeskripsikan desain target.

## ADR-001 Gunakan PyTorch sebagai backend

**Konteks.** Engine perlu tensor, autograd, dan kernel CPU serta CUDA. Alternatifnya adalah autograd internal atau abstraksi beberapa backend.

**Keputusan.** Gunakan PyTorch untuk komputasi dan kontrak NFIR untuk arsitektur. Gunakan rumus manual atau oracle PyTorch independen untuk memeriksa hasil.

**Konsekuensi.** Kompatibilitas wheel dan perilaku perangkat menjadi bagian dari verifikasi. Tinjau kembali jika backend menghambat deployment yang disetujui atau pengukuran menunjukkan batas performa yang material.

## ADR-002 Gunakan DAG NFIR

**Konteks.** Model perlu mewakili cabang, penggabungan, dan beberapa port internal. Urutan layer sederhana cocok untuk model linear tetapi tidak mengekspresikan cabang.

**Keputusan.** Gunakan NFIR berversi dengan node, edge, dan endpoint eksplisit, serta satu node Input dan satu node Output.

**Konsekuensi.** Validator perlu memeriksa referensi, kardinalitas, keterjangkauan, dan siklus sebelum kompilasi. Tinjau kembali ketika kontrol alur dinamis atau lebih dari satu input atau output menjadi kebutuhan produk.

## ADR-003 Inferensi shape statis

**Konteks.** Dummy forward bisa mengalokasikan tensor besar dan mengubah state modul. Pemeriksaan sebelum alokasi perlu shape yang diketahui.

**Keputusan.** Propagasikan shape dengan dimensi per sampel tetap dan batch dinamis. Pakai forward kecil untuk menguji hasil inferensi.

**Konsekuensi.** Setiap operator memerlukan aturan shape dan pengujian parity. Tinjau kembali saat workload yang disetujui membutuhkan dimensi dinamis lain.

## ADR-004 Penyimpanan lokal

**Konteks.** Pengembangan awal perlu bekerja lokal dan dapat mereproduksi run. Penyimpanan layanan terpusat menambah kebutuhan jaringan, autentikasi, dan koordinasi perubahan.

**Keputusan.** Simpan proyek dan eksperimen di filesystem lokal dengan snapshot berversi, path terkontrol, dan penulisan atomik.

**Konsekuensi.** Recovery dan konflik penulis diuji pada filesystem target. Tinjau kembali saat kolaborasi beberapa pengguna atau sinkronisasi antar mesin diperlukan.

## ADR-005 Checkpoint lokal tepercaya

**Konteks.** Serialisasi objek hidup mengikat checkpoint ke kode dan memperluas permukaan eksekusi saat memuat file.

**Keputusan.** Gunakan state dict dan manifest integritas. Batasi loader Phase 01 pada checkpoint tepercaya yang dibuat secara lokal.

**Konsekuensi.** Versi format, graph digest, dan daftar state yang diharapkan diperiksa sebelum pemulihan. Tinjau kembali jika pertukaran checkpoint eksternal menjadi persyaratan dengan format dan model kepercayaan yang disetujui.

## ADR-006 CPU sebagai baseline

**Konteks.** CI dan mesin developer dapat memiliki driver dan akselerator berbeda. Baseline yang hanya memakai GPU membatasi reproduksi hasil.

**Keputusan.** Uji jalur referensi pada CPU dengan Python 3.11 dan PyTorch yang dikunci. Probe dan uji CUDA kondisional pada mesin dengan wheel dan perangkat CUDA yang kompatibel.

**Konsekuensi.** Hasil CPU dan CUDA dicatat berdasarkan eksekusi masing-masing. Tinjau kembali pilihan versi saat kompatibilitas wheel berubah atau baseline upgrade telah lulus smoke test.

## ADR-007 Registry operator berversi

**Konteks.** Arti atribut dan default memengaruhi identitas komputasi. Plugin yang dimuat dari JSON menambah risiko eksekusi input.

**Keputusan.** Gunakan registry internal dengan daftar operator yang diizinkan, kontrak atribut, dan revisi yang ikut dihitung dalam digest.

**Konsekuensi.** Perubahan semantik memerlukan pembaruan revisi dan fixture untuk memeriksa identitas graph. Tinjau kembali jika integrasi operator pihak ketiga menjadi persyaratan produk.
