# Backlog Phase 01

Sumber tiket dan kriteria penerimaan adalah NF-P1-001 revisi 1.0, bagian 04–07 dan 10–11. Entri pada kolom tiket mengikuti urutan `T01` dan seterusnya. Contoh ID lengkap adalah `NF-002-T02` untuk parser JSON yang menolak kunci duplikat.

## Milestone dan bukti keluar

| Milestone | Pekerjaan utama | Bukti keluar |
| --- | --- | --- |
| M1 Foundation | NF-014 setup, NF-013 fondasi diagnostik, NF-001, NF-002 | Instalasi bersih, parser NFIR, dan kerangka pengujian |
| M2 Graph | NF-003 dan NF-005 setelah M1 | Fixture topology dan shape |
| M3 Execution | NF-006, NF-004, NF-007, NF-008 setelah M2 | Parity forward dan backward |
| M4 Training | NF-010 dan NF-009 setelah M3 | Run XOR, regresi, dan MNIST |
| M5 Persistence | NF-011 dan NF-012 setelah M4 | Save, load, dan resume |
| M6 Verification | NF-014 final setelah seluruh modul | Bukti G1 dan rilis v0.1.0 |

## Tiket per modul

| Modul | Tiket berurutan | Status |
| --- | --- | --- |
| NF-001 Tensor | TensorSpec dan dtype. Validasi shape dan device. Transfer batch dan kontrak label. Ringkasan finite dan diagnostik. Estimasi memori. Parity unit dan dokumentasi. | `PASS` untuk baseline CPU. Smoke CUDA `BLOCKED` oleh unduhan runtime. [Bukti M1](../evidence/m1/README.md) |
| NF-002 Graph definition | JSON Schema 2020-12. Parser JSON ketat. Graph dan endpoint bertipe. Normalisasi atribut registry. Canonical digest. Round trip dan fixture. | `PASS`. [JUnit](../evidence/m1/junit.xml) |
| NF-003 Graph validator | Integritas referensi. Port cardinality. Reachability. Kahn ordering dan cycle. Laporan semantic dan resource. Negative dan property tests. | `PASS` pada fixture topologi dan validasi statis. |
| NF-004 Compiler | ExecutionPlan. Slot mapping. Module factory dispatcher. Hasil dan statistik compile. Identitas dan independensi graph. Parity cabang dan chain. | `PASS` pada parity CPU. |
| NF-005 Shape inference | Propagasi TensorSpec. Linear, activation, dan norm. Conv dan pool. Flatten, reshape, dan transpose. Add, concat, dan split. Parity property dan limits. | `PASS` pada parity operator CPU dan fixture graph. |
| NF-006 Model builder | Dense dan conv factories. Activation dan pool factories. Norm dan dropout factories. Kebijakan inisialisasi. LazyLinear lowering. Tes parameter dan buffer. | `PASS` pada adapter operator dan fixture CPU. |
| NF-007 Forward | Slot executor. Multi-output dan fan-out. Last-use release. Runtime shape guard. Pemulihan mode predict. Parity dan stress forward. | `PASS` pada fixture parity CPU. Stress dan CUDA belum diverifikasi. |
| NF-008 Autograd | Integrasi backward. Reset dan ringkasan gradient. Non-finite guard. Gradient clipping opsional. Finite difference oracle. Parity gradient antar cabang. | `PASS` pada parity gradien dan gradcheck CPU. |
| NF-009 Training | Validasi task dan loss. Dataset adapter dan split. Optimizer registry. Loop metrik train dan eval. Run lifecycle dan cancel events. MLP dan CNN end-to-end. | `PASS` pada fixture sintetis XOR dan regresi CPU. MNIST masih terbuka. |
| NF-010 Device | Doctor probe. Device policy auto dan explicit. CPU smoke test. CUDA smoke test. RAM dan VRAM guard. Simulasi OOM dan diagnostik. | `NOT STARTED` untuk modul penuh |
| NF-011 Checkpoint | State bundle dan manifest. Atomic save dan retention. Strict trusted load. Resume epoch dengan RNG dan optimizer. Tes korupsi dan continuation. | `NOT STARTED` |
| NF-012 Project | Versioned wrapper. Workspace safe path. Atomic save dan lock. Run snapshot dan penolakan migration. Round trip dan conflict tests. | `NOT STARTED` |
| NF-013 Diagnostics | Error taxonomy. Field ValidationReport. Run events dan JSONL. CLI exit code dan redaksi log. Negative contract tests. | `PASS` untuk kontrak M1. Integrasi lifecycle dijadwalkan pada M4. [JUnit](../evidence/m1/junit.xml) |
| NF-014 Test framework | Pytest fixtures dan oracles. CI dan coverage. Suite reproducibility. Benchmark harness. Bukti G1. | `PASS` untuk instalasi bersih dan suite CPU lokal. Workflow CI siap dijalankan. Benchmark dan bukti G1 dijadwalkan pada M6. [Bukti M1](../evidence/m1/README.md) |

G1 mencakup kompilasi MLP, CNN, dan graph bercabang, penolakan graph invalid, parity numerik, training nyata, smoke test CPU dan CUDA, persistence serta resume, dan pengujian instalasi serta keamanan. Status G1 dicatat dari eksekusi rangkaian verifikasi pada M6.
