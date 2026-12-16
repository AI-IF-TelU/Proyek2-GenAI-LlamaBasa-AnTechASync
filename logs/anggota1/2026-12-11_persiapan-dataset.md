# LOG INTERAKSI LLM - KELOMPOK An Tech A Sync

- **Tanggal Sesi:** 11/12/2026 - 16/12/2026
- **Anggota:** Mazmur Bryan - Anggota 1 (Ketua, Data Engineer & Prep Specialist, Fine-Tuning, Deployment)
- **Target Modul:** Perencanaan Proyek 2, persiapan dan validasi data, fine-tuning QLoRA, deployment Ollama, persiapan presentasi, dan finalisasi
- **Cakupan:** seluruh pekerjaan yang dilakukan pada sesi ketua, termasuk bagian training dan deployment
- **LLM yang dipakai:** Claude (Claude Code)
- **Konteks untuk LLM:** dokumen `Panduan Proyek 2 - Local LLM.docx` dan `Llama_Basa_Concept_and_Execution_Plan.pdf`

> Catatan: prompt pada log ini sudah dirapikan ke bahasa Indonesia baku. Susunan kalimatnya tidak sama persis dengan percakapan asli, tetapi maksudnya tetap.

---

## PEMBAGIAN PERAN DALAM SESI

| Ketua (Mazmur Bryan) | LLM (Claude) |
|---|---|
| Memberikan dokumen tugas dan konsep, lalu menentukan peran, perangkat, dan format publikasi | Merangkum tugas, mengajukan pertanyaan keputusan, dan memeriksa kondisi laptop |
| Memilih dataset utama dan mengizinkan penyesuaian | Mengaudit dataset dan menulis skrip pembersihan |
| Menyetujui pembuatan repo dan alur kerja seperti Proyek 1 | Menyusun struktur repo, README, dan log |
| Mengarahkan training dan menyetujui perangkat lunak untuk deployment | Menjalankan training QLoRA dan membuat model di Ollama |
| Memeriksa hasil anggota lain dan memutuskan merge | Memverifikasi hasil evaluasi dan melakukan merge |
| Menentukan isi dan tingkat kesederhanaan slide | Merevisi slide di Canva dan menjelaskan materi presentasi |

---

## KEPUTUSAN KETUA

1. **Proyek baru dengan kelompok yang sama** seperti Proyek 1.
2. **Pembagian peran** mengikuti urutan Proyek 1: A1 Mazmur Bryan (Data), A2 Ahsan (ML), A3 Zaidan (Deployment), A4 Mulnawarman (Writer & QA). Dalam pelaksanaannya, ketua juga mengerjakan fine-tuning dan deployment.
3. **Perangkat training:** laptop sendiri (GTX 1660 Ti 6GB, RAM 8GB), bukan Colab atau Kaggle. Pilihan model 3B atau 1B ditentukan lewat smoke test.
4. **Publikasi:** README Markdown dan slide PPTX.
5. **Dataset:** memakai `alpaca-sundanese-7k-cleaned` dan menyesuaikannya bila perlu.
6. **Repo dan alur kerja:** sama seperti Proyek 1, kode di-push ke GitHub organisasi.
7. **Validasi bahasa Sunda:** dikerjakan dengan bantuan LLM.

---

## KRONOLOGI PROMPT & RESPONS

### 1. Memahami Tugas
- **Prompt:**
  > "Pelajari panduan Proyek 2 dan dokumen konsep Llama Basa. Kelompok kami sama seperti proyek sebelumnya. Jelaskan tugasnya, tujuannya, dan keluaran yang harus dikumpulkan."
- **Respons LLM:**
  - ringkasan tugas, keluaran, rubrik penilaian (25/20/25/20/10), dan rencana 10+2 hari;
  - pertanyaan keputusan mengenai peran, GPU, format publikasi, dan penutur Sunda.

### 2. Audit Laptop dan Dataset
- **Prompt:**
  > "Periksa apakah ada hal yang perlu diputuskan sebelum pengerjaan dimulai."
- **Pemeriksaan laptop:** GTX 1660 Ti 6GB (tanpa dukungan bf16), RAM 7,8GB, Python 3.13, torch 2.14.1+cu126 dengan CUDA aktif. Ollama belum terpasang.
- **Audit `alpaca-sundanese-10k`:** 10.501 baris, seluruhnya berinstruksi bahasa lemes (tidak ada loma), 405 mengandung emoji, 2.983 bercampur bahasa Indonesia, dan tanpa lisensi. **Tidak dipakai.**

### 3. Pemilihan Dataset
- **Prompt:**
  > "Gunakan dataset `rmdhirr/alpaca-sundanese-7k-cleaned`. Jika belum sesuai, lakukan penyesuaian yang diperlukan."
- **Hasil audit:** 7.879 baris, tanpa emoji, sekitar 2.600 pasangan loma → lemes. Masalah yang ditemukan:
  - 609 baris duplikat persis;
  - 5.547 jawaban dibungkus tanda kutip, 548 mengandung `<br>`, dan 5.499 mengandung `**`;
  - tidak ada contoh arah lemes → loma;
  - lisensi tidak dicantumkan.

### 4. Skrip Pembersihan Data
- **Prompt:**
  > "Buat repo seperti Proyek 1 dan mulai siapkan datanya, lalu push ke GitHub."
- **Respons LLM:** `scripts/01_siapkan_dataset.py` yang:
  - mengunduh dataset pada revisi yang dikunci;
  - membersihkan format dan membuang baris rusak serta duplikat;
  - membalik pasangan loma → lemes menjadi lemes → loma;
  - membagi data 80/10/10 per grup kalimat;
  - menyimpan data dalam format chat dan membuat grafik analisis.

### 5. Penanganan Masalah dari Pengecekan Sampel

| Masalah | Penyebab | Perbaikan |
|---|---|---|
| Masih ada tag `<ul><li>` di jawaban | Hanya `<br>` yang dibersihkan | `<li>` diubah menjadi `- `, tag HTML lain dihapus |
| Kata "Penjelasan:" ikut masuk ke data balikan | Filter hanya mencari ejaan "panjelasan" | Filter diganti mencari "jelasan", ":" dan tanda kutip |
| Contoh skenario ikut dibalik sehingga makna loma berubah | Semua instruksi berisi "lemes" dianggap konversi | Hanya instruksi konversi yang dibalik |
| `\n` tertulis sebagai teks | Sudah ada di data asli | Diubah menjadi baris baru |
| Pembagian data berubah setiap data ditambah atau dihapus | Pembagian memakai pengacakan daftar grup | Diganti dengan pembagian berbasis hash kalimat |

Jalur validasi juga ditambahkan: `validasi_loma_lemes.csv` (100 sampel) dan `tambahan_pasangan_loma_lemes.csv`. Hasil skrip identik ketika dijalankan dua kali.

### 6. Validasi Data Loma/Lemes
- **Prompt:**
  > "Kerjakan juga bagian validasi bahasa Sunda, lalu lanjutkan penyelesaian tugas."
- **Respons LLM:**
  - memeriksa 100 sampel: 68 OK, 27 REVISI, 5 BUANG;
  - menulis 138 pasangan loma/lemes baru (276 contoh dua arah);
  - memperketat filter data balikan: membuang jawaban yang hanya meringkas dan yang masih memuat kata lemes;
  - memisahkan 50 soal uji dan memastikan tidak muncul di data latih.
- **Keterbatasan:** validasi dan pasangan baru ini belum dicek oleh penutur asli Sunda.

**Hasil akhir tahap ini:** 7.605 contoh. Angka ini berubah setelah perbaikan pada tahap 7.

---

### 7. Memperbaiki Baris Dataset yang Rusak
- **Prompt:**
  > "Lanjutkan penyelesaian tugas."
- **Temuan:** sebagian baris kolomnya tergeser (instruksi berisi nomor urut, input dan jawaban menempel).
- **Perbaikan:** parser perbaikan di `01_siapkan_dataset.py`; 528 baris berhasil diperbaiki. Template chat juga diganti dengan template tanpa baris tanggal.
- **Hasil:** 7.596 contoh (train 6.081, val 764, test 751).

### 8. Smoke Test dan Fine-Tuning
- **Prompt:**
  > "Lanjutkan training sampai selesai, lalu analisis dan perbaiki hasilnya sebelum masuk ke tahap deployment."
- **Smoke test:** model 3B muat (VRAM 4,61 GB), val loss turun 3,73 → 2,85 dalam 20 langkah. Dipakai 3B.
- **Training:** QLoRA 4-bit, rank 16, alpha 32, 1 epoch, 841 langkah, data loma diulang 3 kali.
- **Hasil:** val loss 3,64 → 1,28; perplexity 38,0 → 3,6; VRAM puncak 4,93 GB; sekitar 5,5 jam.
- **Analisis:** perubahan loma/lemes pada kalimat pendek membaik; kalimat situasi bebas dan pengetahuan umum masih sering keliru. Training tambahan tidak dilakukan.
- **Pengaturan laptop:** dengan persetujuan ketua, mode daya diubah ke High performance selama training, lalu dikembalikan.

**Error saat training:**

| Pesan / gejala | Solusi |
|---|---|
| Kode keluar `0xc0000374` | pyarrow, pandas, scipy dipasang di `.venv` |
| Instalasi Unsloth macet | diganti transformers + peft + bitsandbytes |
| `triton` tidak ditemukan | `use_kernels=False` |
| `os error 1455` | bobot model dipecah menjadi file kecil |
| `WinError 1450` | pemindaian modul `lomo_optim` dimatikan |
| CUDA out of memory | training dilanjutkan otomatis dari checkpoint |
| Training sangat lambat | laptop didinginkan dan mode daya diubah |

### 9. Deployment ke Ollama
- **Prompt:**
  > "Lanjutkan sampai model berhasil berjalan."
- **Masalah:** Ollama 0.40.21 menolak `--quantize q4_K_M`, tidak memiliki runtime MLX untuk impor safetensors, dan tidak lagi mendukung adapter LoRA.
- **Keputusan ketua:** menyetujui unduhan Ollama 0.12.11 portable (1,93 GB) dari rilis resmi. Sha256 cocok.
- **Masalah lanjutan:** server berhenti karena `fatal error: out of memory` saat konversi. OneDrive memakai sekitar 10,8 GB memori virtual.
- **Solusi:** tensor diproses satu per satu (`GOMAXPROCS=1`) dan OneDrive ditutup sementara.
- **Hasil:** model `llama-basa` dan `llama-basa-dasar` (Q4_K_M) berhasil dibuat. Uji dua pertanyaan:
  - "Maneh geus dahar?" → "Anjeun parantos neda?"
  - "Abdi badé mulih heula." → "Kuring rék balik heula."

### 10. Laptop Mati Saat Evaluasi
- **Kejadian:** laptop mati mendadak dua kali ketika 50 soal uji dijalankan dengan GPU. Windows mencatat mati tidak wajar tanpa layar biru. Penyebab belum dipastikan (diduga panas atau daya).
- **Prompt:**
  > "Jangan lanjutkan dahulu."
- **Tindakan:** semua proses model dihentikan. Evaluasi kemudian dijalankan oleh anggota 2 di laptopnya (lihat tahap 12).

### 11. Serah Terima
- **Prompt:**
  > "Push hasil yang sudah ada ke GitHub agar dilanjutkan anggota lain, dan rapikan log."
- **Hasil:** kode, adapter, notebook, README, dan `TUGAS_LANJUTAN.md` di-push.

---

### 12. Pemeriksaan Hasil Evaluasi
- **Prompt:**
  > "Periksa hasil yang di-push anggota 2. Apakah sudah sesuai dan layak di-merge?"
- **Pemeriksaan:** pull request anggota 2 dibaca, dan ringkasan evaluasi dihitung ulang dengan skrip di `main`. Hasilnya identik.
- **Hasil:** ketepatan register 12,5% -> 85,0%; chrF 21,3 -> 65,1; rata-rata penilaian buta 1,36 -> 3,67 (1 penilai).

### 13. Persiapan Presentasi
- **Prompt:**
  > "Jelaskan proyek ini dari awal dengan bahasa yang sederhana, termasuk istilah-istilahnya, untuk persiapan presentasi."
- **Respons LLM:** penjelasan dataset, data balikan, QLoRA, loss, perplexity, register, chrF, penilaian buta, dan contoh jawaban untuk pertanyaan dosen.

### 14. Revisi Slide
- **Prompt:**
  > "Perbaiki slide di Canva dengan gaya yang tetap sama: tampilkan jumlah dataset dan tautannya, sinkronkan angka antarhalaman, jelaskan data tambahan, dan sederhanakan halaman training."
- **Perubahan:** halaman 2 (jumlah dan tautan dataset), 3 (istilah), 5 (asal 7.056 menjadi 7.596), 6 (penjelasan QLoRA tanpa angka teknis), 10 (jumlah penilai), dan 12 (langkah berikutnya).

### 15. Finalisasi
- **Prompt:**
  > "Push semuanya, merge, dan finalkan."
- **Hasil:** pull request anggota 2 di-merge, screenshot demo dimasukkan ke README, bug folder `.cache` pada dua skrip diperbaiki, dan dokumen status diperbarui.

---

**Commit terkait:** a6de92c, 23ca450, 00d8597, 70bc79c, cb5d87e, 0bdc661, faaace3, 979babd, 9104bd4, ba9ada2
