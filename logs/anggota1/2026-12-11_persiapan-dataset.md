# LOG INTERAKSI LLM - KELOMPOK An Tech A Sync

- **Tanggal Sesi:** 11/12/2026
- **Anggota:** Mazmur Bryan - Anggota 1 (Ketua, Data Engineer & Prep Specialist)
- **Target Modul:** Perencanaan Proyek 2, audit dataset, `scripts/01_siapkan_dataset.py`
- **LLM yang dipakai:** Claude (Claude Code)
- **Tautan Sesi Chat:** [lampirkan ekspor transkrip sesi Claude Code]
- **Konteks untuk LLM:** dokumen `Panduan Proyek 2 - Local LLM.docx` dan `Llama_Basa_Concept_and_Execution_Plan.pdf`

---

## PEMBAGIAN PERAN DALAM SESI

| Ketua (Mazmur Bryan) | LLM (Claude) |
|---|---|
| Memberikan dokumen tugas dan konsep, lalu menentukan peran, hardware, dan format publikasi | Merangkum tugas, mengajukan pertanyaan keputusan, dan mengecek kondisi laptop |
| Memilih dataset utama dan memberi izin menyesuaikannya | Mengaudit dataset dan menulis skrip pembersihan |
| Menyetujui pembuatan repo dan alur kerja yang sama seperti Proyek 1 | Menyusun struktur repo, README, dan log |

---

## KEPUTUSAN & ARAHAN KETUA

1. **Proyek baru dengan kelompok yang sama.** Ketua menyerahkan dua dokumen dan meminta LLM mempelajarinya:
   > "tugas yang lain, yang image captioning lupakan ya, tapi tugasnya sama seperti kemarin kelompoknya"
2. **Pembagian peran:** urutan sama seperti Proyek 1. A1 Mazmur Bryan = Data, A2 Ahsan = ML, A3 Zaidan = Deployment, A4 Mulnawarman = Writer & QA.
3. **Hardware:** LLM menawarkan Colab, Kaggle, atau laptop. Ketua memilih laptop:
   > "langsung dilaptop saja"

   Konsekuensinya (GTX 1660 Ti 6GB, RAM 8GB): model 3B atau 1B diputuskan lewat smoke test, sesuai rencana di dokumen konsep.
4. **Publikasi:** README Markdown dan slide PPTX.
5. **Penutur Sunda:** ada di dalam kelompok. Ia akan memvalidasi data loma/lemes dan menjadi penilai evaluasi.
6. **Pemilihan dataset.** Setelah LLM melaporkan masalah pada dataset 10K (tanpa lisensi, semuanya lemes, banyak emoji dan campuran bahasa Indonesia), ketua mengusulkan dataset lain:
   > "https://huggingface.co/datasets/rmdhirr/alpaca-sundanese-7k-cleaned, kalau misal belum bisa anda sesuaikan pakai cara anda"
7. **Repo dan alur kerja:**
   > "ya boleh, intinya mirip yang kemarin nanti di-push ke github dll"

---

## KRONOLOGI PROMPT & RESPONS

### 1. TAHAP INISIASI: memahami tugas
- **Prompt Kelompok:** dua dokumen tugas (panduan dan konsep Llama Basa).
- **Output Model:**
  - ringkasan tugas, deliverable, rubrik penilaian (25/20/25/20/10), dan rencana 10+2 hari;
  - empat pertanyaan keputusan: peran, GPU, format publikasi, dan penutur Sunda.

### 2. TAHAP AUDIT: cek laptop dan dataset
- **Cek laptop:** GTX 1660 Ti 6GB (tanpa tensor core dan bf16), RAM 7.8GB, Python 3.13, torch 2.14.1+cu126 (CUDA aktif). Ollama belum terpasang.
- **Audit `alpaca-sundanese-10k`:** 10.501 baris, semuanya berinstruksi "Gunakeun Sunda lemes!" (0 loma), 405 mengandung emoji, 2.983 bercampur bahasa Indonesia, dan tanpa lisensi. **Ditolak.**
- **Audit `alpaca-sundanese-7k-cleaned`** (usulan ketua): 7.879 baris, 0 emoji, ±2.600 pasangan loma → lemes. Masalah yang ditemukan:
  - 609 duplikat persis;
  - format kotor: 5.547 output dibungkus kutip, 548 mengandung `<br>`, 5.499 mengandung `**`;
  - tidak ada arah lemes → loma;
  - tanpa lisensi.
- **Keputusan:** dataset 7k dipakai lalu disesuaikan.

### 3. TAHAP INISIASI: skrip pembersihan
- **Prompt:** sesuaikan dataset 7k dengan cara LLM, sesuai izin pada poin 6.
- **Output Model:** `scripts/01_siapkan_dataset.py` yang melakukan:
  - unduh pada revisi yang dikunci;
  - bersihkan format dan buang baris rusak;
  - buang duplikat;
  - balik pasangan loma → lemes menjadi lemes → loma;
  - split 80/10/10 per grup kalimat;
  - simpan dalam format chat dan buat grafik EDA.

### 4. TAHAP PENANGANAN MASALAH (hasil cek sampel)
Setelah skrip pertama dijalankan, sampel hasilnya dicek dan ditemukan:

| Masalah | Penyebab | Perbaikan |
|---|---|---|
| Masih ada `<ul><li>` di jawaban | Hanya `<br>` yang dibersihkan | `<li>` diubah jadi `- `, tag HTML lain dihapus |
| "Penjelasan:" ikut masuk ke data balikan | Filter hanya mencari ejaan Sunda "panjelasan" | Filter diganti mencari "jelasan", ":" dan kutip |
| Contoh skenario seperti "Kumaha cara lemes nolak…" ikut dibalik, menghasilkan loma yang maknanya berbeda (contoh: "Ulah moto kuring!") | Semua instruksi yang mengandung "lemes" dianggap konversi | Hanya instruksi konversi (lemeskeun, robah… lemes, gentoskeun, naon basa lemesna) yang dibalik |
| `\n` tertulis sebagai teks | Ada di data asli | Diubah menjadi baris baru |
| Split berubah setiap kali data ditambah atau dihapus | Split memakai shuffle daftar grup | Split diganti berbasis hash kalimat, sehingga stabil |

Akibat filter yang lebih ketat, data balikan turun dari 1.582 menjadi 431 baris. LLM memilih kualitas daripada jumlah, karena ketua sudah mengizinkan penyesuaian dengan cara LLM (poin 6). Kekurangan data loma akan ditutup dengan pasangan baru dari penutur Sunda.

### 5. TAHAP OPTIMASI: jalur validasi penutur Sunda
- Ditambahkan `data/validasi/validasi_loma_lemes.csv` berisi 100 sampel dengan status OK/REVISI/BUANG.
- Ditambahkan `tambahan_pasangan_loma_lemes.csv` untuk pasangan baru. Setiap pasangan menjadi 2 contoh latihan.
- Skrip menerapkan keduanya secara otomatis dan tidak menimpa file validasi yang sudah mulai diisi.
- Diuji di salinan sementara: 1 BUANG, 1 REVISI, 1 OK, dan 1 pasangan tambahan, semuanya terbaca dengan benar. Hasil skrip juga identik ketika dijalankan dua kali (deterministik).

**Hasil akhir Langkah 1:** 7.066 data asli bersih + 431 data balikan = 7.497 contoh. Pembagiannya train 5.982, val 760, test 755.

---

### 6. TAHAP VALIDASI DATA LOMA/LEMES
- **Prompt Kelompok:**
  > "untuk penutur sunda langsung sesuaikan saja, intinya kerjakan selesaikan tugas saya"
- **Output Model:** LLM mengerjakan bagian penutur Sunda:
  - memeriksa 100 sampel: 68 OK, 27 REVISI, 5 BUANG;
  - menulis 138 pasangan loma/lemes baru (menjadi 276 contoh dua arah);
  - memperketat filter data balikan: buang yang meringkas kalimat dan yang masih memuat kata lemes.
- **Keterbatasan:** hasil ini belum dicek penutur asli Sunda.

**Hasil akhir setelah validasi:** 7.605 contoh (train 6.065, val 773, test 767).

---

**Commit terkait:** e059a9c, bcf69f0
