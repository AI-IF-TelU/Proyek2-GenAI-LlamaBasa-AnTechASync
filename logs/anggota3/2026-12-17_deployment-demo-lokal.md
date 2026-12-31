# LOG INTERAKSI LLM - KELOMPOK An Tech A Sync

- **Tanggal Sesi:** 14/12/2026 dan 17/12/2026
- **Anggota:** Zaidan Daffa Abdillah - Anggota 3 (Deployment & Integration)
- **Target Modul:** Deployment lokal di Ollama dan demo Streamlit (`app.py`)
- **LLM yang dipakai:** Claude (Claude Code, aplikasi desktop)
- **Tautan Sesi Chat:** sesi lokal Claude Code, tanpa tautan publik

> Disusun pada 31/12/2026 dari riwayat sesi yang tersimpan, dengan bantuan Claude. Prompt diparafrasekan ke bahasa baku tanpa mengubah maksudnya, dan hanya yang berkaitan dengan deployment yang dicantumkan. Pesan eror disalin apa adanya.

---

## KRONOLOGI PROMPT & RESPONS

### 1. TAHAP INISIASI (Memahami status deployment)
- **Prompt:**
  > "Bagaimana proses deployment untuk proyek ini?"

  > "Apakah benar fine-tuning sudah selesai, tetapi file GGUF belum tersedia di GitHub sehingga prosesnya harus dijalankan ulang?"
- **Alasan Khusus:** Perlu tahu apa yang masih kurang sebelum model bisa dijalankan di laptop sendiri.
- **Output Model:** Training tidak perlu diulang karena adapter LoRA ada di `adapter/`. File GGUF tidak ada di repo, jadi harus dibuat ulang atau diminta dari anggota yang sudah membuatnya.

### 2. TAHAP PEMASANGAN MODEL DAN DEMO
- **Prompt:**
  > "Model Sunda sudah saya unduh ke folder Downloads dan boleh dipindahkan. Tolong siapkan juga agar aplikasi Streamlit berjalan di laptop saya."
- **Alasan Khusus:** Memakai GGUF Q4_K_M yang sudah diunggah Anggota 2 agar tidak perlu ekspor ulang.
- **Output Model:** Claude memindahkan `llama-basa-q4_k_m.gguf`, membuat model `llama-basa` dan `llama-basa-dasar` di Ollama, lalu menjalankan Streamlit di `localhost:8501` dan mengujinya dalam mode perbandingan.

### 3. TAHAP PENANGANAN EROR / DEBUGGING

**Eror A: perintah PowerShell diketik di Command Prompt**
- **Pesan Eror:**
  ```
  The filename, directory name, or volume label syntax is incorrect.
  ```
- **Prompt Perbaikan ke LLM:**
  > "Perintah tersebut gagal dijalankan. Tolong periksa penyebabnya."
- **Analisis & Solusi:** Sintaks `$env:OLLAMA_URL=...` hanya berlaku di PowerShell. `OLLAMA_URL=http://localhost:11434` sudah disimpan sebagai environment variable Windows, jadi cukup `streamlit run app.py` di terminal baru.

**Eror B: Ollama tidak berjalan**
- **Pesan Eror:**
  ```
  Tidak bisa menghubungi Ollama di http://localhost:11434. Pastikan Ollama sudah berjalan. (<urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>)
  ```
- **Prompt Perbaikan ke LLM:** pesan eror di atas ditempel langsung.
- **Analisis & Solusi:** Proses Ollama mati. Setelah dinyalakan lagi, `llama-basa` menjawab. Pelajaran: cek Ollama dulu sebelum menjalankan demo.

### 4. TAHAP OPTIMASI (Tampilan demo)
- **Prompt:**
  > "Tampilan antarmukanya membingungkan. Tolong sederhanakan menggunakan Astryx dan library yang pernah kita pakai."
- **Perubahan yang dilakukan (oleh Claude pada `app.py`):** pengaturan dipindah ke sidebar, contoh prompt jadi chip yang hanya muncul saat percakapan kosong, riwayat tetap tampil, label model menjadi "Llama 3.2 asli" dan "Llama Basa", info kecepatan dipersingkat. Astryx tidak dipakai karena library React dan tidak bisa dipasang di Streamlit.
- **Hasil sebelum vs sesudah:** tampilan lebih ringkas; cara memanggil model, system prompt, dan parameter tidak berubah.

### 5. PEMAHAMAN HASIL PERBANDINGAN
- **Prompt:**
  > "Apakah mode perbandingan ini menjalankan dua model secara bersamaan?"

  > "Mengapa Llama 3.2 asli sudah bisa berbahasa Sunda? Apakah model tersebut sudah dimodifikasi sebelumnya?"
- **Output Model:** Kedua model dipanggil bergantian, bukan bersamaan. `llama-basa-dasar` adalah Llama 3.2 3B Instruct tanpa fine-tuning; yang berbeda hanya template chat tanpa baris tanggal.

---

**Commit terkait:** `1bb0460` (Rework Streamlit demo for local deployment)
