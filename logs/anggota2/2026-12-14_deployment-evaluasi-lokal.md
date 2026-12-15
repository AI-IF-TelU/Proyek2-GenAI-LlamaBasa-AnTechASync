# LOG INTERAKSI LLM - KELOMPOK An Tech A Sync

- **Tanggal Sesi:** 14–15/12/2026
- **Anggota:** Muhammad Ahsan Raziq Sulthany - Anggota 2 (ML / Fine-Tuning Engineer)
- **Target Modul:** Setup lokal model (`00_pecah_shard.py`, `03_ekspor_ollama.py`), evaluasi 50 soal (`04_jalankan_soal_uji.py`, `05_nilai_evaluasi.py`), dan demo Streamlit (`app.py`)
- **LLM yang dipakai:** Gemini (Antigravity)
- **Tautan Sesi Chat:** Sesi Antigravity lokal (14–15/12/2026)

---

## KRONOLOGI PROMPT & RESPONS

### 1. TAHAP INISIASI (Meminta Panduan & Pengecekan Environment)
- **Prompt Kelompok:**
  > "Periksa status proyek saat ini, cek library Python global yang sudah terpasang beserta dukungan CUDA, lalu berikan langkah berurutan untuk setup lokal hingga evaluasi dan demo."
- **Alasan Khusus:** Melanjutkan serah terima dari `TUGAS_LANJUTAN.md` di laptop anggota 2 (NVIDIA GeForce RTX 3050 6GB, Python 3.14.8 global) tanpa mengulang fine-tuning yang sudah selesai.
- **Output Model:**
  - Memverifikasi library global (`torch 2.14.1+cu126`, `transformers`, `peft`, `bitsandbytes`, `accelerate`, `safetensors`, `matplotlib`, `streamlit`, `jinja2`, `datasets`, `pandas`, `pyarrow`, `scipy`) sudah terpasang dan `CUDA: True`.
  - Memberikan langkah berurutan untuk memecah shard `base-3b`, menyalin `adapter/`, mengunduh & mengekstrak Ollama 0.12.11 portable, menjalankan `scripts/mulai_ollama.ps1`, mengekspor model ke Ollama (`llama-basa` & `llama-basa-dasar`), menjalankan 50 soal uji, dan menjalankan demo `app.py`.

### 2. TAHAP PENANGANAN EROR / DEBUGGING

#### Error 1 — `PermissionError` pada folder `.cache` saat sharding
- **Pesan Eror dari Konsol:**
  ```
  PermissionError: [Errno 13] Permission denied: 'C:\\Users\\Ahsan/llama-basa-models/base-3b\\.cache'
  ```
- **Prompt Perbaikan ke LLM:**
  > "Terjadi `PermissionError` pada folder `.cache` saat menjalankan `scripts/00_pecah_shard.py`. Bagaimana cara memperbaikinya?"
- **Analisis & Solusi Kelompok:** Folder `base-3b` hasil unduhan Hugging Face memiliki subdirektori `.cache`, sehingga `shutil.copy` gagal saat mencoba menyalin direktori sebagai file. Ditambahkan filter `os.path.isfile(p)` pada `scripts/00_pecah_shard.py` dan `f.is_file()` pada `scripts/03_ekspor_ollama.py` agar direktori dilewati.

#### Error 2 — Ruang disk penuh saat ekspor Ollama
- **Pesan Eror dari Konsol:**
  ```
  level=ERROR source=create.go:305 msg="error converting from safetensors" error="write C:\\Users\\Ahsan\\llama-basa-models\\ollama-models\\ollama-safetensors2624821809\\model-00005-of-00015.safetensors: There is not enough space on the disk."
  ```
- **Prompt Perbaikan ke LLM:**
  > "Ruang disk sudah dibersihkan setelah error `not enough space on the disk` pada `scripts/03_ekspor_ollama.py`. Apakah ada file sementara yang tertinggal, dan bagaimana cara melanjutkan ekspornya?"
- **Analisis & Solusi Kelompok:** Ollama otomatis membersihkan folder sementara `ollama-safetensors*` saat gagal, dan folder `llama-basa-3b-merged` (24 file) sudah selesai dibuat. Ekspor dilanjutkan tanpa mengulang merge menggunakan `python scripts/03_ekspor_ollama.py --tanpa_merge`.

#### Error 3 — Perintah `streamlit` tidak dikenali di PowerShell
- **Pesan Eror dari Konsol:**
  ```
  streamlit : The term 'streamlit' is not recognized as the name of a cmdlet, function, script file, or operable program.
  ```
- **Prompt Perbaikan ke LLM:**
  > "Perintah `streamlit run app.py` tidak dikenali di PowerShell (`CommandNotFoundException`). Bagaimana cara menjalankannya?"
- **Analisis & Solusi Kelompok:** Folder `Scripts` Python 3.14 belum masuk ke `PATH`. Solusinya menjalankan Streamlit lewat modul Python: `& "C:\Users\Ahsan\AppData\Local\Programs\Python\Python314\python.exe" -m streamlit run app.py`.

### 3. TAHAP VERIFIKASI & PERSIAPAN DEPLOY / PUSH
- **Prompt:**
  > "Bagaimana cara agar demo Streamlit dapat diakses oleh orang lain, dan file mana saja yang perlu serta tidak perlu disertakan saat push ke repositori ketua?"
- **Perubahan & Hasil yang Dicapai:**
  - Menjalankan 50 soal uji untuk `llama-basa-dasar` (`baseline`) dan `llama-basa` (`tuned`) serta menghasilkan skor & grafik evaluasi otomatis (`results/eval/perbandingan_otomatis.png`).
  - Memastikan file yang bersifat sementara/lokal tidak ikut di-push ke repositori ketua (hanya menyertakan perbaikan skrip `00_pecah_shard.py` & `03_ekspor_ollama.py` serta hasil evaluasi otomatis 50 soal).
  - Menyiapkan cara berbagi akses demo Streamlit melalui jaringan lokal (`--server.address 0.0.0.0`) dan Cloudflare Tunnel (`cloudflared`).

---

**Commit terkait:**
- [`ce03a7c`](https://github.com/ahsan2607/Proyek2-GenAI-LlamaBasa-AnTechASync/commit/ce03a7c) — Evaluasi hasil pelatihan
- [`f4fd469`](https://github.com/ahsan2607/Proyek2-GenAI-LlamaBasa-AnTechASync/commit/f4fd469) — Hasil smoke test
