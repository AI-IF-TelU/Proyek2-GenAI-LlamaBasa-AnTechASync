# Llama Basa: Fine-Tuning Llama 3.2 untuk Basa Sunda Loma & Lemes

**Proyek 2 Generative AI (CAK4KBB3 2026-1): Fine-Tuning & Deployment Local LLM**
Kelompok **An Tech A Sync**

> LLM umum sering tidak konsisten saat berbahasa Sunda. Jawabannya terdengar seperti terjemahan kaku dan sering salah memilih tingkat bahasa. Llama Basa adalah Llama 3.2 yang di-fine-tune dengan QLoRA supaya bisa membedakan **loma** (akrab, ke teman) dan **lemes** (sopan, ke orang yang dihormati), lalu dijalankan **lokal** di laptop dengan Ollama.

| Ke teman (loma) | Ke dosen (lemes) |
|---|---|
| Engké rék indit ka mana? | Punten, Pa. Engké badé angkat ka mana? |

*(Contoh dari dokumen konsep, masih menunggu validasi penutur Sunda.)*

---

## Tim

| Anggota | Nama | Peran |
|---|---|---|
| 1 (Ketua) | Mazmur Bryan Dimu Heo | Data Engineer & Prep Specialist, Fine-Tuning, Deployment |
| 2 | Muhammad Ahsan Raziq Sulthany | ML / Fine-Tuning Engineer |
| 3 | Zaidan Daffa Abdillah | Deployment & Integration |
| 4 | Muhammad Mulnawarman | Technical Writer & QA |

Laporan lengkap kelompok (PDF): [laporan/Laporan_AnTechASync.pdf](laporan/Laporan_AnTechASync.pdf)

Slide presentasi (PDF): [slides/Slide_AnTechASync.pdf](slides/Slide_AnTechASync.pdf)

Demo publik (Google Colab): [deploy/Demo_Colab.ipynb](https://colab.research.google.com/github/AI-IF-TelU/Proyek2-GenAI-LlamaBasa-AnTechASync/blob/main/deploy/Demo_Colab.ipynb), cara pakai di [Deployment publik](#deployment-publik)

---

## Gambaran Alur

```mermaid
flowchart LR
    A[Dataset HF<br/>alpaca-sundanese-7k-cleaned] --> B[Pembersihan +<br/>data loma tambahan]
    B --> C[Fine-tuning QLoRA 4-bit<br/>Llama 3.2 Instruct]
    C --> D[Merge adapter +<br/>konversi GGUF Q4_K_M]
    D --> E[Ollama di laptop<br/>CLI / UI]
    E --> F[Evaluasi<br/>baseline vs tuned]
```

| Komponen | Pilihan |
|---|---|
| Model dasar | Llama 3.2 3B Instruct (cadangan: 1B jika VRAM tidak cukup) |
| Teknik | SFT dengan QLoRA 4-bit |
| Hardware | Laptop: NVIDIA GTX 1660 Ti 6GB, RAM 8GB, Windows 11 |
| Library | transformers, peft, bitsandbytes (PyTorch 2.14 + CUDA 12.6) |
| Deployment | GGUF Q4_K_M + Ollama 0.12.11 portable |

---

## Struktur Repo

```
llama-basa/
├── scripts/
│   ├── 00_pecah_shard.py          # memecah bobot model agar muat di RAM kecil
│   ├── 01_siapkan_dataset.py      # Langkah 1: unduh, bersihkan, split, EDA
│   ├── 02_finetune.py             # Langkah 2–3: smoke test dan training QLoRA
│   ├── 03_ekspor_ollama.py        # Langkah 4: gabung adapter, buat model Ollama
│   ├── 04_jalankan_soal_uji.py    # Langkah 5: jalankan 50 soal uji
│   ├── 05_nilai_evaluasi.py       # Langkah 5: skor otomatis dan lembar penilaian buta
│   └── mulai_ollama.ps1           # menyalakan server Ollama untuk proyek ini
├── laporan/                        # laporan lengkap (PDF)
├── slides/                         # slide presentasi (PDF)
├── app.py                          # Langkah 6: demo chat (Streamlit)
├── notebooks/Llama_Basa.ipynb      # semua langkah dalam satu notebook
├── deploy/                         # Modelfile Ollama + notebook demo publik (Colab)
├── adapter/                        # adapter LoRA hasil training
├── TUGAS_LANJUTAN.md               # serah terima pekerjaan
├── data/
│   ├── processed/                  # train/val/test.jsonl (format chat) + statistik.json
│   └── validasi/                   # file untuk dicek/diisi penutur Sunda
├── results/                        # grafik EDA, loss, evaluasi
└── logs/                           # log interaksi LLM (vibe coding) per anggota
```

---

## Langkah 1: Persiapan Dataset

**Penanggung jawab:** Anggota 1 (Data Engineer)

### 1.1 Memilih sumber data
Kami membandingkan dua dataset Alpaca bahasa Sunda di Hugging Face:

| | `alpaca-sundanese-10k` | **`alpaca-sundanese-7k-cleaned`** (dipakai) |
|---|---|---|
| Jumlah baris | 10.501 | 7.879 |
| Mengandung emoji | 405 | 0 |
| Campur bahasa Indonesia | 2.983 | 66 |
| Contoh loma → lemes | hampir tidak ada | ±2.400 |
| Lisensi | tidak dicantumkan | tidak dicantumkan |

Dataset 7k dipilih karena bahasanya jauh lebih bersih dan sudah memuat contoh perubahan tingkat bahasa. **Keterbatasan:** kedua dataset tidak mencantumkan lisensi, sehingga dataset hanya kami pakai untuk keperluan akademik.

### 1.2 Menjalankan
```bash
pip install -r requirements-data.txt
python scripts/01_siapkan_dataset.py
```
Skrip mengunduh dataset pada revisi `f859a159…` yang dikunci, sehingga hasilnya selalu sama ketika dijalankan ulang.

### 1.3 Apa yang dilakukan skrip

| Tahap | Hasil |
|---|---|
| Data mentah | 7.879 baris |
| Perbaiki baris yang **kolomnya tergeser** (instruksi berisi nomor urut, input dan jawaban menempel) | 528 baris diperbaiki |
| Bersihkan format: kutip pembungkus `'...'`, `<br>`, tag HTML, `**tebal**`, `\n` yang tertulis sebagai teks | — |
| Buang output yang sama dengan input | −72 |
| Buang output yang tercampur bahasa Indonesia | −21 |
| Buang output kosong | −1 |
| Buang duplikat persis | −724 |
| Batasi maksimal 3 jawaban per pertanyaan | −5 |
| **Data asli bersih** | **7.056** |
| Tambah data **lemes → loma** dengan membalik pasangan loma → lemes yang pendek | +266 |
| Buang hasil validasi sampel | −2 |
| Tambah 138 pasangan loma/lemes baru, masing-masing dua arah | +276 |
| **Total** | **7.596** |

**Kenapa ada data balikan?** Dataset asli hanya berisi arah loma → lemes. Tanpa contoh sebaliknya, model tidak pernah belajar menjawab dalam bahasa loma.

### 1.4 Pembagian data
Data dibagi 80/10/10 **per grup kalimat**, menggunakan hash dari kalimat inti. Akibatnya:
- kalimat yang sama, termasuk versi balikannya, tidak bisa muncul di train dan test sekaligus;
- menambah atau menghapus data tidak memindahkan kalimat lain ke split yang berbeda.

| Split | Jumlah |
|---|---|
| train | 6.081 |
| val | 764 |
| test | 751 |

![Kategori](results/eda_kategori.png)
![Panjang teks](results/eda_panjang_teks.png)

Median panjang prompt adalah 11 kata dan median panjang jawaban 15 kata, dengan jawaban terpanjang 132 kata. Karena itu `max_seq_length` 1024 lebih dari cukup.

### 1.5 Format data (chat)
Setiap baris `data/processed/*.jsonl`:
```json
{"messages": [
  {"role": "system", "content": "Anjeun téh asistén basa Sunda. ..."},
  {"role": "user", "content": "Robah pananya loma ieu jadi lemes\n\nManeh geus dahar?"},
  {"role": "assistant", "content": "Anjeun parantos neda?"}
], "meta": {"id": "...", "sumber": "alpaca7k", "kategori": "loma -> lemes"}}
```
Saat training dipakai template chat Llama 3 **tanpa baris tanggal** (`format_prompt` di `scripts/02_finetune.py`), karena template bawaan menyisipkan tanggal hari itu sehingga data latih berbeda dengan saat model dipakai. System prompt yang sama dipakai juga untuk baseline dan model hasil tuning, supaya perbandingannya adil.

### 1.6 Validasi data loma/lemes

> **Catatan:** pada versi ini, validasi 100 sampel dan 138 pasangan baru dikerjakan oleh LLM (Claude) menggantikan penutur Sunda, atas arahan ketua. Kualitas bahasanya belum dikonfirmasi penutur asli, dan ini menjadi keterbatasan dataset.

Lihat [data/validasi/PETUNJUK_PENUTUR_SUNDA.md](data/validasi/PETUNJUK_PENUTUR_SUNDA.md). Penutur Sunda di kelompok dapat:
1. mengecek 100 contoh dengan status OK / REVISI / BUANG;
2. menulis pasangan loma/lemes baru.

Skrip otomatis menerapkan kedua hasil itu saat dijalankan ulang.

---

## Instalasi

Butuh Python 3.11 ke atas, GPU NVIDIA 6 GB, ruang disk sekitar 30 GB, dan PowerShell.

```powershell
python -m venv .venv --system-site-packages
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install transformers peft bitsandbytes accelerate safetensors matplotlib streamlit "jinja2>=3.1.6"
pip install -r requirements-data.txt
```

Cek GPU terbaca (harus mencetak `True`):
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

**Model dasar.** Kami memakai `unsloth/Llama-3.2-3B-Instruct` (salinan Llama 3.2 Instruct yang bisa diunduh tanpa token). Berkasnya disimpan di `%USERPROFILE%\llama-basa-models\base-3b`, **di luar** folder proyek agar tidak ikut tersinkron OneDrive. Setelah terunduh, pecah menjadi potongan kecil:
```powershell
python scripts/00_pecah_shard.py
```

---

## Langkah 2: Smoke test dan baseline

**Penanggung jawab:** Anggota 2 (ML Engineer)

Sebelum training berjam-jam, jalankan 20 langkah untuk memastikan model muat di VRAM dan loss turun:
```powershell
python scripts/02_finetune.py --model 3b --max_steps 20 --nama smoke_3b
```

| Hasil smoke test (3B) | Nilai |
|---|---|
| VRAM puncak | 4,61 GB dari 6 GB |
| Val loss | 3,73 → 2,85 |
| Lama 20 langkah | ±16 menit |

Model 3B muat, jadi cadangan 1B tidak dipakai.

**Baseline** adalah model yang sama tanpa adapter. Sebelum fine-tuning, jawabannya sering hanya mengulang pertanyaan atau tidak bermakna.

---

## Langkah 3: Fine-tuning QLoRA

**Penanggung jawab:** Anggota 2

```powershell
python scripts/02_finetune.py --model 3b --epochs 1 --nama llama-basa-3b --ulang_loma 3 --val_max 100
```

**Cara kerjanya.** Bobot model dasar dikuantisasi 4-bit (NF4) dan dibekukan. Yang dilatih hanya adapter LoRA kecil yang ditempel pada lapisan attention dan MLP. Loss hanya dihitung pada jawaban asisten.

| Parameter | Nilai |
|---|---|
| LoRA rank / alpha / dropout | 16 / 32 / 0 |
| Parameter dilatih | 24,3 juta dari 3,24 miliar (0,75%) |
| Learning rate | 2e-4, turun linear, warmup 10 langkah |
| Batch | 2 × akumulasi gradien 4 |
| Panjang maksimum | 1024 token |
| Optimizer | AdamW 8-bit (paged) |
| Data latih | 6.723 (data loma diulang 3× karena jumlahnya sedikit) |
| Epoch / langkah | 1 / 841 |
| Lama | ±5,5 jam (GTX 1660 Ti, termasuk dua kali lanjut dari checkpoint) |
| VRAM puncak | 4,93 GB |

### Hasil

| | Sebelum | Sesudah |
|---|---|---|
| Val loss | 3,64 | **1,28** |
| Perplexity | 38,0 | **3,6** |

![Kurva loss](results/llama-basa-3b/loss_curve.png)

Val loss turun halus: 1,98 (langkah 100), 1,60 (300), 1,42 (500), 1,29 (800). Tidak ada tanda overfitting. Penurunan yang sudah sangat landai di akhir menunjukkan 1 epoch cukup. Val loss dihitung pada 100 contoh validasi agar training tidak terlalu lama.

### Analisis contoh jawaban
Semua contoh ada di [contoh_jawaban.jsonl](results/llama-basa-3b/contoh_jawaban.jsonl).

| Prompt (inti) | Sebelum | Sesudah | Catatan |
|---|---|---|---|
| Lemeskeun "Kuring teu boga waktu." | mengulang pertanyaan | Hapunten, abdi teu kagungan waktos. | benar |
| Lomakeun "Abdi émut kénéh." | mengulang instruksi | Kuring émut kénéh. | berubah ke loma, "émut" masih lemes |
| Lomakeun "Abdi henteu hoyong ngarépotkeun batur." | kacau | Kuring embung ngarépotkeun batur. | benar |
| Lemeskeun "Leungeunna kotor ku taneuh." | "Leungeun kotor." | menambah kalimat yang tidak bermakna | salah |
| Talatah ka dosen: nyusul bimbingan énjing | mengulang | sopan, tetapi maksudnya berubah jadi minta bimbingan | kurang tepat |
| Naon ari gunung? | kacau | definisi berputar dan keliru | halusinasi |

**Kesimpulan:** perubahan tingkat bahasa untuk kalimat pendek membaik jauh. Kalimat situasi bebas dan pertanyaan pengetahuan masih sering meleset, karena data latihnya didominasi contoh pendek.

---

## Langkah 4: Deployment ke Ollama

**Penanggung jawab:** Anggota 3 (Deployment)

Ollama 0.40 di Windows kami tidak bisa mengimpor hasil training (lihat tabel masalah), sehingga dipakai **Ollama 0.12.11 portable**. Unduh `ollama-windows-amd64.zip` dari [halaman rilis resmi](https://github.com/ollama/ollama/releases/tag/v0.12.11), lalu ekstrak ke `%USERPROFILE%\llama-basa-models\ollama-0.12.11`.

Terminal pertama (biarkan terbuka):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/mulai_ollama.ps1
```
Terminal kedua:
```powershell
python scripts/03_ekspor_ollama.py
```

Skrip ini:
1. menggabungkan adapter ke bobot dasar (`W = W + alpha/rank · B·A`) satu tensor per waktu, sehingga muat di RAM 8 GB;
2. membuat `llama-basa` (hasil training) dan `llama-basa-dasar` (tanpa training), keduanya GGUF **Q4_K_M** dengan template dan parameter yang sama.

### Deployment publik

Model utama berjalan lokal di Ollama. Supaya bisa dicoba siapa saja tanpa memasang apa pun, tersedia notebook Google Colab:

[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AI-IF-TelU/Proyek2-GenAI-LlamaBasa-AnTechASync/blob/main/deploy/Demo_Colab.ipynb)

1. Buka tautan di atas dan masuk dengan akun Google.
2. Pilih **Runtime > Change runtime type > T4 GPU**, lalu **Runtime > Run all**.
3. Buka tautan `https://....gradio.live` yang muncul di sel terakhir.

Notebook mengunduh model dasar dan memasang `adapter/` dari repo ini, lalu menampilkan jawaban Llama 3.2 asli dan Llama Basa berdampingan. Tautan `gradio.live` hanya aktif selama notebook berjalan. Notebook memakai kuantisasi NF4 4-bit, bukan GGUF Q4_K_M, jadi jawabannya bisa sedikit berbeda dari versi Ollama yang dipakai di evaluasi.

Sudah diuji pada 28/12/2026 di Colab gratis (T4). Notebook siap dalam sekitar 6 menit setelah GPU tersambung, dan tautannya bisa dibuka dari browser tanpa login:

![Demo publik di Colab](results/demo/demo-4-publik.png)

Tautan `trycloudflare.com` di slide 9 hanya aktif saat presentasi. Untuk mencoba sekarang, pakai notebook di atas.

---

## Langkah 5: Evaluasi baseline vs tuned

**Penanggung jawab:** Anggota 4 (Writer & QA)

50 soal uji ([soal_uji_50.jsonl](data/eval/soal_uji_50.jsonl)) tidak muncul di data latih. Kedua model diuji dengan system prompt, template, kuantisasi, dan parameter yang sama (temperature 0, seed 42).

```powershell
python scripts/04_jalankan_soal_uji.py --model llama-basa-dasar --nama baseline
python scripts/04_jalankan_soal_uji.py --model llama-basa --nama tuned
python scripts/05_nilai_evaluasi.py --buat_lembar
```
Isi `results/eval/penilaian_buta.csv` (skala 1-5, 6 aspek; model disamarkan menjadi A/B), lalu:
```powershell
python scripts/05_nilai_evaluasi.py
```
Skor otomatis yang dihitung: ketepatan register, campur bahasa, chrF terhadap referensi, token/detik, dan memori.

### Hasil evaluasi

#### Metrik otomatis & kinerja ([ringkasan_evaluasi.json](results/eval/ringkasan_evaluasi.json))

| Metrik | Baseline (`llama-basa-dasar`) | Tuned (`llama-basa`) |
|---|---|---|
| Ketepatan register (total) | 12,5% | **85,0%** |
| Ketepatan register *lemes* | 0,0% | **95,8%** |
| Ketepatan register *loma* | 31,2% | **68,8%** |
| Campur bahasa (daftar kata ID/EN) | 4,31% | **0,0%** |
| chrF rata-rata vs referensi | 21,3 | **65,1** |
| Panjang jawaban rata-rata | 62,4 token | 37,2 token |
| Kecepatan inferensi | 9,27 token/detik | **9,92 token/detik** |
| Memori model | 2,09 GB | 2,09 GB |

*(Kecepatan inferensi di tabel ini diukur dengan model berjalan di CPU. Kecepatan di perangkat atau mode lain akan berbeda.)*

*(Catatan: `campur_bahasa_%` hanya mengecek daftar kata tertentu di `05_nilai_evaluasi.py`, sehingga campur kata di luar daftar tersebut dinilai lewat aspek manual `konsistensi_bahasa`.)*

![Perbandingan otomatis](results/eval/perbandingan_otomatis.png)

#### Penilaian buta manual skala 1–5 (1 penilai)

| Aspek | Baseline (`llama-basa-dasar`) | Tuned (`llama-basa`) |
|---|---|---|
| Ikut instruksi | 1,10 | **3,28** |
| Ketepatan makna | 1,10 | **2,90** |
| Konsistensi bahasa | 2,16 | **4,64** |
| Tata bahasa | 1,50 | **3,88** |
| Kealamian | 1,12 | **3,54** |
| Kesesuaian register | 1,18 | **3,80** |
| **Rata-rata** | **1,36** | **3,67** |

![Perbandingan manual](results/eval/perbandingan_manual.png)

---

## Langkah 6: Demo

> **Status:** sudah diuji secara lokal di Ollama 0.12.11. Versi yang bisa diakses publik ada di [Deployment publik](#deployment-publik).

```powershell
streamlit run app.py
```
Tampilan chat dengan mode perbandingan sebelum/sesudah berdampingan dan kecepatan token/detik. Versi terminal:
```powershell
$env:OLLAMA_HOST="127.0.0.1:11435"; & "$HOME\llama-basa-models\ollama-0.12.11\ollama.exe" run llama-basa
```

### Hasil demo

*(Screenshot diambil dari versi awal tampilan. Tampilan terbaru di `app.py` sudah dirapikan: pengaturan di sidebar dan riwayat percakapan tetap tampil. Cara memanggil model dan jawabannya sama.)*

Halaman awal:

![Halaman awal demo](results/demo/demo-1-awal.png)

Loma ke lemes (untuk dosen). Model dasar menjawab tidak bermakna, Llama Basa menjawab dalam bahasa lemes:

![Perbandingan loma ke lemes](results/demo/demo-2-lemes.png)

Lemes ke loma (untuk teman). Model dasar hanya mengulang kalimatnya, Llama Basa mengubahnya ke bahasa loma:

![Perbandingan lemes ke loma](results/demo/demo-3-loma.png)

---

## Masalah yang ditemui dan solusinya

| Masalah | Penyebab | Solusi |
|---|---|---|
| Python berhenti dengan kode `0xc0000374` | pyarrow versi global bentrok saat diimpor setelah torch | pasang pyarrow, pandas, scipy di dalam `.venv` |
| Instalasi Unsloth macet | — | ganti dengan transformers + peft + bitsandbytes |
| Error template jinja | jinja2 terlalu lama | `pip install "jinja2>=3.1.6"` |
| Error `triton` tidak ditemukan | kernel tambahan tidak tersedia di Windows | `use_kernels=False` |
| `os error 1455` (paging file kecil) | memuat shard 5 GB sekaligus | pecah bobot dengan `00_pecah_shard.py` |
| `WinError 1450` di tengah training | accelerate memindai modul `lomo_optim` tiap langkah | pemindaian dimatikan di `02_finetune.py` |
| CUDA out of memory sesekali | VRAM dipakai aplikasi lain | tutup aplikasi lain; training lanjut otomatis dari checkpoint |
| Training sangat lambat | laptop panas, GPU menurunkan kecepatan | beri pendingin, pakai mode daya High performance |
| 528 baris dataset rusak | kolom tergeser dan kutip tidak berpasangan | parser perbaikan di `01_siapkan_dataset.py` |
| Unduhan model sering putus | koneksi | lanjutkan per bagian, lalu cocokkan sha256 |
| `PermissionError` saat memecah atau menggabungkan bobot | folder `.cache` dari unduhan Hugging Face ikut disalin sebagai file | `00_pecah_shard.py` dan `03_ekspor_ollama.py` hanya menyalin file |
| `ollama pull` gagal (redirect IPv6) | jaringan sementara | ulangi beberapa saat kemudian |
| `unsupported --quantize q4_K_M`, `MLX runtime is not available`, `LoRA adapters are no longer supported` | Ollama 0.40 mengubah cara impor model | pakai Ollama 0.12.11 portable |

---

## Keterbatasan
- Penilaian buta manual pada 50 soal uji baru diisi oleh 1 penilai (belum divalidasi oleh 2 penilai dan penutur asli).
- Dataset sumber tidak mencantumkan lisensi, jadi hanya dipakai untuk keperluan akademik.
- Validasi loma/lemes dan 138 pasangan tambahan dikerjakan LLM, **belum dicek penutur asli**.
- Data latih didominasi kalimat pendek; jawaban panjang dan pengetahuan umum masih sering salah.
- Hanya 1 epoch dan satu konfigurasi, tanpa pencarian hyperparameter, karena keterbatasan waktu dan perangkat.
