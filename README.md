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
| 1 (Ketua) | Mazmur Bryan Dimu Heo | Data Engineer & Prep Specialist |
| 2 | Muhammad Ahsan Raziq Sulthany | ML / Fine-Tuning Engineer |
| 3 | Zaidan Daffa Abdillah | Deployment & Integration |
| 4 | Muhammad Mulnawarman | Technical Writer & QA |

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
| Deployment | GGUF Q4_K_M + Ollama |

---

## Struktur Repo

```
llama-basa/
├── scripts/
│   └── 01_siapkan_dataset.py      # Langkah 1: unduh, bersihkan, split, EDA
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

## Langkah 2–6 (menyusul)
2. Baseline & smoke test: menyimpan jawaban model sebelum di-fine-tune dan memilih 3B atau 1B
3. Fine-tuning QLoRA
4. Export GGUF & deployment Ollama
5. Evaluasi baseline vs tuned
6. Demo
