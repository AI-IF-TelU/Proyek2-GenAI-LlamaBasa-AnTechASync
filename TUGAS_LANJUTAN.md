# Serah terima: yang perlu dilanjutkan anggota lain

Kondisi per 14/12/2026.

## Sudah selesai
- Dataset dibersihkan dan dibagi (7.596 contoh).
- Fine-tuning Llama 3.2 3B (val loss 3,64 -> 1,28). Adapter ada di folder `adapter/`.
- Model `llama-basa` dan `llama-basa-dasar` sudah dibuat di Ollama 0.12.11 pada laptop ketua.
  Dua pertanyaan uji ke `llama-basa` dijawab benar.

## Belum selesai
| Tugas | Penanggung jawab | Cara |
|---|---|---|
| Uji demo `app.py` dan ambil screenshot | Anggota 3 | `streamlit run app.py` |
| Jalankan 50 soal uji | Anggota 4 | lihat README, Langkah 5 |
| Penilaian buta skala 1-5 oleh 2 penilai | 2 anggota | isi `results/eval/penilaian_buta.csv` |
| Masukkan hasil evaluasi ke README | Anggota 4 | salin angka dan grafik dari `results/eval/` |
| Slide PPTX | Anggota 4 | - |
| Log masing-masing | semua | salin `logs/TEMPLATE_LOG.md`, isi sesuai yang benar-benar dikerjakan |
| Cek bahasa Sunda oleh penutur asli (jika sempat) | semua | `data/validasi/` |

## Menyiapkan model di laptop lain
1. Ikuti bagian Instalasi di README (unduh model dasar, lalu jalankan `00_pecah_shard.py`).
2. Buat folder `%USERPROFILE%\llama-basa-models\outputs\llama-basa-3b\adapter`, lalu salin isi folder `adapter/` ke sana.
3. Ekstrak Ollama 0.12.11 portable seperti di Langkah 4, jalankan `scripts/mulai_ollama.ps1`,
   lalu `python scripts/03_ekspor_ollama.py`.
4. Siapkan ruang disk sekitar 40 GB. Tutup OneDrive saat membuat model: di laptop ketua, OneDrive
   memakai lebih dari 10 GB memori sehingga pembuatan model gagal.

Training tidak perlu diulang.

## Peringatan
Di laptop ketua (GTX 1660 Ti, RAM 8 GB), laptop **mati mendadak dua kali** saat menjalankan 50 soal uji
dengan GPU. Penyebabnya belum dipastikan (diduga panas atau daya). Pakai laptop yang pendinginannya baik,
colokkan charger, dan bila perlu kerjakan bertahap.
