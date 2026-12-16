# Status proyek

Kondisi per 16/12/2026.

## Sudah selesai
- Dataset dibersihkan dan dibagi (7.596 contoh).
- Fine-tuning Llama 3.2 3B (val loss 3,64 -> 1,28). Adapter ada di folder `adapter/`.
- Deployment `llama-basa` dan `llama-basa-dasar` di Ollama 0.12.11.
- Demo Streamlit (`app.py`), screenshot ada di `results/demo/`.
- Evaluasi 50 soal dan penilaian buta skala 1-5 oleh 1 penilai, hasil ada di `results/eval/` dan README.

## Keterbatasan yang tersisa
- Penilaian manual baru dilakukan oleh 1 penilai.
- Data loma/lemes tambahan belum dicek oleh penutur asli Sunda.

## Menyiapkan model di laptop lain
1. Ikuti bagian Instalasi di README (unduh model dasar, lalu jalankan `00_pecah_shard.py`).
2. Buat folder `%USERPROFILE%\llama-basa-models\outputs\llama-basa-3b\adapter`, lalu salin isi folder `adapter/` ke sana.
3. Ekstrak Ollama 0.12.11 portable seperti di Langkah 4, jalankan `scripts/mulai_ollama.ps1`,
   lalu `python scripts/03_ekspor_ollama.py`.
4. Siapkan ruang disk sekitar 40 GB. Tutup OneDrive saat membuat model bila memori terbatas.

Training tidak perlu diulang.

## Peringatan
Di laptop ketua (GTX 1660 Ti, RAM 8 GB), laptop **mati mendadak dua kali** saat menjalankan 50 soal uji
dengan GPU. Penyebabnya belum dipastikan (diduga panas atau daya). Evaluasi kemudian dijalankan di laptop
anggota 2 dengan CPU.
