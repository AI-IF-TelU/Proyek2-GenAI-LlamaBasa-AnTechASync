# Petunjuk untuk Penutur Sunda

Ada dua file yang perlu diisi. Keduanya bisa dibuka di Excel atau Google Sheets. Setelah selesai, simpan kembali sebagai **CSV (UTF-8)** dengan nama file yang sama.

## 1. `validasi_loma_lemes.csv`: cek 100 contoh

Sebanyak 70 baris berasal dari pembalikan otomatis lemes → loma. Data ini belum pernah dicek manusia. Sisanya 30 baris contoh loma → lemes dari dataset asli.

Isi kolom **status** untuk setiap baris:

| status | Artinya | Yang dilakukan |
|---|---|---|
| `OK` | Output sudah benar dan alami | Tidak ada |
| `REVISI` | Output salah atau kurang tepat | Tulis versi yang benar di kolom `koreksi_output` |
| `BUANG` | Contohnya rusak atau tidak masuk akal | Tidak ada, baris akan dihapus dari dataset |

Contoh: input *Maparin*, output *masihan*. Status `REVISI`, koreksi_output *méré*, karena *masihan* masih termasuk bahasa halus, bukan loma.

## 2. `tambahan_pasangan_loma_lemes.csv`: tulis pasangan baru

Tulis kalimat sehari-hari dalam dua versi, satu baris per pasangan:

| loma | lemes | konteks_lemes | ditulis_oleh | catatan |
|---|---|---|---|---|
| (ke teman) | (ke orang yang dihormati) | contoh: dosen, kolot, atasan | nama | opsional |

Targetnya **minimal 100 pasangan**. Pilih topik yang beragam: kampus, rumah, jalan, makan, kesehatan, minta tolong, dan menolak dengan sopan.

Setiap pasangan otomatis menjadi 2 contoh latihan, yaitu loma → lemes dan lemes → loma. Setelah file diisi, jalankan ulang:

```
python scripts/01_siapkan_dataset.py
```

Catatan: kalimat dari dokumen konsep, *"Engké rék indit ka mana?"* → *"Punten, Pa. Engké badé angkat ka mana?"*, juga perlu dicek dan boleh dimasukkan ke file ini.
