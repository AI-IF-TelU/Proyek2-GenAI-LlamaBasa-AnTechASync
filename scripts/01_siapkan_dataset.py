"""
Langkah 1 - Persiapan dataset Llama Basa (Anggota 1, Data Engineer).

Sumber : rmdhirr/alpaca-sundanese-7k-cleaned (Hugging Face), dikunci ke satu revisi.
Output : data/processed/{train,val,test}.jsonl  (format chat "messages")
         data/processed/statistik.json           (ringkasan angka untuk laporan)
         data/validasi/validasi_loma_lemes.csv    (sampel untuk dicek penutur Sunda)
         results/eda_*.png                        (grafik analisis data)

Alur:
  1. Unduh data mentah (sekali, disimpan di data/raw/).
  2. Bersihkan: tanda kutip pembungkus, <br>, penanda tebal **, spasi.
  3. Buang baris rusak: output kosong, output == input, campur bahasa Indonesia.
  4. Buang duplikat persis, batasi maksimal 3 jawaban per (instruksi, input).
  5. Tambah data loma: pasangan loma -> lemes dibalik menjadi lemes -> loma.
  6. Bagi 80/10/10 per kelompok kalimat, supaya kalimat yang sama
     tidak muncul di train dan test sekaligus.
  7. Simpan dalam format chat (system / user / assistant).

Jalankan:  python scripts/01_siapkan_dataset.py
"""

import collections
import csv
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------
SEED = 42
DATASET_ID = "rmdhirr/alpaca-sundanese-7k-cleaned"
REVISI = "f859a15930c2f3521e2c785e8555108d91e7ef1d"  # dikunci agar bisa direplikasi
URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISI}/data.jsonl"

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "alpaca-sundanese-7k-cleaned.jsonl"
OUT = ROOT / "data" / "processed"
VALIDASI = ROOT / "data" / "validasi"
RESULTS = ROOT / "results"

MAKS_JAWABAN_PER_KUNCI = 3
PORSI = {"train": 0.8, "val": 0.1, "test": 0.1}
JUMLAH_SAMPEL_VALIDASI = 100

# System prompt dipakai sama persis untuk training, baseline, dan model hasil tuning.
# (Perlu dicek penutur Sunda di kelompok.)
SYSTEM_PROMPT = (
    "Anjeun téh asistén basa Sunda. Jawab ku basa Sunda anu merenah: "
    "basa lemes ka jalma anu dihormat, basa loma ka babaturan, "
    "saluyu jeung paménta pamaké."
)

# Kata khas bahasa Indonesia yang tidak lazim dalam kalimat Sunda.
KATA_INDONESIA = re.compile(
    r"\b(adalah|yang|dengan|tidak|untuk|tentu|atau|semoga|karena|bisa|sudah|akan)\b",
    re.IGNORECASE,
)

# Template instruksi untuk data hasil pembalikan (lemes -> loma).
TEMPLATE_KE_LOMA = [
    "Robah kalimah lemes ieu jadi basa loma.",
    "Lomakeun kalimah ieu.",
    "Kumaha nyebutkeun kalimah ieu ku basa loma?",
    "Kuring rék ngobrol jeung babaturan. Robah kalimah ieu jadi basa loma.",
    "Ieu kalimah lemes. Kumaha basa lomana lamun ka babaturan sakelas?",
    "Gentoskeun kana basa loma (keur ka réréncangan).",
]


# --------------------------------------------------------------------------
# 1. Unduh
# --------------------------------------------------------------------------
def unduh_data():
    if RAW.exists():
        print(f"[unduh] memakai file yang sudah ada: {RAW.relative_to(ROOT)}")
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"[unduh] {URL}")
    urllib.request.urlretrieve(URL, RAW)


def baca_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(baris) for baris in f if baris.strip()]


# --------------------------------------------------------------------------
# 2. Pembersihan teks
# --------------------------------------------------------------------------
def buka_kutip(teks):
    """Hapus tanda kutip yang membungkus seluruh teks: '...' atau "..."."""
    teks = teks.strip()
    while len(teks) >= 2 and teks[0] == teks[-1] and teks[0] in "'\"":
        teks = teks[1:-1].strip()
    return teks


def bersihkan(teks):
    teks = teks.replace("\r\n", "\n").replace("\\n", "\n")  # ada "\n" tertulis sebagai teks
    teks = re.sub(r"<br\s*/?>", "\n", teks, flags=re.IGNORECASE)
    teks = re.sub(r"<li>", "\n- ", teks, flags=re.IGNORECASE)
    teks = re.sub(r"</?[a-z]+[^>]*>", "", teks, flags=re.IGNORECASE)  # sisa tag HTML
    teks = re.sub(r"\*{1,3}", "", teks)          # penanda tebal/miring markdown
    teks = re.sub(r"[ \t]+", " ", teks)
    teks = re.sub(r" *\n *", "\n", teks)
    teks = re.sub(r"\n{3,}", "\n\n", teks)
    return buka_kutip(teks)


KOLOM_MENEMPEL = re.compile(r'"\s*,\s*"')
KUTIP_SEBELUM_PENJELASAN = re.compile(r"^(['\"])(.+?)\1\s*((?:Pan|Pen)jelasan\s*:)", re.DOTALL)


def lepas_kutip_sisa(teks):
    """Buang tanda " yang tidak berpasangan di awal/akhir (sisa format CSV)."""
    teks = teks.strip()
    if teks.count('"') % 2 == 1:
        if teks.endswith('"'):
            teks = teks[:-1]
        elif teks.startswith('"'):
            teks = teks[1:]
    return teks.strip()


def perbaiki_baris_geser(r):
    """Sebagian baris sumber kolomnya tergeser:
    instruction = nomor urut ('"198."'), input = instruksi asli,
    output = 'input","jawaban'. Bila instruksi asli mengandung koma, ia terpotong:
    input = 'awal instruksi', output = 'sisa instruksi","input","jawaban'."""
    ins, inp, out = (str(r.get(k, "")) for k in ("instruction", "input", "output"))
    geser = False
    bagian = KOLOM_MENEMPEL.split(out)
    if re.fullmatch(r"\d+\s*\.?", ins.strip(" \"'")) and inp.strip():
        geser = True
        if len(bagian) >= 3:
            ins, inp, out = inp + "," + bagian[0], bagian[-2], bagian[-1]
        elif len(bagian) == 2:
            ins, inp, out = inp, bagian[0], bagian[1]
        else:
            ins, inp = inp, ""
    elif len(bagian) >= 2:
        geser = True
        inp = inp if inp.strip() else bagian[0]
        out = bagian[-1]
    ins, inp, out = (lepas_kutip_sisa(x) for x in (ins, inp, out))
    return {"instruction": ins, "input": inp, "output": out}, geser


def buka_kutip_penjelasan(teks):
    """'Jawaban.' Penjelasan: ...  ->  Jawaban.\nPenjelasan: ..."""
    return KUTIP_SEBELUM_PENJELASAN.sub(lambda m: f"{m.group(2).strip()}\n{m.group(3)}", teks)


def normal(teks):
    """Bentuk ringkas untuk membandingkan kalimat (huruf kecil, tanpa tanda baca)."""
    teks = teks.lower().replace("é", "e")
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", teks)).strip()


# --------------------------------------------------------------------------
# 5. Data loma: membalik pasangan loma -> lemes
# --------------------------------------------------------------------------
INSTRUKSI_KONVERSI = re.compile(
    r"^(pang ?)?lemeskeun|^robah\w*\b.*\blemes|^gentoskeun|jadi lemes|ka lemes|kana basa lemes"
    r"|^naon (basa|padanan|kecap)\b.*\blemes"
)


def is_konversi(ins):
    """Instruksi yang memang meminta mengubah kalimat/kata loma menjadi lemes."""
    ins = ins.lower()
    return bool(INSTRUKSI_KONVERSI.search(ins)) and "kumaha cara" not in ins


def bisa_dibalik(r):
    """Pasangan pendek loma -> lemes yang outputnya hanya kalimat hasil (tanpa penjelasan)."""
    if not r["input"] or not is_konversi(r["instruction"]):
        return False
    out = r["output"].lower()
    if any(k in out for k in ("jelasan", "katerangan", "conto", "harti", ":", "'", "\n")):
        return False
    if len(r["output"]) > 160:
        return False
    # Dari validasi sampel: pola kesalahan terbanyak adalah
    # (a) "loma" yang ternyata ringkasan (jauh lebih pendek dari kalimat lemesnya)
    #     r["input"] = sisi loma, r["output"] = sisi lemes
    if len(r["output"].split()) >= 4 and len(r["input"].split()) < 0.6 * len(r["output"].split()):
        return False
    # (b) "loma" yang masih memuat kata lemes
    if KATA_LEMES.search(r["input"]):
        return False
    return normal(r["input"]) != normal(r["output"])


# Kata lemes yang tidak boleh muncul di sisi loma (dipakai untuk menyaring data balikan)
KATA_LEMES = re.compile(
    r"\b(abdi|kedah|linggih|hanaang|badé|parantos|teu acan|nuju|sareng|kanggo|tiasa|hoyong|"
    r"anjeun|sim kuring|punten|hapunten|mangga|ngadangu\w*|nyandak|neda|tuang|kulem|saé|"
    r"rorompok|bumi|artos|seueur|sakedik|lami|énggal|uang)\b",
    re.IGNORECASE,
)


def buat_balikan(r, rng):
    return {
        "instruction": rng.choice(TEMPLATE_KE_LOMA),
        "input": r["output"],
        "output": r["input"],
    }


# --------------------------------------------------------------------------
# Kategori (untuk analisis data)
# --------------------------------------------------------------------------
def kategori(r):
    ins = r["instruction"].lower()
    if r["sumber"] == "balikan_lemes_ke_loma":
        return "lemes -> loma"
    if "lemes" in ins or is_konversi(ins):
        return "loma -> lemes"
    if "tarjamah" in ins:
        return "tarjamahan"
    if any(k in ins for k in ("hartos", "harti", "babasan", "paribasa")):
        return "harti / babasan"
    return "umum"


def split_dari_hash(grup):
    angka = int(hashlib.md5(f"{SEED}:{grup}".encode("utf-8")).hexdigest(), 16) % 1000 / 1000
    if angka < PORSI["train"]:
        return "train"
    return "val" if angka < PORSI["train"] + PORSI["val"] else "test"


def ke_chat(r):
    user = r["instruction"] if not r["input"] else f"{r['instruction']}\n\n{r['input']}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": r["output"]},
        ],
        "meta": {"id": r["id"], "sumber": r["sumber"], "kategori": r["kategori"]},
    }


# --------------------------------------------------------------------------
# Utama
# --------------------------------------------------------------------------
def main():
    rng = random.Random(SEED)
    unduh_data()
    mentah = baca_jsonl(RAW)
    stat = {"dataset": DATASET_ID, "revisi": REVISI, "seed": SEED, "baris_mentah": len(mentah)}

    # 2-3. Bersihkan dan buang baris rusak
    bersih, buang = [], collections.Counter()
    geser_total = 0
    for r in mentah:
        r, geser = perbaiki_baris_geser(r)
        geser_total += geser
        r = {k: bersihkan(r[k]) for k in ("instruction", "input", "output")}
        r["output"] = buka_kutip_penjelasan(r["output"])
        if not r["output"] or not r["instruction"]:
            buang["kosong"] += 1
        elif r["input"] and normal(r["input"]) == normal(r["output"]):
            buang["output_sama_dengan_input"] += 1
        elif len(KATA_INDONESIA.findall(r["output"])) >= 2:
            buang["campur_bahasa_indonesia"] += 1
        else:
            bersih.append(r)
    stat["dibuang"] = dict(buang)
    stat["baris_kolom_tergeser_diperbaiki"] = geser_total

    # 4. Duplikat
    unik, terlihat = [], set()
    for r in bersih:
        k = (r["instruction"], r["input"], r["output"])
        if k not in terlihat:
            terlihat.add(k)
            unik.append(r)
    stat["duplikat_persis_dibuang"] = len(bersih) - len(unik)

    per_kunci, final = collections.Counter(), []
    for r in unik:
        k = (normal(r["instruction"]), normal(r["input"]))
        per_kunci[k] += 1
        if per_kunci[k] <= MAKS_JAWABAN_PER_KUNCI:
            final.append(r)
    stat["dibuang_lebih_dari_3_jawaban"] = len(unik) - len(final)

    for i, r in enumerate(final):
        r["id"] = f"a7k-{i:05d}"
        r["sumber"] = "alpaca7k"
        # Kunci kelompok: kalimat inti (input jika ada, kalau tidak instruksinya)
        r["grup"] = normal(r["input"] or r["instruction"])

    # 5. Balikan lemes -> loma (satu per kalimat input agar tidak berulang)
    balikan, sudah = [], set()
    for r in final:
        if bisa_dibalik(r) and r["grup"] not in sudah:
            sudah.add(r["grup"])
            b = buat_balikan(r, rng)
            b.update(id=f"rev-{r['id']}", sumber="balikan_lemes_ke_loma", grup=r["grup"])
            balikan.append(b)
    stat["data_asli_bersih"] = len(final)
    stat["data_balikan_lemes_ke_loma"] = len(balikan)

    semua = final + balikan

    # 5b. Hasil kerja penutur Sunda (jika file sudah diisi)
    semua, stat["validasi_penutur"] = terapkan_validasi(semua)
    tambahan = baca_tambahan()
    semua += tambahan
    stat["data_tambahan_penutur"] = len(tambahan)

    for r in semua:
        r["kategori"] = r.get("kategori") or kategori(r)

    # 6. Split per grup, memakai hash agar stabil: menambah/menghapus data
    #    tidak memindahkan kalimat lain ke split yang berbeda.
    pecahan = collections.defaultdict(list)
    for r in semua:
        pecahan[split_dari_hash(r["grup"])].append(r)

    # 7. Simpan
    OUT.mkdir(parents=True, exist_ok=True)
    for nama, isi in pecahan.items():
        rng.shuffle(isi)
        with open(OUT / f"{nama}.jsonl", "w", encoding="utf-8") as f:
            for r in isi:
                f.write(json.dumps(ke_chat(r), ensure_ascii=False) + "\n")
    stat["split"] = {k: len(pecahan[k]) for k in ("train", "val", "test")}
    stat["kategori_per_split"] = {
        k: dict(collections.Counter(r["kategori"] for r in pecahan[k])) for k in ("train", "val", "test")
    }

    # Panjang teks (kata) untuk analisis
    pj_user = [len((r["instruction"] + " " + r["input"]).split()) for r in semua]
    pj_out = [len(r["output"].split()) for r in semua]
    stat["panjang_kata"] = {
        "user_median": sorted(pj_user)[len(pj_user) // 2],
        "user_maks": max(pj_user),
        "output_median": sorted(pj_out)[len(pj_out) // 2],
        "output_maks": max(pj_out),
    }
    with open(OUT / "statistik.json", "w", encoding="utf-8") as f:
        json.dump(stat, f, ensure_ascii=False, indent=2)

    tulis_sampel_validasi(rng, balikan, final)
    buat_grafik(semua, pecahan, pj_user, pj_out)
    print(json.dumps(stat, ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------
# Validasi dan tambahan dari penutur Sunda
# --------------------------------------------------------------------------
FILE_VALIDASI = VALIDASI / "validasi_loma_lemes.csv"
FILE_TAMBAHAN = VALIDASI / "tambahan_pasangan_loma_lemes.csv"
KOLOM_STATUS = "status (OK/REVISI/BUANG)"


def baca_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def terapkan_validasi(semua):
    """BUANG -> baris dihapus, REVISI -> output diganti koreksi_output."""
    hitung = collections.Counter()
    keputusan = {}
    for b in baca_csv(FILE_VALIDASI):
        status = (b.get(KOLOM_STATUS) or "").strip().upper()
        if status:
            kunci = (normal(b["input"] or b["instruksi"]), normal(b["output"]))
            keputusan[kunci] = (status, (b.get("koreksi_output") or "").strip())
    hasil = []
    for r in semua:
        kunci = (normal(r["input"] or r["instruction"]), normal(r["output"]))
        status, koreksi = keputusan.get(kunci, ("", ""))
        if status == "BUANG":
            hitung["BUANG"] += 1
            continue
        if status == "REVISI" and koreksi:
            r["output"] = koreksi
            hitung["REVISI"] += 1
        elif status == "OK":
            hitung["OK"] += 1
        hasil.append(r)
    return hasil, dict(hitung)


def baca_tambahan():
    """Setiap pasangan loma/lemes dari penutur menjadi 2 contoh (dua arah)."""
    hasil = []
    for i, b in enumerate(baca_csv(FILE_TAMBAHAN)):
        loma, lemes = (b.get("loma") or "").strip(), (b.get("lemes") or "").strip()
        if not loma or not lemes:
            continue
        konteks = (b.get("konteks_lemes") or "").strip() or "jalma anu dihormat"
        grup = normal(loma)
        hasil.append({
            "id": f"pen-{i:04d}-lemes", "sumber": "penutur_sunda", "grup": grup,
            "kategori": "loma -> lemes",
            "instruction": f"Kuring rék nyarios ka {konteks}. Lemeskeun kalimah ieu.",
            "input": loma, "output": lemes,
        })
        hasil.append({
            "id": f"pen-{i:04d}-loma", "sumber": "penutur_sunda", "grup": grup,
            "kategori": "lemes -> loma",
            "instruction": "Kuring rék ngobrol jeung babaturan. Robah kalimah ieu jadi basa loma.",
            "input": lemes, "output": loma,
        })
    return hasil


def tulis_sampel_validasi(rng, balikan, final):
    """Sampel untuk dicek penutur Sunda. Tidak menimpa file yang sudah mulai diisi."""
    VALIDASI.mkdir(parents=True, exist_ok=True)
    if any((b.get(KOLOM_STATUS) or "").strip() for b in baca_csv(FILE_VALIDASI)):
        print("[validasi] file validasi sudah diisi, tidak ditimpa")
    else:
        n_balik = min(len(balikan), int(JUMLAH_SAMPEL_VALIDASI * 0.7))
        sampel = rng.sample(balikan, n_balik)
        asli = [r for r in final if kategori({**r, "sumber": "alpaca7k"}) == "loma -> lemes"]
        sampel += rng.sample(asli, min(len(asli), JUMLAH_SAMPEL_VALIDASI - n_balik))
        with open(FILE_VALIDASI, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "arah", "instruksi", "input", "output", KOLOM_STATUS, "koreksi_output", "catatan"])
            for r in sampel:
                w.writerow([r["id"], kategori(r), r["instruction"], r["input"], r["output"], "", "", ""])
    if not FILE_TAMBAHAN.exists():
        with open(FILE_TAMBAHAN, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(["loma", "lemes", "konteks_lemes", "ditulis_oleh", "catatan"])


def buat_grafik(semua, pecahan, pj_user, pj_out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[grafik] matplotlib tidak ada, grafik dilewati")
        return
    RESULTS.mkdir(parents=True, exist_ok=True)

    kat = collections.Counter(r["kategori"] for r in semua).most_common()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh([k for k, _ in kat][::-1], [v for _, v in kat][::-1], color="#3b7dd8")
    for i, (_, v) in enumerate(kat[::-1]):
        ax.text(v, i, f" {v}", va="center")
    ax.set_title("Jumlah contoh per kategori (setelah dibersihkan)")
    ax.set_xlabel("jumlah contoh")
    fig.tight_layout()
    fig.savefig(RESULTS / "eda_kategori.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
    axs[0].hist(pj_user, bins=40, color="#3b7dd8")
    axs[0].set_title("Panjang prompt (kata)")
    axs[1].hist(pj_out, bins=40, color="#e07b39")
    axs[1].set_title("Panjang jawaban (kata)")
    for a in axs:
        a.set_ylabel("jumlah contoh")
    fig.tight_layout()
    fig.savefig(RESULTS / "eda_panjang_teks.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    nama = ["train", "val", "test"]
    nilai = [len(pecahan[k]) for k in nama]
    ax.bar(nama, nilai, color=["#3b7dd8", "#e07b39", "#4caf50"])
    for i, v in enumerate(nilai):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title("Pembagian data 80/10/10 (per grup kalimat)")
    fig.tight_layout()
    fig.savefig(RESULTS / "eda_split.png", dpi=150)
    plt.close(fig)
    print("[grafik] tersimpan di results/eda_*.png")


if __name__ == "__main__":
    main()
