"""
Langkah 5b - Menilai jawaban baseline vs tuned (Anggota 4, QA).

Dua jenis penilaian:
1. OTOMATIS (bisa diulang siapa saja):
   - ketepatan register : apakah jawaban memakai kata lemes saat diminta lemes,
                          dan kata loma saat diminta loma (berdasarkan daftar penanda kata)
   - campur bahasa      : jumlah kata khas bahasa Indonesia / Inggris
   - chrF               : kemiripan karakter dengan jawaban referensi (soal A, B, D09)
2. MANUAL (skala 1-5, 6 aspek) dari file results/eval/penilaian_buta.csv.
   Jawaban diacak menjadi A/B sehingga penilai tidak tahu mana baseline dan mana tuned.
   Kunci acakan disimpan di results/eval/kunci_buta.json.

Jalankan:
  python scripts/05_nilai_evaluasi.py --buat_lembar   # membuat lembar penilaian buta
  python scripts/05_nilai_evaluasi.py                 # menghitung semua skor + grafik
"""

import argparse
import collections
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "eval"
LEMBAR = EVAL / "penilaian_buta.csv"
KUNCI = EVAL / "kunci_buta.json"
ASPEK = ["ikut_instruksi", "ketepatan_makna", "konsistensi_bahasa", "tata_bahasa", "kealamian", "kesesuaian_register"]

PENANDA_LEMES = set("""abdi badé parantos nuju hoyong tiasa kedah sareng kanggo hapunten punten mangga neda tuang
sumping dongkap mulih angkat rorompok bumi artos terang uninga nembé énjing dinten sakedap kirang nyuhunkeun
gaduh kagungan hilap émut calik lebet ngantosan waktos naros ngadamel nyarios pangapunten manawi upami
nyandak mésér damel padamelan tepang wartos ngawartosan kénging sepuh pun ngaleueut siram kulem""".split())
PENANDA_LOMA = set("""kuring manéh maneh rék geus can keur hayang bisa kudu jeung dahar datang balik indit imah duit
nyaho kakara isukan poé sakeudeung ménta boga poho inget diuk asup nungguan waktu nanya nyieun atuh euy
sia aing meuli gawé papanggih béja meunang mawa nginum mandi saré""".split())
INDONESIA = set("""saya kamu anda adalah yang dengan tidak untuk sudah akan karena dan atau juga sangat bagaimana
apa mereka kami belum sedang terima kasih ingin bisa harus pergi makan rumah""".split()) - PENANDA_LOMA
INGGRIS = set("the and is are you your this that with for of to".split())


def kata(teks):
    return re.findall(r"[a-zéèêA-ZÉ']+", teks.lower())


def skor_register(teks, target):
    k = kata(teks)
    lemes = sum(w in PENANDA_LEMES for w in k)
    loma = sum(w in PENANDA_LOMA for w in k)
    if target == "lemes":
        return int(lemes > 0 and lemes > loma)
    if target == "loma":
        return int(loma > 0 and loma > lemes)
    return None


def campur(teks):
    k = kata(teks)
    return sum(w in INDONESIA or w in INGGRIS for w in k) / max(len(k), 1)


def chrf(hipotesis, referensi, n=6, beta=2):
    """chrF (Popović, 2015): F-score n-gram karakter 1..6, beta=2."""
    def ngram(t, k):
        t = re.sub(r"\s+", " ", t.strip())
        return collections.Counter(t[i:i + k] for i in range(len(t) - k + 1))
    p_tot, r_tot, m = 0.0, 0.0, 0
    for k in range(1, n + 1):
        h, r = ngram(hipotesis, k), ngram(referensi, k)
        if not h or not r:
            continue
        cocok = sum((h & r).values())
        p_tot += cocok / sum(h.values())
        r_tot += cocok / sum(r.values())
        m += 1
    if m == 0:
        return 0.0
    p, r = p_tot / m, r_tot / m
    return 0.0 if p + r == 0 else 100 * (1 + beta**2) * p * r / (beta**2 * p + r)


def baca(nama):
    return {j["id"]: j for j in (json.loads(b) for b in open(EVAL / f"jawaban_{nama}.jsonl", encoding="utf-8"))}


def buat_lembar(a):
    base, tuned = baca(a.baseline), baca(a.tuned)
    rng = random.Random(42)
    kunci = {}
    with open(LEMBAR, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "register_diminta", "prompt", "jawaban_A", "jawaban_B"]
                   + [f"A_{x}" for x in ASPEK] + [f"B_{x}" for x in ASPEK] + ["penilai", "catatan"])
        for sid in base:
            tukar = rng.random() < 0.5
            A, B = (tuned, base) if tukar else (base, tuned)
            kunci[sid] = {"A": a.tuned if tukar else a.baseline, "B": a.baseline if tukar else a.tuned}
            w.writerow([sid, base[sid]["register"], base[sid]["prompt"], A[sid]["jawaban"], B[sid]["jawaban"]]
                       + [""] * (2 * len(ASPEK) + 2))
    json.dump(kunci, open(KUNCI, "w"), indent=2)
    print(f"[lembar] {LEMBAR.relative_to(ROOT)} dibuat; kunci di {KUNCI.relative_to(ROOT)}")


def nilai_manual():
    if not LEMBAR.exists() or not KUNCI.exists():
        return None
    kunci = json.load(open(KUNCI))
    skor = collections.defaultdict(lambda: collections.defaultdict(list))
    for b in csv.DictReader(open(LEMBAR, encoding="utf-8-sig")):
        for sisi in "AB":
            model = kunci[b["id"]][sisi]
            for x in ASPEK:
                v = (b.get(f"{sisi}_{x}") or "").strip()
                if v:
                    skor[model][x].append(float(v))
    if not skor:
        return None
    return {m: {x: round(sum(v) / len(v), 2) for x, v in s.items()} for m, s in skor.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default="baseline")
    p.add_argument("--tuned", default="tuned")
    p.add_argument("--buat_lembar", action="store_true")
    a = p.parse_args()
    if a.buat_lembar:
        return buat_lembar(a)

    hasil = {}
    for nama in (a.baseline, a.tuned):
        j = baca(nama)
        reg = [skor_register(x["jawaban"], x["register"]) for x in j.values() if x["register"] != "bebas"]
        per_kat = collections.defaultdict(list)
        for x in j.values():
            s = skor_register(x["jawaban"], x["register"])
            if s is not None:
                per_kat[x["register"]].append(s)
        ref = [chrf(x["jawaban"], x["referensi"]) for x in j.values() if x["referensi"]]
        kin = json.load(open(EVAL / f"kinerja_{nama}.json"))
        hasil[nama] = {
            "register_tepat_%": round(100 * sum(reg) / len(reg), 1),
            "register_lemes_tepat_%": round(100 * sum(per_kat["lemes"]) / len(per_kat["lemes"]), 1),
            "register_loma_tepat_%": round(100 * sum(per_kat["loma"]) / len(per_kat["loma"]), 1),
            "campur_bahasa_%": round(100 * sum(campur(x["jawaban"]) for x in j.values()) / len(j), 2),
            "chrF_rata2": round(sum(ref) / len(ref), 1),
            "panjang_jawaban_rata2_token": round(sum(x["token_keluar"] for x in j.values()) / len(j), 1),
            "token_per_detik": kin["rata_token_per_detik"],
            "memori_model_gb": kin["memori_model_gb"],
        }
    manual = nilai_manual()
    if manual:
        for m, s in manual.items():
            hasil[m]["manual_1sd5"] = s
            hasil[m]["manual_rata2"] = round(sum(s.values()) / len(s), 2)
    json.dump(hasil, open(EVAL / "ringkasan_evaluasi.json", "w"), indent=2)
    print(json.dumps(hasil, indent=2))
    grafik(hasil, a)


def grafik(hasil, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrik = ["register_lemes_tepat_%", "register_loma_tepat_%", "chrF_rata2"]
    label = ["register lemes\ntepat (%)", "register loma\ntepat (%)", "chrF vs\nreferensi"]
    fig, ax = plt.subplots(figsize=(7, 4))
    lebar = 0.38
    for i, (nama, warna) in enumerate([(a.baseline, "#9e9e9e"), (a.tuned, "#3b7dd8")]):
        nilai = [hasil[nama][m] for m in metrik]
        pos = [x + (i - 0.5) * lebar for x in range(len(metrik))]
        ax.bar(pos, nilai, lebar, label=nama, color=warna)
        for x, v in zip(pos, nilai):
            ax.text(x, v + 1, f"{v:g}", ha="center", fontsize=9)
    ax.set_xticks(range(len(metrik)), label)
    ax.set_ylim(0, 110)
    ax.set_title("Baseline vs tuned (50 soal uji, metrik otomatis)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EVAL / "perbandingan_otomatis.png", dpi=150)
    plt.close(fig)

    if all("manual_1sd5" in hasil[n] for n in (a.baseline, a.tuned)):
        aspek = list(hasil[a.baseline]["manual_1sd5"])
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, (nama, warna) in enumerate([(a.baseline, "#9e9e9e"), (a.tuned, "#3b7dd8")]):
            nilai = [hasil[nama]["manual_1sd5"][x] for x in aspek]
            pos = [x + (i - 0.5) * 0.38 for x in range(len(aspek))]
            ax.bar(pos, nilai, 0.38, label=nama, color=warna)
        ax.set_xticks(range(len(aspek)), [x.replace("_", "\n") for x in aspek], fontsize=8)
        ax.set_ylim(0, 5.5)
        ax.set_title("Penilaian buta skala 1-5 (6 aspek)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(EVAL / "perbandingan_manual.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
