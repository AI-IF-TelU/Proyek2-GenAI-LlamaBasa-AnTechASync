"""
Langkah 5a - Menjalankan 50 soal uji ke model di Ollama (Anggota 4, QA).

Baseline dan model hasil tuning dijalankan dengan kondisi yang SAMA:
  - system prompt sama (sama dengan data training)
  - template chat Llama 3.2 sama (bawaan Ollama)
  - kuantisasi sama (Q4_K_M)
  - parameter sama: temperature 0, seed 42, num_predict 256

Output per model: results/eval/jawaban_<nama>.jsonl
  berisi jawaban, jumlah token, kecepatan token/detik, dan memori yang dipakai.

Contoh:
  python scripts/04_jalankan_soal_uji.py --model llama-basa-dasar --nama baseline
  python scripts/04_jalankan_soal_uji.py --model llama-basa       --nama tuned
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SOAL = ROOT / "data" / "eval" / "soal_uji_50.jsonl"
KELUAR = ROOT / "results" / "eval"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11435")

# Sama persis dengan SYSTEM_PROMPT di 01_siapkan_dataset.py
SYSTEM_PROMPT = (
    "Anjeun téh asistén basa Sunda. Jawab ku basa Sunda anu merenah: "
    "basa lemes ka jalma anu dihormat, basa loma ka babaturan, "
    "saluyu jeung paménta pamaké."
)
OPSI = {"temperature": 0, "seed": 42, "num_predict": 256}


def panggil(path, data=None):
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="nama model di Ollama")
    p.add_argument("--nama", required=True, help="label hasil, mis. baseline / tuned")
    a = p.parse_args()

    soal = [json.loads(b) for b in open(SOAL, encoding="utf-8") if b.strip()]
    KELUAR.mkdir(parents=True, exist_ok=True)
    out = KELUAR / f"jawaban_{a.nama}.jsonl"

    # pemanasan: memuat model ke memori agar waktu muat tidak ikut terukur
    panggil("/api/chat", {"model": a.model, "messages": [{"role": "user", "content": "halo"}],
                          "stream": False, "options": OPSI})

    hasil = []
    for i, s in enumerate(soal, 1):
        r = panggil("/api/chat", {
            "model": a.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": s["prompt"]}],
            "stream": False,
            "options": OPSI,
        })
        tok = r.get("eval_count", 0)
        detik = r.get("eval_duration", 1) / 1e9
        hasil.append({**s, "model": a.model, "jawaban": r["message"]["content"].strip(),
                      "token_keluar": tok, "token_per_detik": round(tok / detik, 2)})
        print(f"[{i:02d}/{len(soal)}] {s['id']} {tok} token, {tok / detik:.1f} tok/s")

    ps = panggil("/api/ps").get("models", [])
    info = next((m for m in ps if m["name"].startswith(a.model)), {})
    ringkas = {
        "model": a.model,
        "rata_token_per_detik": round(sum(h["token_per_detik"] for h in hasil) / len(hasil), 2),
        "memori_model_gb": round(info.get("size", 0) / 1024**3, 2),
        "memori_di_gpu_gb": round(info.get("size_vram", 0) / 1024**3, 2),
        "waktu": time.strftime("%Y-%m-%d %H:%M"),
    }
    with open(out, "w", encoding="utf-8") as f:
        for h in hasil:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    with open(KELUAR / f"kinerja_{a.nama}.json", "w", encoding="utf-8") as f:
        json.dump(ringkas, f, indent=2)
    print(json.dumps(ringkas, indent=2))


if __name__ == "__main__":
    main()
