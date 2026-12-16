"""
Langkah 4 - Gabungkan adapter LoRA ke model dasar, lalu buat model Ollama (Q4_K_M).
Penanggung jawab: Anggota 3 (Deployment & Integration).

1. Merge: W_baru = W + (alpha / rank) * B @ A, dikerjakan satu tensor per satu
   waktu sehingga muat di laptop dengan RAM 8GB.
2. `ollama create --quantize q4_K_M` mengubah safetensors ke GGUF dan mengkuantisasi.
   Model dasar (llama-basa-dasar) dan hasil tuning (llama-basa) dibuat dengan
   template, parameter, dan kuantisasi yang SAMA, supaya perbandingannya adil.

Jalankan:  python scripts/03_ekspor_ollama.py
"""

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
FOLDER_MODEL = Path(os.environ.get("LLAMA_BASA_MODELS", Path.home() / "llama-basa-models"))
DASAR = FOLDER_MODEL / "base-3b-kecil"
if not DASAR.exists():
    DASAR = FOLDER_MODEL / "base-3b"
ADAPTER = FOLDER_MODEL / "outputs" / "llama-basa-3b" / "adapter"
GABUNG = FOLDER_MODEL / "llama-basa-3b-merged"

# Template sama persis dengan format_prompt() di 02_finetune.py
TEMPLATE = (
    "{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n"
    "{{ .Content }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>\n\n"
)


# Ollama versi baru (0.40) tidak lagi bisa mengimpor safetensors/adapter di Windows ini,
# sehingga dipakai Ollama 0.12.11 portable di port 11435 (lihat scripts/mulai_ollama.ps1).
OLLAMA_EXE = Path(os.environ.get(
    "OLLAMA_LAMA", Path.home() / "llama-basa-models" / "ollama-0.12.11" / "ollama.exe"))


def merge():
    cfg = json.load(open(ADAPTER / "adapter_config.json"))
    skala = cfg["lora_alpha"] / cfg["r"]
    lora = load_file(str(ADAPTER / "adapter_model.safetensors"))
    delta = {}
    for k in lora:
        if ".lora_A." in k:
            nama = k.split(".lora_A.")[0].removeprefix("base_model.model.") + ".weight"
            delta[nama] = (lora[k], lora[k.replace(".lora_A.", ".lora_B.")])

    GABUNG.mkdir(parents=True, exist_ok=True)
    for f in DASAR.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy(f, GABUNG / f.name)

    dipakai = 0
    for shard in sorted(DASAR.glob("*.safetensors")):
        with open(shard, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            head = h.read(n)
            meta = json.loads(head)
            with open(GABUNG / shard.name, "wb") as out:
                out.write(struct.pack("<Q", n))
                out.write(head)
                urut = sorted((v["data_offsets"], k) for k, v in meta.items() if k != "__metadata__")
                for (a, b), nama in urut:
                    h.seek(8 + n + a)
                    data = bytearray(h.read(b - a))
                    if nama in delta:
                        dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[meta[nama]["dtype"]]
                        w = torch.frombuffer(data, dtype=dtype).reshape(meta[nama]["shape"])
                        A, B = delta[nama]
                        baru = (w.float() + skala * (B.float() @ A.float())).to(dtype)
                        data = baru.contiguous().view(torch.uint8).numpy().tobytes()
                        dipakai += 1
                    out.write(data)
        print(f"[merge] {shard.name} selesai")
    assert dipakai == len(delta), f"hanya {dipakai} dari {len(delta)} modul LoRA yang tergabung"
    print(f"[merge] {dipakai} modul LoRA digabung (skala {skala}) -> {GABUNG}")


def buat_ollama(nama, folder):
    modelfile = ROOT / "deploy" / f"Modelfile.{nama}"
    isi = (
        f"FROM {folder.as_posix()}\n"
        f'TEMPLATE """{TEMPLATE}"""\n'
        'PARAMETER stop "<|eot_id|>"\n'
        "PARAMETER num_ctx 2048\n"
    )
    modelfile.write_text(isi, encoding="utf-8", newline="\n")
    env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11435"}
    subprocess.run([str(OLLAMA_EXE), "create", nama, "--quantize", "q4_K_M", "-f", str(modelfile)],
                   check=True, env=env)


if __name__ == "__main__":
    if not OLLAMA_EXE.exists():
        raise SystemExit(f"Ollama 0.12.11 tidak ditemukan di {OLLAMA_EXE} (lihat README, Langkah 4)")
    if "--tanpa_merge" not in sys.argv:
        merge()
    buat_ollama("llama-basa", GABUNG)
    buat_ollama("llama-basa-dasar", DASAR)
