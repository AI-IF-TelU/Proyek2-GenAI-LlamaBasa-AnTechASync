# Pecah file safetensors besar menjadi potongan kecil TANPA mmap (hemat memori).
# Format safetensors: 8 byte panjang header, header JSON, lalu data tensor mentah.
import json, struct, os, shutil
src = os.path.expanduser("~/llama-basa-models/base-3b")
dst = os.path.expanduser("~/llama-basa-models/base-3b-kecil")
os.makedirs(dst, exist_ok=True)
for f in os.listdir(src):
    if os.path.isfile(os.path.join(src, f)) and not f.endswith(".safetensors") and f != "model.safetensors.index.json":
        shutil.copy(os.path.join(src, f), dst)
BATAS = 400 * 1024**2
tensor = []
for f in sorted(x for x in os.listdir(src) if x.endswith(".safetensors")):
    with open(os.path.join(src, f), "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        for nama, m in json.loads(h.read(n)).items():
            if nama != "__metadata__":
                tensor.append((nama, f, 8 + n + m["data_offsets"][0], m["data_offsets"][1] - m["data_offsets"][0], m["dtype"], m["shape"]))
grup, isi, besar = [], [], 0
for t in tensor:
    if isi and besar + t[3] > BATAS:
        grup.append(isi); isi, besar = [], 0
    isi.append(t); besar += t[3]
grup.append(isi)
peta, total = {}, 0
for i, g in enumerate(grup, 1):
    nama_file = f"model-{i:05d}-of-{len(grup):05d}.safetensors"
    head, pos = {"__metadata__": {"format": "pt"}}, 0
    for nama, _, _, ukuran, dtype, shape in g:
        head[nama] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + ukuran]}
        pos += ukuran; peta[nama] = nama_file
    total += pos
    hb = json.dumps(head).encode()
    hb += b" " * (-len(hb) % 8)
    with open(os.path.join(dst, nama_file), "wb") as out:
        out.write(struct.pack("<Q", len(hb))); out.write(hb)
        for _, f, off, ukuran, _, _ in g:
            with open(os.path.join(src, f), "rb") as h:
                h.seek(off)
                sisa = ukuran
                while sisa:
                    blok = h.read(min(sisa, 16 * 1024**2)); out.write(blok); sisa -= len(blok)
json.dump({"metadata": {"total_size": total}, "weight_map": peta}, open(os.path.join(dst, "model.safetensors.index.json"), "w"))
print(len(tensor), "tensor ->", len(grup), "file,", round(total / 1024**3, 2), "GB")
