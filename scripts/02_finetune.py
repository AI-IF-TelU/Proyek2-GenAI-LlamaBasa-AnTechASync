"""
Langkah 3 - Fine-tuning QLoRA Llama 3.2 Instruct (Anggota 2, ML Engineer).

Konfigurasi awal mengikuti dokumen konsep Llama Basa:
  QLoRA 4-bit, rank 16, alpha 32, dropout 0, lr 2e-4, max seq 1024,
  batch 2 x grad accum 4, seed 42.

Loss hanya dihitung pada jawaban asisten (token prompt diberi label -100),
supaya model belajar MENJAWAB, bukan menghafal pertanyaan.

Contoh:
  # smoke test: 20 langkah, untuk cek VRAM dan kecepatan
  python scripts/02_finetune.py --model 3b --max_steps 20 --nama smoke_3b

  # training penuh
  python scripts/02_finetune.py --model 3b --epochs 1 --nama llama-basa-3b
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import accelerate.optimizer
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

# Salinan resmi Unsloth dari Llama 3.2 Instruct (tidak perlu token/izin Meta).
# Jika folder <LLAMA_BASA_MODELS>/base-<ukuran> ada (diunduh manual dengan curl, lihat README),
# folder lokal itu yang dipakai. Default di luar folder proyek agar file besar
# tidak ikut tersinkron (OneDrive) atau ter-commit.
MODEL = {
    "3b": "unsloth/Llama-3.2-3B-Instruct",
    "1b": "unsloth/Llama-3.2-1B-Instruct",
}
FOLDER_MODEL = Path(os.environ.get("LLAMA_BASA_MODELS", Path.home() / "llama-basa-models"))
for _k in MODEL:
    # "-kecil": bobot dipecah jadi file +-400MB, supaya muat di RAM/pagefile kecil
    # (menghindari Windows os error 1455 saat memuat shard 5GB).
    for _nama in (f"base-{_k}-kecil", f"base-{_k}"):
        if (FOLDER_MODEL / _nama / "config.json").exists():
            MODEL[_k] = str(FOLDER_MODEL / _nama)
            break


# accelerate memanggil importlib.find_spec("lomo_optim") di SETIAP optimizer step.
# Di Windows dengan RAM kecil, pemindaian folder berulang ini bisa gagal
# (WinError 1450) dan menghentikan training. LOMO tidak dipakai, jadi dimatikan.
accelerate.optimizer.is_lomo_available = lambda: False


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL, default="3b")
    p.add_argument("--nama", default="llama-basa-3b")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--max_seq", type=int, default=1024)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=25, help="simpan checkpoint tiap N langkah")
    p.add_argument("--val_max", type=int, default=300, help="batasi jumlah data val agar evaluasi cepat")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ulang_loma", type=int, default=1,
                   help="data latih kategori 'lemes -> loma' diulang sebanyak ini (hanya train)")
    return p.parse_args()


def baca(nama):
    with open(DATA / f"{nama}.jsonl", encoding="utf-8") as f:
        return [json.loads(b) for b in f if b.strip()]


def format_prompt(pesan):
    """Template chat Llama 3 TANPA baris tanggal.

    Template bawaan tokenizer menyisipkan "Today Date: <hari ini>" sehingga data
    latih berubah tiap hari dan berbeda dengan saat dipakai. Template ini ditulis
    sama persis di Modelfile Ollama (baseline maupun tuned).
    """
    teks = "<|begin_of_text|>"
    for m in pesan:
        teks += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
    return teks + "<|start_header_id|>assistant<|end_header_id|>\n\n"


class DatasetChat(torch.utils.data.Dataset):
    """Tokenisasi dengan template di atas; label hanya pada jawaban asisten."""

    def __init__(self, baris, tok, max_seq):
        self.contoh = []
        dipotong = 0
        for b in baris:
            pesan = b["messages"]
            prompt = format_prompt(pesan[:-1])
            penuh = prompt + pesan[-1]["content"] + "<|eot_id|>"
            ids_prompt = tok(prompt, add_special_tokens=False)["input_ids"]
            ids = tok(penuh, add_special_tokens=False)["input_ids"]
            if len(ids) > max_seq:
                ids = ids[:max_seq]
                dipotong += 1
            label = [-100] * len(ids_prompt) + ids[len(ids_prompt):]
            self.contoh.append({"input_ids": ids, "labels": label[: len(ids)]})
        self.dipotong = dipotong

    def __len__(self):
        return len(self.contoh)

    def __getitem__(self, i):
        return self.contoh[i]


def kolator(pad_id):
    def f(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [pad_id] * (n - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(lab),
            "attention_mask": torch.tensor(att),
        }

    return f


class CatatVRAM(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs is not None and torch.cuda.is_available():
            logs["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)


def main():
    a = args_parser()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    keluar = FOLDER_MODEL / "outputs" / a.nama  # checkpoint + adapter (besar, di luar repo)
    hasil = ROOT / "results" / a.nama
    keluar.mkdir(parents=True, exist_ok=True)
    hasil.mkdir(parents=True, exist_ok=True)

    # GTX 1660 Ti (Turing) tidak mendukung bf16 -> pakai fp16
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    tok = AutoTokenizer.from_pretrained(MODEL[a.model])
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL[a.model],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
        dtype=dtype,
        device_map={"": 0},
        use_kernels=False,  # kernel Hub butuh "triton" (tidak ada di Windows)
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=a.rank,
            lora_alpha=a.alpha,
            lora_dropout=a.dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    dilatih, total = model.get_nb_trainable_parameters()

    train_baris = baca("train")
    loma = [b for b in train_baris if b["meta"]["kategori"] == "lemes -> loma"]
    train_baris += loma * (a.ulang_loma - 1)
    print(f"[info] contoh loma di train: {len(loma)} x {a.ulang_loma}")
    train = DatasetChat(train_baris, tok, a.max_seq)
    val_baris = baca("val")
    random.Random(a.seed).shuffle(val_baris)
    val = DatasetChat(val_baris[: a.val_max], tok, a.max_seq)

    targs = TrainingArguments(
        output_dir=str(keluar),
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        lr_scheduler_type="linear",
        warmup_steps=10,
        weight_decay=0.0,
        optim="paged_adamw_8bit",
        fp16=not bf16,
        bf16=bf16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=a.eval_every,
        save_strategy="steps",
        save_steps=a.save_every,
        save_total_limit=2,
        seed=a.seed,
        report_to="none",
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train,
        eval_dataset=val,
        data_collator=kolator(tok.pad_token_id),
        callbacks=[CatatVRAM()],
    )

    print(f"[info] model {MODEL[a.model]} | parameter dilatih {dilatih:,} dari {total:,} "
          f"({100 * dilatih / total:.2f}%) | train {len(train)} | val {len(val)} | dipotong {train.dipotong}")
    mulai = time.time()
    sebelum = trainer.evaluate()["eval_loss"]
    print(f"[info] val loss sebelum training: {sebelum:.4f}")
    trainer.train(resume_from_checkpoint=any(keluar.glob("checkpoint-*")) or None)
    sesudah = trainer.evaluate()["eval_loss"]
    durasi = time.time() - mulai

    model.save_pretrained(keluar / "adapter")
    tok.save_pretrained(keluar / "adapter")

    riwayat = trainer.state.log_history
    ringkasan = {
        "model": MODEL[a.model],
        "konfigurasi": vars(a),
        "parameter_dilatih": dilatih,
        "parameter_total": total,
        "jumlah_train": len(train),
        "jumlah_val_dipakai": len(val),
        "langkah": trainer.state.global_step,
        "val_loss_sebelum": round(sebelum, 4),
        "val_loss_sesudah": round(sesudah, 4),
        "val_perplexity_sebelum": round(math.exp(sebelum), 2),
        "val_perplexity_sesudah": round(math.exp(sesudah), 2),
        "vram_puncak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "durasi_menit": round(durasi / 60, 1),
        "gpu": torch.cuda.get_device_name(0),
    }
    with open(hasil / "ringkasan_training.json", "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, indent=2)
    with open(hasil / "log_history.json", "w", encoding="utf-8") as f:
        json.dump(riwayat, f, indent=2)
    contoh_jawaban(model, tok, val_baris, hasil / "contoh_jawaban.jsonl")
    plot_loss(riwayat, sebelum, hasil / "loss_curve.png", a.nama)
    print(json.dumps(ringkasan, indent=2))


# Prompt pengembangan (BUKAN bagian dari 50 soal uji) untuk mengecek perilaku model
PROMPT_DEV = [
    "Tuliskeun talatah pondok ka dosen yén abdi badé nyusul bimbingan énjing.",
    "Ajak babaturan diajar bareng di perpustakaan, make basa loma.",
    "Kumaha cara nawaran nginum ka kolot sacara sopan?",
    "Naon ari gunung?",
]


def contoh_jawaban(model, tok, val_baris, path):
    """Jawaban model dasar (adapter dimatikan) vs hasil training, untuk dianalisa."""
    sistem = val_baris[0]["messages"][0]["content"]
    soal = []
    for kat in ("loma -> lemes", "lemes -> loma", "umum"):
        pilih = [b for b in val_baris if b["meta"]["kategori"] == kat][:6]
        soal += [(kat, b["messages"][1]["content"], b["messages"][2]["content"]) for b in pilih]
    soal += [("situasi", q, "") for q in PROMPT_DEV]

    model.eval()
    model.config.use_cache = True

    def jawab(q):
        teks = format_prompt([{"role": "system", "content": sistem}, {"role": "user", "content": q}])
        x = tok(teks, add_special_tokens=False, return_tensors="pt").to(model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            y = model.generate(**x, max_new_tokens=120, do_sample=False,
                               pad_token_id=tok.pad_token_id,
                               eos_token_id=tok.convert_tokens_to_ids("<|eot_id|>"))
        return tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    with open(path, "w", encoding="utf-8") as f:
        for kat, q, ref in soal:
            with model.disable_adapter():
                dasar = jawab(q)
            f.write(json.dumps({"kategori": kat, "prompt": q, "referensi": ref,
                                "sebelum": dasar, "sesudah": jawab(q)}, ensure_ascii=False) + "\n")
    print(f"[info] contoh jawaban tersimpan di {path}")


def plot_loss(riwayat, sebelum, path, judul):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = [(h["step"], h["loss"]) for h in riwayat if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in riwayat if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(7, 4))
    if tr:
        ax.plot(*zip(*tr), label="train loss", color="#3b7dd8")
    if ev:
        ax.plot(*zip(*ev), "o-", label="val loss", color="#e07b39")
    ax.axhline(sebelum, ls="--", color="gray", lw=1, label=f"val loss awal ({sebelum:.2f})")
    ax.set_xlabel("langkah (optimizer step)")
    ax.set_ylabel("loss")
    ax.set_title(f"Kurva loss - {judul}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
