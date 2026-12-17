"""
Demo Llama Basa (Anggota 3, Deployment).

Antarmuka chat untuk model di Ollama, dengan mode perbandingan
"sebelum vs sesudah fine-tuning" berdampingan.

Jalankan:  streamlit run app.py      (jalankan dulu scripts/mulai_ollama.ps1)
"""

import json
import os
import urllib.request

import streamlit as st

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11435")
TUNED, DASAR = "llama-basa", "llama-basa-dasar"
SYSTEM_PROMPT = (
    "Anjeun téh asistén basa Sunda. Jawab ku basa Sunda anu merenah: "
    "basa lemes ka jalma anu dihormat, basa loma ka babaturan, "
    "saluyu jeung paménta pamaké."
)
CONTOH = [
    "Robah kalimah ieu jadi basa lemes, sabab rék ditepikeun ka dosen: \"Kuring can réngsé nyieun laporan.\"",
    "Lomakeun: \"Abdi badé mulih heula.\"",
    "Tuliskeun talatah pondok ka babaturan sakelas pikeun ngajak diajar bareng.",
]


LABEL = {DASAR: "Llama 3.2 asli", TUNED: "Llama Basa"}


def jawab(model, pesan, tempat):
    data = {"model": model, "messages": pesan, "stream": True,
            "options": {"temperature": 0.3, "repeat_penalty": 1.1, "num_predict": 300}}
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    teks, akhir = "", {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for baris in r:
            d = json.loads(baris)
            teks += d.get("message", {}).get("content", "")
            tempat.markdown(teks + " ▌")
            akhir = d
    tempat.markdown(teks)
    info = ""
    if akhir.get("eval_duration"):
        info = f"{akhir['eval_count'] / akhir['eval_duration'] * 1e9:.0f} token/detik"
    return teks, info


def tampilkan_jawaban(model, teks, info):
    st.markdown(f"**{LABEL[model]}**")
    st.markdown(teks)
    st.caption(info)


def pilih_contoh():
    st.session_state.antre = st.session_state.contoh
    st.session_state.contoh = None  # supaya pilihan contoh tidak terkirim ulang tiap rerun


st.set_page_config(page_title="Llama Basa", page_icon="💬", layout="centered")
st.session_state.setdefault("riwayat", [])

with st.sidebar:
    st.header("Pengaturan")
    banding = st.toggle("Bandingkan dengan Llama 3.2 asli", value=True,
                        help="Menampilkan jawaban model sebelum fine-tuning di samping Llama Basa.")
    if st.button("Hapus percakapan", width="stretch"):
        st.session_state.riwayat = []
    st.caption("Llama 3.2 3B, fine-tuning QLoRA untuk basa Sunda loma & lemes. "
               "Berjalan lokal lewat Ollama · An Tech A Sync")

st.title("Llama Basa")
st.write("Tanya atau minta ubah kalimat ke basa Sunda **loma** (ke teman) atau **lemes** (sopan).")

for giliran in st.session_state.riwayat:
    with st.chat_message("user"):
        st.markdown(giliran["prompt"])
    with st.chat_message("assistant"):
        kolom = st.columns(len(giliran["jawaban"]))
        for k, (model, (teks, info)) in zip(kolom, giliran["jawaban"].items()):
            with k:
                tampilkan_jawaban(model, teks, info)

if not st.session_state.riwayat:
    st.pills("Coba contoh:", CONTOH, key="contoh", on_change=pilih_contoh)

prompt = st.chat_input("Tulis dalam basa Sunda...") or st.session_state.pop("antre", None)

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    # Tiap pertanyaan dijawab terpisah, sama seperti saat training dan evaluasi.
    pesan = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    model_dipakai = [DASAR, TUNED] if banding else [TUNED]
    jawaban = {}
    try:
        with st.chat_message("assistant"):
            kolom = st.columns(len(model_dipakai))
            for k, model in zip(kolom, model_dipakai):
                with k:
                    st.markdown(f"**{LABEL[model]}**")
                    teks, info = jawab(model, pesan, st.empty())
                    st.caption(info)
                    jawaban[model] = (teks, info)
        st.session_state.riwayat.append({"prompt": prompt, "jawaban": jawaban})
        st.rerun()
    except OSError as e:
        st.error(f"Tidak bisa menghubungi Ollama di {OLLAMA}. Pastikan Ollama sudah berjalan. ({e})")
