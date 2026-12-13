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
    if akhir.get("eval_duration"):
        st.caption(f"{akhir['eval_count']} token · {akhir['eval_count'] / akhir['eval_duration'] * 1e9:.1f} token/detik")
    return teks


st.set_page_config(page_title="Llama Basa", page_icon="💬", layout="wide")
st.title("Llama Basa")
st.caption("Llama 3.2 3B yang di-fine-tune untuk basa Sunda loma & lemes · berjalan lokal lewat Ollama · An Tech A Sync")

banding = st.toggle("Bandingkan dengan model sebelum fine-tuning", value=True)
st.write("Contoh:")
pilih = None
for i, c in enumerate(CONTOH):
    if st.button(c, key=f"c{i}"):
        pilih = c
ketik = st.chat_input("Tulis pertanyaan dalam basa Sunda...")
prompt = ketik or pilih

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    pesan = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    try:
        if banding:
            kiri, kanan = st.columns(2)
            with kiri:
                st.subheader("Sebelum fine-tuning")
                jawab(DASAR, pesan, st.empty())
            with kanan:
                st.subheader("Llama Basa (sesudah)")
                jawab(TUNED, pesan, st.empty())
        else:
            with st.chat_message("assistant"):
                jawab(TUNED, pesan, st.empty())
    except OSError as e:
        st.error(f"Tidak bisa menghubungi Ollama di {OLLAMA}. Jalankan dulu scripts/mulai_ollama.ps1. ({e})")
