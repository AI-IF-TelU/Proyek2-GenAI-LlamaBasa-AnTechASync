# Menjalankan Ollama 0.12.11 portable di port 11435 (tidak mengganggu Ollama utama).
# Biarkan jendela ini terbuka selama demo.
$env:OLLAMA_HOST = "127.0.0.1:11435"
$env:OLLAMA_MODELS = "$HOME\llama-basa-models\ollama-models"
& "$HOME\llama-basa-models\ollama-0.12.11\ollama.exe" serve
