Convertește înregistrări OCR (key: value | key: value | ..., cu zgomot de scanare) în JSON strict valid, o linie per înregistrare, folosind modelul local Qwen3-1.7B (GGUF) prin llama-cpp-python.

Cum funcționează
Modelul generează JSON-ul (prompt few-shot, temperature=0).
Gramatică JSON (GBNF) forțează ieșirea să fie întotdeauna JSON valid pe o singură linie.
Verificare cu reguli: rezultatul modelului este comparat cu un convertor determinist (trim, eliminare zgomot, ""→null, true/false→bool, întreg→număr, restul→șir, doar primul : separă cheia de valoare). Dacă modelul greșește, se folosește rezultatul verificat.
Limită de timp: după ~42 s modelul nu mai e apelat, restul liniilor merg pe reguli (limita evaluatorului e 60 s). Dacă modelul sau llama_cpp lipsesc, scriptul funcționează doar pe reguli.
Structura proiectului
main.py
test-input.txt        # o înregistrare pe linie, UTF-8
test-output.txt       # generat de main.py
models/
  Qwen3-1.7B-Q8_0.gguf   # NU este în git (1.8 GB), se descarcă separat
Instalare

Necesită Python 3.10–3.12 (nu 3.13/3.14).

Windows (PowerShell)
powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install huggingface-hub==0.26.2

# CPU (fără compilare):
pip install llama-cpp-python==0.3.35 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
Linux (GPU, CUDA – ca la evaluator)
bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install huggingface-hub==0.26.2
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python==0.3.35 --no-cache-dir
Descărcarea modelului (o singură dată)
bash
huggingface-cli download Qwen/Qwen3-1.7B-GGUF Qwen3-1.7B-Q8_0.gguf --local-dir models
Rulare
bash
python main.py

Citește test-input.txt din folderul scriptului și scrie test-output.txt. La final afișează, pe stderr, câte linii a nimerit modelul și câte a corectat verificatorul.

Încărcarea pe toate straturile GPU este implicită (n_gpu_layers=-1). Pe un GPU mic sau pe CPU:

powershell
$env:N_GPU_LAYERS="0"      # Windows PowerShell
python main.py