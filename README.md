Se dau un text de calibrare și ID-urile lui de tokeni, plus un mesaj ascuns (doar ID-uri). main.py încearcă mai mulți tokenizeri (tiktoken, apoi HuggingFace), îl alege pe cel care reproduce exact ID-urile de calibrare (în test: cl100k_base) și cu el decodează mesajul.

Instalare
bash
pip install tiktoken
pip install transformers sentencepiece   
Rulare
bash
cd SUA

# Test (citește test-input.json -> scrie test-output.json)
python main.py

# Train / verificare locală (alt input/output)
python main.py train-input.json my-output.json

Sintaxă: python main.py [input.json] [output.json]

Output

{"tokenizer_id": "...", "decoded_message": "..."}

Fișiere
main.py – soluția
test-input.json / test-output.json – date și rezultat test
train-input.json / train-output.json – exemplu de antrenare (p50k_base) și răspunsul așteptat
