Sistem de regăsire a documentelor peste 1552 de documente despre Cuba (capitole din cărți, secțiuni din Cuba: A Country Study, scanare OCR Humboldt, articole Wikipedia). Pentru o întrebare, search(query, 3) returnează cele 3 documente cele mai probabile. Cele patru limite trebuie respectate simultan (valorile exacte sunt în limits.json):

măsură	limită
Hit@3 pe întrebările ascunse	≥ 0.80
dimensiune main.py + index/	≤ 53 MB
latență p95 per search() (un singur fir CPU)	≤ 75 ms
timp de încărcare Retriever(index_dir)	≤ 10 s





Scorul final al unui document este suma ponderată (z-score pe documente) a mai multor canale:

BM25 pe documentul întreg (g), cu stemming simplu și corectarea greșelilor de scriere din întrebare.
BM25 pe bucăți de 400 cuvinte (m), agregat pe document (cel mai bun scor + 0.3 × al doilea).
TF-IDF cu cuvinte și bigrame pe document (t), cu trăsături hash-uite (2^18 coloane).
Dens semantic cu MiniLM-L6 (dense, dmean): model all-MiniLM-L6-v2 exportat în ONNX și cuantizat int8, vectori int8 pe bucăți de 200 cuvinte. dense agregă bucățile, dmean folosește vectorul mediu al documentului. Sunt rulate cu onnxruntime pe un singur fir.

Ponderile sunt alese de tune_weights.py pe întrebările publice (căutare aleatorie, media celor mai bune 40 de configurații) și sunt salvate în index/config.json.



Extinderea întrebărilor cu sinonime din potion, BM25 pe bigrame, pseudo-relevance feedback, un prior pe tipul documentului, potrivirea cu întrebări „surori” și reglarea k1/b. Documentul corect lipsește din top 3 mai ales la parafraze fără cuvinte comune cu textul, iar acolo ajută doar canalul semantic (MiniLM).

Rezultate
versiune	Hit@3 public	Hit@3 ascuns
BM25 + potion + TF-IDF	0.858	0.754
+ BM25 multi-scară	0.884	0.768
+ MiniLM ONNX int8	0.899	0.793

Fișiere
build_all.py – construiește index/ (lexical + MiniLM) și zemi_submission.zip.
main.py – clasa Retriever (încărcare index, canalele, fuziunea).
tune_weights.py – reglează ponderile pe întrebările publice, scrie index/config.json, refă arhiva.
Comenzi de rulare

Din folderul care conține data/, local_check.py și limits.json:

bash
pip install numpy scipy scikit-learn onnxruntime tokenizers torch transformers "optimum[onnxruntime]"

python build_all.py              # construiește indexul; are nevoie de internet o singură dată (modelul)
python tune_weights.py           # reglează ponderile, reface zemi_submission.zip
python local_check.py zemi_submission.zip