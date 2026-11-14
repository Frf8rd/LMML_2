# Taskul de regăsire Tanzania

## Descrierea taskului

Scopul taskului este să găsească documentul-sursă potrivit din `corpus.jsonl` pentru fiecare întrebare din `questions.json`. Întrebările cer locul și ora de începere pentru ridicarea unui exponat științific în Dar es Salaam, Arusha sau Mwanza. Pipeline-ul trebuie să returneze un ID de document pentru fiecare întrebare, să păstreze ordinea întrebărilor, să salveze rezultatele în `retrieved_ids.json` și să afișeze flagul taskului.

## Modificările făcute

Versiunea inițială a pipeline-ului transforma fragmentele documentelor cu modelul `sentence-transformers/all-MiniLM-L6-v2`, iar întrebările cu modelul `intfloat/e5-small-v2`. Fiind modele diferite, compararea directă a vectorilor lor putea produce rezultate nesigure.

În `retrieval_pipeline.py`, funcția `retrieve_documents` a fost modificată să compare titlurile documentelor cu fiecare întrebare. Caută numele exponatului și orașul, acordă prioritate titlurilor care conțin `CURRENT ACCESS NOTICE` și scade scorul documentelor marcate `ARCHIVED`. Pentru fiecare întrebare, selectează documentul cu scorul cel mai mare. Constantele modelelor, care nu mai erau folosite, au fost șterse.



Programul citește `corpus.jsonl` și `questions.json`, salvează rezultatele ordonate în `retrieved_ids.json` și afișează flagul calculat.

## Rezultat

Pipeline-ul a generat 72 de rezultate și a afișat:

```text
SIGMOID_A69EE28C5B2214A9AD99
```
