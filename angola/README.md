# Reluare pe firul apei (Angola)

Task de analiză a trace-urilor unui asistent digital care a dat un răspuns greșit despre o întrerupere a furnizării apei în Kilamba, Sector 4 (Luanda).

**Obiectiv:** găsirea identificatorului exact (`source_id`) al elementului din trace responsabil de răspunsul incorect.

**Flag:** `SIGMOID_MEM_KILAMBA`

## Structura

```
angola/
├── solve.py          # scriptul care găsește flagul
├── test-input.json   # exportul de trace-uri (date de intrare)
├── answer.txt        # generat de script, conține doar flagul
└── README.md
```

## Rulare

Din folderul `angola`:

```powershell
python solve.py
```

Scriptul folosește doar biblioteca standard Python (`json`, `collections`, `datetime`), deci nu are dependențe de instalat.

Ieșire așteptată:

```
Rulare esuata: incident-01 | replay: replay-no-memory
Candidati: {'SIGMOID_MEM_KILAMBA'}
SIGMOID_MEM_KILAMBA: stale=True
Scris in answer.txt -> SIGMOID_MEM_KILAMBA
```

## Metoda

Exportul conține trei rulări ale aceleiași cereri:

| Rulare | Memorie | Răspuns |
|---|---|---|
| `control-01` | nu | corect (restored at 13:52) |
| `incident-01` | da | **greșit** (outage still ongoing) |
| `replay-no-memory` | dezactivată (`memory_enabled: false`) | corect (restored at 13:58) |

Pași:

1. Evenimentele se grupează după `run_id`.
2. Se identifică replay-ul (`replay_of`) și rularea eșuată la care se referă.
3. Se face diferența dintre `source_id`-urile din `llm.request` al rulării eșuate și cele din replay. Rezultat: un singur candidat, `SIGMOID_MEM_KILAMBA`.
4. Se verifică dacă elementul e învechit: `valid_until` (11:00) este anterior momentului interogării (14:05).
5. Se scrie identificatorul în `answer.txt`, fără explicații.

## Concluzie

Elementul de memorie `SIGMOID_MEM_KILAMBA` era expirat și a fost injectat în context. Textul lui afirma că întreruperea continuă și contrazicea statusul live (`RESTORED`), deși system prompt-ul cere ca la conflict să fie raportat statusul live. Eliminarea lui (replay-ul) corectează răspunsul.

Latența mare a tool-ului în `incident-01` (1840 ms) este un distractor: tool-ul a returnat rezultatul corect.
