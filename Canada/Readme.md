
Modelul este un clasificator liniar (regresie logistică) peste amprenta din `featurize.py`, salvat ca `W` (9×4096) și `b` (9). Baseline-ul învăța limba în loc de hazard, deci am curățat corpusul și am completat vocabularul lipsă.

1. **Deduplicare.** Corpusul are 9.462 de rânduri, dar doar ~2.600 de incidente distincte. Incidentul se identifică prin (an, loc). Păstrez cel mult 2 rânduri per (incident, etichetă).
2. **Eliminarea zgomotului.** Rândurile fără niciun termen de hazard (doar propoziții generice despre pagube sau evacuați) sunt scoase din antrenare.
3. **Ruperea corelației limbă ↔ hazard.** Ponderi inverse frecvenței pe celula (hazard × limbă), astfel încât fiecare hazard să aibă greutate egală în engleză și în franceză. Ponderile cuvintelor funcționale (the/of/de/le/la…) sunt puse pe zero în `W`.
4. **Vocabular pe care corpusul nu îl are.** `lex2.py` conține un lexicon bilingv scris de mână, **cu diacritice** (tempête, forêt, épidémie, verglas, embâcle…), din cunoștințe generale, fără incidente reale. Din el generez 400 de exemple sintetice pentru fiecare pereche (hazard, limbă), cu antet de loc și dată, fraze cu termenii de hazard și propoziții-umplutură luate din corpus. Lexiconul din `solve.py` nu avea diacritice, iar `featurize.py` le păstrează, deci cuvintele franceze nu se potriveau cu cele din rapoartele reale.
5. **Antrenare.** `LogisticRegression(C=1)` pe corpusul curățat plus datele sintetice, apoi `W[:, bucket(cuvinte_funcționale)] = 0`.

Regulile sunt respectate: nu s-a folosit nicio sursă externă de incidente reale și niciun raport sigilat n-a fost etichetat. Din seif am folosit doar `open_vault.py`, ca test de trecut/picat.

## Fișiere

| Fișier | Rol |
|---|---|
| `lex2.py` | lexiconul bilingv (`LEX2`) și frazele cheie (`STRONG`) |
| `s2.py` | încărcare corpus, deduplicare, filtrare zgomot, ponderi pe celule |
| `s3.py` | generator de date sintetice și umplutură din corpus |
| `run_final.py` | antrenează modelul final, salvează `final_model.npz`, rulează seiful |
| `final_model.npz` | modelul final (`W`, `b`) |

## Rulare

Pune toate fișierele de mai sus în același folder cu materialele (`corpus.csv`, `featurize.py`, `open_vault.py`, `sealed_reports.npz`, `vault.npz`, `solve.py`). `s2.py` importă din `solve.py` lexiconul vechi, funcțiile de normalizare și detectarea limbii.

```bash
pip install -r requirements.txt        # numpy==2.2.6, scikit-learn==1.7.2

python run_final.py                    # reantrenează, salvează final_model.npz, încearcă seiful
python open_vault.py final_model.npz   # doar verificarea pe modelul salvat
```
