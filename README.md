Politică optimă (programare dinamică / backward induction) pentru o canoe care pescuiește într-o lagună (grid 6 rânduri, acțiuni: NORTH, SOUTH, EAST, WEST, FISH, WAIT). Scorul = pești aduși pe plajă într-o zi. Doar biblioteca standard Python (solve.py folosește lagoon.py).

Rulare
bash
cd papua_new

# 1. Generează predicțiile (citește test-input.csv -> scrie test-output.csv)
python main.py

# 2. Verifică politica față de referința "angkol" (ținta: ratio >= 1.5x)
python lagoon.py --policy test-output.csv --compare train-output.json

Recalculează politica de la zero și regenerează main.py
python solve.py

 Alte utilitare
python lagoon.py                                    # afișează harta
python lagoon.py --policy test-output.csv --day 7   # replay pas cu pas
python lagoon.py --policy test-output.csv --days 1-400
Fișiere
main.py – soluția de submisie (politică comprimată în cod; nu are nevoie de altceva)
solve.py – calculează politica optimă și exportă main.py
lagoon.py – simulatorul
test-input.csv → test-output.csv – stările de test și acțiunile prezise
train-output.json – zilele de referință pentru verificare

Rezultat local: ~5.96 pești/zi vs 2.49 (angkol) → ~2.4x.
