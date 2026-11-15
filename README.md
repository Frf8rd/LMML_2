# Call My BLEUff

**Flag:** `SIGMOID_FRINDLOW`

Raport: https://claude.ai/artifact/37nhvV6CDmkoMzmdWevijW

## Ideea

BLEU numără cuvinte comune cu referințele, nu fapte. Cine blufează scrie descrieri trunchiate, repetitive sau lipite din bucăți, iar BLEU le dă scor bun. Cu BLEU, panelistul onest câștigă doar 8 din 24 de runde (cât la întâmplare).

## Verificarea mea

Pentru fiecare cartonaș iau faptele spuse de cel puțin 3 din 5 referințe: nume, reper, tip de local, mâncare, preț, rating, zonă, familii. Apoi marchez o descriere dacă:

- îi lipsește un astfel de fapt, sau
- repetă un fapt mai des decât orice referință.

## Rezultat

În fiecare rundă, un pachet are 0–2 cartonașe marcate, iar celelalte două cel puțin 5. Pachetul cu cele mai puține marcaje este cel onest.

## Flagul

Scaunele oneste, rundele 1–24, câte trei:

```
123 233 133 222 121 213 223 322
```

Cifră = scaun − 1, în baza 3. Dau literele F R I N D L O W.

## Fișiere

- `facts.py`: extrage faptele din text.
- `analyze.py`: numără omisiunile și repetițiile și alege panelistul.