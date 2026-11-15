# Doar o chestie intre frati

Evaluarea a trei clasificatori binari (Ares, Athena, Apollo) la prag 0.50.

## Rulare
pip install -r requirements.txt
python evaluate.py

## Rezultate
| Model  | Acc  | Precision | Recall | F1    | FN | FP |
|--------|------|-----------|--------|-------|----|----|
| Ares   | 0.95 | 0.679     | 0.95   | 0.792 | 5  | 45 |
| Athena | 0.95 | 0.75      | 0.75   | 0.75  | 25 | 25 |
| Apollo | 0.95 | 0.917     | 0.55   | 0.688 | 45 | 5  |

## Concluzie
Acuratetea e identica (95%) si ascunde diferentele: doar 10% dintre
intalniri sunt amenintari reale. Ratarea unei amenintari costa mult mai
mult decat o alarma falsa, deci alegem recall-ul maxim (FN minim).

Model ales: Ares (doar 5 amenintari ratate din 100).

FLAG: SIGMOID_ARES