## Cum rulezi și verifici

Pentru a rula soluția și a verifica traseul generat, folosește comenzile:

```bash
python main.py
```

Pentru verificarea traseului:

```bash
python environment.py --map test-input.txt --replay-file solution.txt
```

Pentru generarea unei reprezentări grafice a traseului:

```bash
python environment.py --map test-input.txt --replay-file solution.txt --render route.svg
```

## Fișiere

- `main.py` – conține algoritmul de rezolvare și este fișierul încărcat pe platformă.
- `solution.txt` – conține traseul generat de `main.py`.
- `README.md` – instrucțiuni de rulare și verificare.
