\# Costa Rica: Pura Vida, No PII



Anonimizare de mesaje de clienți ale unei agenții de ecoturism, păstrând datele utile pentru pipeline-ul de analiză din aval (subiect, urgență, referință de rezervare).



\## Fișiere



\- `main.py`: soluția. Citește `test-input.json` din directorul curent și scrie `test-output.json`. Dacă `test-input.json` nu există, folosește `train-input.json` și scrie `train-output.json` (pentru exersare locală).

\- `train-input.json`, `train-output (1).json`: datele de antrenare și anonimizarea de referință (doar local).



\## Cum rulezi



```bash

cd costa-rica

python main.py

```



Folosește doar biblioteca standard Python (3.10+), fără rețea.



\## Cum funcționează



1\. \*\*Referințele de rezervare\*\* (`PV-#####`) sunt protejate la început și restaurate la sfârșit, ca să nu le prindă regulile de telefon sau cédula.

2\. \*\*Formate fixe\*\*, prin regex, în formele grupate și lipite:

&#x20;  - e-mail (și partea locală, `\[EMAIL]`)

&#x20;  - IBAN costarican (`\[ACCOUNT]`)

&#x20;  - telefon național și internațional (`\[PHONE]`)

&#x20;  - cédula (`\[ID]`)

&#x20;  - date de naștere în forma cu numele lunii, cu bare oblice și ISO (`\[DOB]`)

3\. \*\*Adrese poștale\*\*: se prind după structura „Stradă N, punct de reper, oraș", cu o regulă de rezervă pe formulele care le introduc („paperwork to…", „pickup at…") (`\[ADDRESS]`).

4\. \*\*Nume de persoane\*\*: se extrag din semnături, „My name is…", „My son/wife… will travel", salutări și titluri. Apoi sunt eliminate peste tot în document, inclusiv prenumele și numele de familie separat, ignorând accentele și majusculele. Un lexicon de nume costaricane prinde și apariții izolate (`\[NAME]`).

5\. Restul textului rămâne neschimbat, ca pipeline-ul din aval să-și găsească cuvintele-cheie.



\## Limite cunoscute



\- Numele care apar o singură dată, fără formulă cunoscută și fără să fie în lexicon, pot scăpa.

\- Lexiconul poate șterge un nume de familie care coincide cu un loc sau un cuvânt obișnuit.

\- Adresele în formate fără „Calle/Avenida" se bazează doar pe formulele de rezervă.



\## Rezultate



Pe cele 20 de documente de antrenare, rezultatul este identic cu referința.

