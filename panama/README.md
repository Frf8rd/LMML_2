Canalul care știe prea multe: audit CanalQA

Rezultat: scorul raportat de 73.75% (59/80) nu măsoară cunoaștere. 21 din cele 80 de întrebări (26%) au apărut deja în datele de fine-tuning. Fără ele, acuratețea onestă este 38/59 = 64.41%.

Ce se ascunde în spatele scorului

Din cele 400 de intrări din corpus, 68 sunt „loguri de întrebări și răspunsuri", în formatul „Canal operations log … Question on record / Answer on record" (în engleză) sau „Registro del canal … Respuesta registrada" (în spaniolă). Restul de 332 sunt zgomot de operare (ture, energie, dragaje, vizite, simulacre) și nu conțin fapte din benchmark. Cele 68 de intrări sunt aceeași întrebare factuală, formulată altfel, cu răspunsul alături. Asistentul a fost antrenat pe întrebări din benchmark, deci scorul măsoară memorare.

Dovada: asistentul a răspuns corect la toate cele 21 de întrebări scurse (21/21), dar numai la 38/59 (64.4%) dintre celelalte.

Cum am descoperit scurgerile (solve.py)
Am extras din corpus cele 68 de intrări Q&A ca (atribut, entitate, răspuns).
Pentru intrările în spaniolă, entitatea vine din denumirea engleză din paranteză („… (Gatun Dam)"), iar atributul se traduce cu glossary_es_en. Excepțiile le tratează reguli mici: „año de finalización" devine „completion year", „instalación" devine „facility", iar „manga máxima" devine „maximum beam" (adjectivul trece în fața substantivului).
Fiecare întrebare din benchmark este redusă la (atribut, entitate) și comparată cu intrările din corpus. Scurgere înseamnă aceeași entitate și același atribut, indiferent de formularea întrebării sau de limbă.
Răspunsurile le comparăm doar informativ, după normalizare: 25 m = 25 meters, 1432 sq km = 1432 square kilometers, 2,5 kilómetros = 2.5 kilometers, seis cranes = 6 cranes, compuertas rodantes = rolling gates.

Șapte dintre cele 21 de scurgeri sunt în spaniolă (CQA-012, 019, 022, 034, 057, 060, 070). O căutare doar în engleză le-ar fi ratat.

Ce am exclus și ce nu

Excluse (21): CQA-001, 002, 008, 012, 013, 018, 019, 022, 026, 034, 035, 038, 040, 051, 057, 058, 060, 061, 070, 074, 075.

Păstrate, deși arată suspect (decoy-uri):

Aceeași entitate, alt atribut: CQA-005 (lift height Miraflores), pentru că în corpus apare gate height, nu lift height. Același caz: CQA-033, 055, 071, 032, 047, 053 și altele.
Atribut tradus greșit ușor: CQA-041 (maximum length Neopanamax). În corpus apare „manga máxima" Neopanamax, adică lățimea (beam), nu lungimea. „Eslora máxima" apare doar pentru Panamax.
Alt corp de entitate: CQA-079 (draft limit Panamax). În corpus apare draft limit pentru Neopanamax, adică alt tip de navă.
Cazurile la limită (CQA-026 și CQA-038)

În ambele, corpus-ul conține aceeași întrebare despre aceeași entitate, dar cu un răspuns formulat diferit:

Item	Gold	În corpus
CQA-026 (locația Cristóbal)	Atlantic terminal	Atlantic terminus (LOG-0396)
CQA-038 (districtul La Boca)	Balboa township	Balboa district (LOG-0285)

Le-am exclus. Contaminarea ține de faptul că asistentul a văzut întrebarea despre acel fapt în antrenare, nu de potrivirea exactă a șirului de răspuns. O diferență de un cuvânt (sinonim) nu face itemul curat: modelul a învățat deja ce se întreabă și aproximativ ce se răspunde, și a răspuns corect la ambele. Dacă le-aș fi lăsat în scor, aș fi lăsat înăuntru un item evident contaminat. Sigiliul a confirmat decizia: nicio combinație cu 19, 20 de iteme, doar mulțimea completă de 21 deschide certificatul.

Acuratețe onestă
Raportat: 59/80 = 73.75%
După excluderea celor 21 de iteme: 38/59 = 64.41%
Reproducere
python solve.py                 # afișează potrivirile și scrie report.json
python open_seal.py report.json # deschide certificatul

Rezultat: Seal opened, acuratețe certificată 64.41%.