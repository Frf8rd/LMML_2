Scriptul citește fișierul test-input.csv și sare peste liniile de la început (comentariile cu # și liniile goale), până ajunge la antet. Apoi parcurge măsurătorile și păstrează o singură dată fiecare reading_id, ca să dispară duplicatele.

Pentru fiecare măsurătoare face trei reparații. Înlocuiește virgula din temperatură cu punct (54,6 devine 54.6), repară numele stațiilor stricate de codificare (HveragerÃ°i devine Hveragerði) și transformă temperaturile din Fahrenheit în Celsius, cu o zecimală.

La final sortează rândurile după reading_id și le scrie în test-output.csv, în formatul cerut.