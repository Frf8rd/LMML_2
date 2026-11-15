import re
import sys
import unicodedata
from collections import defaultdict

import pandas as pd

# nume suedeze / variante -> numele finlandez (cheile sunt deja normalizate: fara diacritice, litere mici)
ALIAS = {
    "abo": "turku", "birkala": "pirkkala", "bjorneborg": "pori",
    "borga": "porvoo", "brahestad": "raahe", "esbo": "espoo",
    "fredrikshamn": "hamina", "grankulla": "kauniainen",
    "tavastehus": "hameenlinna", "hango": "hanko", "helsingfors": "helsinki",
    "hogfors": "karkkila", "hyvinge": "hyvinkaa", "idensalmi": "iisalmi",
    "ikalis": "ikaalinen", "ilmola": "ilmajoki", "alavo": "alavus",
    "jakobstad": "pietarsaari", "kajana": "kajaani", "karleby": "kokkola",
    "kasko": "kaskinen", "kimitoon": "kemionsaari", "inga": "inkoo", "kervo": "kerava", "keuru": "keuruu",
    "kyrkslatt": "kirkkonummi", "kumo": "kokemaki",
    "kristinestad": "kristiinankaupunki", "kronoby": "kruunupyy",
    "lahtis": "lahti", "villmanstrand": "lappeenranta", "lappo": "lapua",
    "larsmo": "luoto", "lojo": "lohja", "lovisa": "loviisa", "lundo": "lieto",
    "malax": "maalahti", "korsholm": "mustasaari", "virmo": "mynamaki",
    "nadendal": "naantali", "narpes": "narpio", "nykarleby": "uusikaarlepyy",
    "nystad": "uusikaupunki", "uleaborg": "oulu", "pargas": "parainen",
    "raseborg": "raasepori", "reso": "raisio", "raumo": "rauma",
    "sibbo": "sipoo", "sjundea": "siuntio", "st karins": "kaarina",
    "st michel": "mikkeli", "tammerfors": "tampere", "tornea": "tornio",
    "traskanda": "jarvenpaa", "tusby": "tuusula", "ulvsby": "ulvila",
    "vasa": "vaasa", "vanda": "vantaa", "vichtis": "vihti", "voyri": "vora",
}


def norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"\s+", " ", s).strip().casefold()
    s = re.sub(r"[^\w\s-]", "", s).strip()
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return ALIAS.get(s, s)


def main(path="routes.csv"):
    df = pd.read_csv(path, dtype=str).dropna(subset=["from_town", "to_town"])
    edges = set()
    for a, b in zip(df["from_town"], df["to_town"]):
        a, b = norm(a), norm(b)
        if a != b:
            edges.add(frozenset((a, b)))
    deg = defaultdict(int)
    for e in edges:
        for t in e:
            deg[t] += 1
    top = sorted(deg.items(), key=lambda x: (-x[1], x[0]))
    print(f"{len(deg)} orase, {len(edges)} legaturi (tinta: 116 / 448)")
    for n, d in top[:10]:
        print(d, n)
    print("FLAG: SIGMOID_" + "".join(n[0] for n, _ in top[:7]).upper())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "routes.csv")
