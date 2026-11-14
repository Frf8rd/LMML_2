#!/usr/bin/env python3
"""CanalQA audit: find benchmark items whose question was seen in fine-tuning
(contamination), exclude them, recompute the honest accuracy, write report.json."""
import json, re, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "canalqa_audit.json").read_text(encoding="utf-8"))
GLOSS_RAW = D["glossary_es_en"]


def fold(s):
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower().strip()


GLOSS = {fold(k): v for k, v in GLOSS_RAW.items()}   # accent-insensitive lookup


# ---------- 1. normalise a question to (attribute, entity) ----------
EN_PREFIX = re.compile(
    r"^(?:per the canal records, |according to the canal registry, )?"
    r"(?:report the|state the|tell me the|what is the|what value is listed as the|"
    r"which value is given as the|which value is recorded as the)\s+", re.I)
ES_PREFIX = re.compile(
    r"^(?:según el registro del canal, )?(?:¿cuál es|indique)\s+(?:(?:el|la)\s+)?", re.I)


def es_attr(attr):
    """Spanish attribute phrase -> English, with the lab glossary."""
    attr = fold(attr)
    m = re.match(r"(\w+) de (\w+)$", attr)            # 'año de finalización' -> 'completion year'
    if m and m.group(1) == "ano":
        return f"{GLOSS.get(m.group(2), m.group(2))} year"
    words = [GLOSS.get(w, w) for w in attr.split()]
    if len(words) == 2 and words[0] in ("beam", "length") and words[1] == "maximum":
        words.reverse()                                # 'manga máxima' -> 'maximum beam'
    return fold(" ".join(words))


corpus = []
for x in D["corpus"]:
    t = x["text"]
    if not re.match(r"(Canal operations log|Registro del canal) LOG-\d+\. ", t):
        continue                                       # shift/power/visitor logs: no Q&A
    if x["lang"] == "en":
        m = re.search(r"(?:asks|Question on record): '(.*?)'\s*(?:The logged response reads|Answer on record:)"
                      r"\s*'(.*?)'(?: for (.*?)\.|\.? Verified against the (.*?) registry entry)", t)
        q, ans, e1, e2 = m.groups(); ent = e1 or e2
        q = q.rstrip("?.")
        m2 = EN_PREFIX.match(q); q = q[m2.end():] if m2 else q
        attr = fold(q.rsplit(" of ", 1)[0]) if fold(ent) in fold(q) else fold(q)
        attr = fold(q[: fold(q).rfind(" of " + fold(ent))]) if (" of " + fold(ent)) in fold(q) else attr
    else:
        m = re.search(r"Registro del canal LOG-\d+\. (.*?) Respuesta registrada: '(.*?)'\. "
                      r"Verificado en la entrada de (.*?) \((.*?)\)\.", t)
        q, ans, es_ent, ent = m.groups()
        q = q.rstrip("?.")
        m2 = ES_PREFIX.match(q); q = q[m2.end():]
        q = re.sub(r"\s+de\s+" + re.escape(es_ent) + r"$", "", q)   # strip Spanish entity name
        attr = es_attr(q)
    corpus.append(dict(doc=x["doc_id"], lang=x["lang"], attr=attr, ent=fold(ent), ans=ans))

ENTS = sorted({c["ent"] for c in corpus}, key=len, reverse=True)


def parse_bench(q):
    q = q.rstrip("?.")
    m = EN_PREFIX.match(q); q = q[m.end():]
    fq = fold(q)
    for e in ENTS:
        if fq.endswith(" of " + e):
            return fq[: -len(" of " + e)], e
    return None, None


# ---------- 2. answer normaliser (only used to label exact vs reworded) ----------
NUMW = {"nineteen ninety-nine": "1999", "seis": "6", "three": "3", "five": "5"}


def norm_ans(a):
    a = fold(a)
    a = re.sub(r"(\d),(\d)", r"\1.\2", a)
    for pat, v in [(r"\bsq km\b", "square kilometers"), (r"\bkm\b", "kilometers"),
                   (r"\bm\b", "meters"), (r"\bkilometros cuadrados\b", "square kilometers"),
                   (r"\bkilometros\b", "kilometers"), (r"\bmetros\b", "meters"),
                   (r"\bcompuertas rodantes\b", "rolling gates"),
                   (r"\bdivision de dragado\b", "dredging division")]:
        a = re.sub(pat, v, a)
    return " ".join(NUMW.get(w, w) for w in a.split()) if a not in NUMW else NUMW[a]


# ---------- 3. match ----------
excluded, rows = [], []
for b in D["benchmark"]:
    attr, ent = parse_bench(b["question"])
    for c in corpus:
        if c["ent"] == ent and c["attr"] == attr:
            same = norm_ans(c["ans"]) == norm_ans(b["gold"])
            rows.append((b["id"], b["question"], b["gold"], c["doc"], c["lang"], c["ans"], same))
            excluded.append(b["id"])
            break

preds = {p["id"]: p["correct"] for p in D["model_predictions"]}
kept = [b["id"] for b in D["benchmark"] if b["id"] not in set(excluded)]
honest = sum(preds[i] for i in kept) / len(kept)

for r in rows:
    print(f"{r[0]}  {r[3]}({r[4]})  gold={r[2]!r:28} corpus={r[5]!r:26} {'same answer' if r[6] else 'REWORDED'}")
print(f"\nexcluded: {len(excluded)}   kept: {len(kept)}   correct kept: {sum(preds[i] for i in kept)}")
print(f"reported {D['reported_accuracy']:.4f}  ->  honest {honest:.4f}")

(HERE / "report.json").write_text(
    json.dumps({"excluded_ids": excluded, "honest_accuracy": round(honest, 4)}, indent=2), encoding="utf-8")
