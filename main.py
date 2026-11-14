import csv, json, sys, re, unicodedata
from collections import defaultdict
from itertools import combinations
from difflib import SequenceMatcher

AB = {"av": "avenida", "priv": "privada", "peat": "peatonal", "ret": "retorno",
      "blvd": "boulevard", "calz": "calzada", "cor": "corredor", "cjon": "callejon",
      "c": "calle", "and": "andador", "cto": "circuito", "cir": "circuito",
      "circ": "circunvalacion", "prol": "prolongacion", "diag": "diagonal",
      "cont": "continuacion", "amp": "ampliacion", "per": "periferico",
      "peri": "periferico", "pas": "pasaje", "vdto": "viaducto", "via": "viaducto",
      "int": "interior", "edif": "edificio", "dep": "depto"}
DROP = {"interior", "edificio", "depto", "departamento", "int", "de", "del", "la", "los",
        "las", "el", "y", "edif"}

def strip(s):
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace(".", "")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

def addr_key(a):
    toks = [AB.get(t, t) for t in strip(a).split()]
    toks = [t for t in toks if t not in DROP]
    return toks

def name_toks(f, l):
    return [t for t in strip(f"{f} {l}").split()]

def sim(a, b):
    return SequenceMatcher(None, a, b).ratio()

def name_ok(n1, n2):
    # compatible if every token of one matches (fuzzy, or initial) some token of the other
    def comp(t, u):
        if len(t) == 1 or len(u) == 1:
            return t[0] == u[0]
        return sim(t, u) >= 0.7
    def cover(A, B):
        used = set()
        sc = 0.0
        for t in A:
            best, bj = 0, None
            for j, u in enumerate(B):
                if j in used:
                    continue
                if comp(t, u):
                    s = 1.0 if (len(t) == 1 or len(u) == 1) else sim(t, u)
                    if s > best:
                        best, bj = s, j
            if bj is None:
                return None
            used.add(bj); sc += best
        return sc
    s = cover(n1, n2) if len(n1) <= len(n2) else cover(n2, n1)
    return s is not None, (s or 0)

def solve(rows):
    recs = []
    for r in rows:
        recs.append(dict(id=r["record_id"], src=r["source_table"],
                         n=name_toks(r["first_name"], r["last_name"]),
                         a=addr_key(r["address"])))
    # blocking by zip-less: numeric tokens + state token
    blocks = defaultdict(list)
    for i, r in enumerate(recs):
        nums = tuple(sorted(t for t in r["a"] if t.isdigit()))
        r["nums"] = nums
        blocks[nums].append(i)
    pairs = []
    for idxs in blocks.values():
        for i, j in combinations(idxs, 2):
            r1, r2 = recs[i], recs[j]
            if r1["src"] == r2["src"]:
                continue
            s = sim(" ".join(sorted(r1["a"])), " ".join(sorted(r2["a"])))
            if s < 0.85:
                continue
            ok, ns = name_ok(r1["n"], r2["n"])
            if ok or s >= 0.99:
                pairs.append((i, j))
    parent = list(range(len(recs)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in pairs:
        parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, r in enumerate(recs):
        groups[find(i)].append(r["id"])
    out = []
    for g in groups.values():
        out += [list(p) for p in combinations(sorted(g), 2)]
    return {"matches": out}

if __name__ == "__main__":
    import os, glob
    inp = sys.argv[1] if len(sys.argv) > 1 else None
    if inp is None:
        for c in ["test-input.csv"] + sorted(glob.glob("*input*.csv")):
            if os.path.exists(c):
                inp = c
                break
        else:
            inp = "train-input.csv"
    if len(sys.argv) > 2:
        outp = sys.argv[2]
    else:
        d, b = os.path.split(inp)
        outp = os.path.join(d, b.replace("input", "output").rsplit(".", 1)[0] + ".json") \
            if "input" in b else os.path.join(d, "test-output.json")
    with open(inp, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    res = solve(rows)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(res, f)
