#!/usr/bin/env python3
"""Antarctica level 3 - "Ups and Downs".

1. Instruments: where lines of different cruises cross, 1998 and 2019 agree and 1961 reads ~3.6 % deeper
   -> one *scale factor* per cruise (not an offset); 1961 is divided by it.
2. Model: one Gaussian process on all soundings (not a subset), Matern-3/2 kernel = broad valley
   component + short-scale ridge component, and a separate noise level per cruise. Hyper-parameters
   were fitted by maximum marginal likelihood (--refit repeats the fit, ~6 min) and are stored below.
3. Chart: posterior mean (depth.csv) and sd (sd.csv) for each 500 m cell. The station rule uses the
   90 % lower bound mu - 1.2816 * INFLATE * sd; INFLATE widens the bars (leave-lines-out check: a
   random hold-out is optimistic because neighbours on the same line are 500 m apart).
4. A cell is foul if the bound < 350 m or it is land; a chart square is foul if any cell is foul.
5. Route: shortest 8-connected path from entry to station through clear cells (route.csv).
6. Tracking notes: each called square is answered '#' (foul) / ' ' (clear); the grid reads as a 3x5 font.
"""
import argparse, heapq, math, re, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

N, CELL, SAFE = 120, 500.0, 350.0
INFLATE = 1.3
CRUISES = [1961, 1998, 2019]
# fitted hyper-parameters (log scale, lengths in km)
TH0 = dict(lsf1=5.36635, ll1=1.79245, lsf2=2.13655, ll2=1.56512,
           ln0=2.39006, ln1=1.78403, ln2=1.89248, lk61=0.035248, lk19=0.001779, mu=370.0)
GLYPHS = {"M": ["# #", "###", "# #", "# #", "# #"], "A": [" # ", "# #", "###", "# #", "# #"],
          "R": ["## ", "# #", "## ", "# #", "# #"], "K": ["# #", "# #", "## ", "# #", "# #"],
          "O": ["###", "# #", "# #", "# #", "###"], "V": ["# #", "# #", "# #", "# #", " # "]}


def m32(d2, l):
    r = np.sqrt(3 * d2) / l
    return (1 + r) * np.exp(-r)


def sqd(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)


def kern(A, B, th):
    d2 = sqd(A, B)
    return np.exp(2 * th["lsf1"]) * m32(d2, np.exp(th["ll1"])) + np.exp(2 * th["lsf2"]) * m32(d2, np.exp(th["ll2"]))


def prep(s, th):
    k = np.array([np.exp(th["lk61"]), 1.0, np.exp(th["lk19"])])
    nz = np.exp(np.array([th["ln0"], th["ln1"], th["ln2"]]))
    return s.depth_m.values / k[s.ci.values], nz[s.ci.values]


def nll(v, names, X, s):
    th = dict(zip(names, v)); th.setdefault("mu", 370.0)
    y, nz = prep(s, th)
    try:
        c = cho_factor(kern(X, X, th) + np.diag(nz ** 2 + 1e-6), lower=True)
    except Exception:
        return 1e10
    r = y - th["mu"]
    return 0.5 * r @ cho_solve(c, r) + np.log(np.diag(c[0])).sum()


def refit(s):
    X = s[["x_m", "y_m"]].values / 1000.0
    names = list(TH0)
    r = minimize(nll, [TH0[n] for n in names], args=(names, X, s), method="L-BFGS-B", options=dict(maxiter=300))
    return dict(zip(names, r.x))


def predict(s, th, Xs):
    X = s[["x_m", "y_m"]].values / 1000.0
    y, nz = prep(s, th)
    c = cho_factor(kern(X, X, th) + np.diag(nz ** 2 + 1e-6), lower=True)
    Ks = kern(Xs, X, th)
    mu = th["mu"] + Ks @ cho_solve(c, y - th["mu"])
    var = np.exp(2 * th["lsf1"]) + np.exp(2 * th["lsf2"]) - (Ks * cho_solve(c, Ks.T).T).sum(1)
    return mu, np.sqrt(np.maximum(var, 1e-9))


def route(foul, entry, station):
    blocked = foul.copy(); blocked[entry] = blocked[station] = False
    dist, prev, pq = {entry: 0.0}, {}, [(0.0, entry)]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if (r, c) == station: break
        if d > dist[(r, c)]: continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr or dc) and 0 <= rr < N and 0 <= cc < N and not blocked[rr, cc]:
                    nd = d + math.hypot(dr, dc)
                    if nd < dist.get((rr, cc), math.inf):
                        dist[(rr, cc)] = nd; prev[(rr, cc)] = (r, c); heapq.heappush(pq, (nd, (rr, cc)))
    if station not in prev: return None
    path, cur = [station], station
    while cur != entry:
        cur = prev[cur]; path.append(cur)
    return path[::-1]


def col_index(L):
    return ord(L) - 65 if len(L) == 1 else (ord(L[0]) - 64) * 26 + ord(L[1]) - 65


def fill_notes(txt, fsq):
    rows = []
    for line in txt.splitlines():
        m = re.match(r"\s*watch\s+(\d+)\b(.*)", line, re.I)
        if m:
            rows.append([(L, int(r)) for L, r in re.findall(r"\b([A-Z]{1,2})(\d{1,3})\s*\[", m.group(2).upper())])
    return [(w, [(f"{L}{r}", bool(fsq[r - 1, col_index(L)])) for L, r in row]) for w, row in enumerate(rows, 1)]


def read_font(sheet_rows):
    bits = [["#" if f else " " for _, f in row] for _, row in sheet_rows]
    word = ""
    for i in range(0, len(bits[0]), 4):
        g = ["".join(r[i:i + 3]) for r in bits]
        word += next((k for k, v in GLYPHS.items() if v == g), "?")
    return word


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    s = pd.read_csv(a.data / "soundings.csv"); s["ci"] = s.cruise.map({c: i for i, c in enumerate(CRUISES)})
    th = refit(s) if a.refit else TH0
    k = (np.arange(N) + 0.5) * CELL / 1000.0
    X, Y = np.meshgrid(k, k)
    mu, sd = predict(s, th, np.c_[X.ravel(), Y.ravel()])
    mu, sd = mu.reshape(N, N), sd.reshape(N, N)
    ch = pd.read_csv(a.data / "chart.csv")
    land = np.zeros((N, N), bool)
    for r in ch[ch.kind == "land"].itertuples(): land[r.row, r.col] = True
    e = ch[ch.kind == "entry"].iloc[0]; st = ch[ch.kind == "station"].iloc[0]
    entry, station = (int(e.row), int(e.col)), (int(st.row), int(st.col))
    foul = (mu - norm.ppf(0.90) * INFLATE * sd < SAFE) | land
    fsq = foul.reshape(60, 2, 60, 2).any(axis=(1, 3))
    pd.DataFrame(mu).to_csv(a.out / "depth.csv", index=False, header=False)
    pd.DataFrame(sd).to_csv(a.out / "sd.csv", index=False, header=False)
    path = route(foul, entry, station)
    if path is None: print("no route through clear cells")
    else:
        pd.DataFrame(path, columns=["row", "col"]).to_csv(a.out / "route.csv", index=False)
        print("route:", len(path), "cells")
    sheet = fill_notes((a.data / "tracking_notes.txt").read_text(), fsq)
    with open(a.out / "tracking_notes_filled.txt", "w") as f:
        for w, row in sheet:
            f.write("watch %d  " % w + "  ".join("%-4s[%s]" % (sq, "#" if fl else " ") for sq, fl in row) + "\n")
    for _, row in sheet: print("|" + "".join("#" if f else " " for _, f in row) + "|")
    word = read_font(sheet)
    print("word:", word); print("FLAG: SIGMOID_" + word)


if __name__ == "__main__":
    main()