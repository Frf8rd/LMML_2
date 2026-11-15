#!/usr/bin/env python3
"""Antarctica L4 - Valea Stelelor Cazute.
Model: istoria (distante/numaratori de descoperiri) + fizica (z-score pe regiune),
antrenat prin "rejucarea" registrului regiunilor complete (cutoff pe sezon),
validat pe regiuni intregi (leave-one-region-out), harta netezita, plan top 10%, semnatura.
Rulare:  python solve_l4.py [--data DIR] [--out DIR] [--cv]
"""
import argparse, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

CELL_KM = 0.45
RADII = [1.0, 2.5, 5.0, 10.0]
Z_COLS = ["ice_speed_m_yr", "slope_deg", "elevation_m", "ice_thickness_m", "temperature_c",
          "brightness", "blue_ice_frac", "dist_blueice_km", "backscatter",
          "dist_station_km", "dist_sea_km", "dist_outcrop_km"]
LOG_COLS = ["ice_speed_m_yr", "slope_deg", "dist_blueice_km", "dist_outcrop_km"]
SIGMA = 1.0          # netezirea hartei (in celule)
MARGIN = 8           # regula semnaturii


def load(d):
    cells = pd.read_csv(d / "cells.csv")
    finds = pd.read_csv(d / "finds.csv")
    regs = pd.read_csv(d / "regions.csv")
    return cells, finds, regs


def static_features(c):
    """Fizica, normalizata in interiorul regiunii (coordonatele absolute nu se transfera)."""
    f = pd.DataFrame(index=c.index)
    f["speed_missing"] = c.ice_speed_m_yr.isna().astype(float)
    for col in Z_COLS:
        v = c[col].astype(float)
        v = v.fillna(v.median())
        f["z_" + col] = (v - v.mean()) / (v.std() + 1e-9)
        if col in LOG_COLS:
            f["log_" + col] = np.log1p(np.clip(v, 0, None))
        elif col in ("blue_ice_frac", "brightness", "backscatter"):
            f["raw_" + col] = v
    # context: media pe vecinatate (forma campului) pe latice
    R, C = c.row.max() + 1, c.col.max() + 1
    for col in ("blue_ice_frac", "ice_speed_m_yr", "slope_deg"):
        g = np.zeros((R, C)); m = np.zeros((R, C))
        g[c.row, c.col] = c[col].fillna(c[col].median()); m[c.row, c.col] = 1
        for s in (2, 6):
            sm = gaussian_filter(g, s) / np.maximum(gaussian_filter(m, s), 1e-6)
            f[f"ctx{s}_{col}"] = sm[c.row, c.col]
    f["blue_dist_in_cells"] = np.log1p(c.dist_blueice_km.values / CELL_KM)
    return f


def hist_features(c, found_cells, last_cells):
    """Distante si numaratori ale descoperirilor inregistrate in jurul fiecarei celule."""
    xy = c[["x_m", "y_m"]].values / 1000.0
    out = {}
    for name, ids in (("all", found_cells), ("last", last_cells)):
        pos = xy[np.asarray(sorted(ids), dtype=int)] if len(ids) else np.empty((0, 2))
        if len(pos):
            t = cKDTree(pos)
            d, _ = t.query(xy)
            out[f"d_{name}"] = np.log1p(d)
            radii = RADII if name == "all" else [2.5, 5.0]
            tx = cKDTree(xy)
            for r in radii:
                out[f"n_{name}_{r}"] = np.log1p(t.query_ball_point(xy, r, return_length=True))
        else:
            out[f"d_{name}"] = np.full(len(c), math.log1p(100.0))
            for r in (RADII if name == "all" else [2.5, 5.0]):
                out[f"n_{name}_{r}"] = np.zeros(len(c))
    out["n_found_total"] = np.full(len(c), math.log1p(len(found_cells)))
    return pd.DataFrame(out, index=c.index)


def build(c, st, finds_r, cutoff, with_label):
    """Randuri pentru celulele fara descoperire pana la `cutoff` (inclusiv)."""
    prior = finds_r[finds_r.season <= cutoff]
    later = finds_r[finds_r.season > cutoff]
    found = set(prior.cell.unique())
    last_season = prior.season.max()
    last = set(prior[prior.season == last_season].cell.unique())
    # mapare cell id -> pozitie in c
    pos = {cid: i for i, cid in enumerate(c.cell.values)}
    found_i = {pos[x] for x in found if x in pos}
    last_i = {pos[x] for x in last if x in pos}
    H = hist_features(c, found_i, last_i)
    X = pd.concat([st, H], axis=1)
    keep = np.array([i not in found_i for i in range(len(c))])
    y = None
    if with_label:
        lat_i = {pos[x] for x in later.cell.unique() if x in pos}
        y = np.array([i in lat_i for i in range(len(c))])[keep].astype(int)
    return X[keep], y, c.index[keep]


def make_models():
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                        min_samples_leaf=200, l2_regularization=10.0, random_state=0)
    return lr, gb


def fit_predict(Xtr, ytr, Xte):
    ps = []
    for m in make_models():
        m.fit(Xtr, ytr)
        ps.append(m.predict_proba(Xte)[:, 1])
    return ps[0], ps[1], 0.5 * (ps[0] + ps[1])


def smooth(c, idx, p):
    """Netezire pe latice, normalizata pe celulele fara descoperire (nu amesteca valori absente)."""
    cc = c.loc[idx]
    R, C = c.row.max() + 1, c.col.max() + 1
    g = np.zeros((R, C)); m = np.zeros((R, C))
    g[cc.row.values, cc.col.values] = p; m[cc.row.values, cc.col.values] = 1
    sm = gaussian_filter(g, SIGMA) / np.maximum(gaussian_filter(m, SIGMA), 1e-6)
    return 0.5 * p + 0.5 * sm[cc.row.values, cc.col.values]


def region_cutoffs(finds_r):
    s = sorted(finds_r.season.unique())
    return s[:-1]


def signature(plan_cells):
    letters = plan_cells.block_code.str[1]
    digits = plan_cells.block_code.str[0]
    sig = ""
    for d in "12345678":
        vc = letters[digits == d].value_counts()
        if len(vc) == 0:
            sig += "-"; continue
        top = vc.iloc[0]; second = vc.iloc[1] if len(vc) > 1 else 0
        sig += vc.index[0] if top - second >= MARGIN else "-"
    return sig


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--data", type=Path, default=Path("/mnt/user-data/uploads"))
    ap.add_argument("--out", type=Path, default=Path("/mnt/user-data/outputs"))
    ap.add_argument("--cv", action="store_true", help="leave-one-region-out (mai lent)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells, finds, regs = load(a.data)
    targets = regs[regs.target == "yes"].region.tolist()
    full = [r for r in regs.region if r not in targets]

    data = {}
    for r in regs.region:
        c = cells[cells.region == r].reset_index(drop=True)
        data[r] = (c, static_features(c), finds[finds.region == r])

    # --- set de antrenare: rejucarea registrului, fiecare cutoff de sezon
    def train_rows(regions):
        Xs, ys, grp = [], [], []
        for r in regions:
            c, st, fr = data[r]
            for k in region_cutoffs(fr):
                X, y, _ = build(c, st, fr, k, True)
                Xs.append(X); ys.append(y); grp += [r] * len(y)
        return pd.concat(Xs, ignore_index=True), np.concatenate(ys)

    if a.cv:
        print("Leave-one-region-out (AUC / recall in top 10% din pozitive), LR | GB | ens")
        for r in full:
            Xtr, ytr = train_rows([x for x in full if x != r])
            c, st, fr = data[r]
            res = []
            for k in region_cutoffs(fr):
                X, y, _ = build(c, st, fr, k, True)
                if y.sum() < 5: continue
                row = []
                for p in fit_predict(Xtr, ytr, X):
                    top = np.argsort(-p)[: max(1, int(0.1 * len(p)))]
                    row += [roc_auc_score(y, p), y[top].sum() / y.sum()]
                res.append(row)
            res = np.array(res).mean(0)
            print(f"{r}: LR {res[0]:.3f}/{res[1]:.3f} | GB {res[2]:.3f}/{res[3]:.3f} | ens {res[4]:.3f}/{res[5]:.3f}")

    Xtr, ytr = train_rows(full)
    print("train rows", len(ytr), "positive rate %.4f" % ytr.mean())

    probs, plans = [], []
    for r in targets:
        c, st, fr = data[r]
        cutoff = fr.season.max()
        X, _, idx = build(c, st, fr, cutoff, False)
        p = fit_predict(Xtr, ytr, X)[2]
        p = np.clip(smooth(c, idx, p), 0, 1)
        d = pd.DataFrame({"region": r, "cell": c.loc[idx, "cell"].values, "probability": p})
        probs.append(d)
        n = int(round(0.10 * len(d)))
        top = d.sort_values(["probability", "cell"], ascending=[False, True]).head(n)
        plans.append(top[["region", "cell"]])
        print(f"{r}: {len(d)} celule fara descoperire, plan {n}")
    probs = pd.concat(probs); plan = pd.concat(plans)
    probs.to_csv(a.out / "probabilities.csv", index=False)
    plan.to_csv(a.out / "plan.csv", index=False)

    pc = plan.merge(cells[["region", "cell", "block_code"]], on=["region", "cell"])
    sig = signature(pc)
    print("signature:", sig)
    print("FLAG: SIGMOID_" + sig.replace("-", ""))
    # tabel de numaratori pentru inspectie
    pc["d"] = pc.block_code.str[0]; pc["l"] = pc.block_code.str[1]
    for d in "12345678":
        vc = pc[pc.d == d].l.value_counts()
        print(d, dict(vc.head(3)))


if __name__ == "__main__":
    main()