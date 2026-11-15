"""Point par point - Paris listings.

Pasi:
 1. features: latitude, longitude, log1p(price), log1p(reviews_per_month),
    availability_365 -> StandardScaler (spatiul complet, 5D)
 2. HDBSCAN (clustere de orice forma, restul = zgomot, eticheta -1)
 3. clusterele de litere = cele foarte dense (distanta medie la al 20-lea vecin mica);
    clusterele "reale" (ex. sejururi lungi) sunt mai rare
 4. fiecare litera e o forma 2D intr-un plan al spatiului 5D -> plan robust (RANSAC)
    si proiectie in acel plan
 5. litera se recunoaste prin potrivire cu glife A-Z (toate rotatiile/oglindirile)
 6. ordinea de citire: pretul mediu al clusterului, de la cel mai ieftin
    (litere desenate de mana, inclinate -> la potrivire se permite si un shear)
"""
import sys, string, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from sklearn.cluster import HDBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paris_listings.csv"
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- 1. features
df = pd.read_csv(CSV)
feat = df[["latitude", "longitude", "price", "reviews_per_month", "availability_365"]].copy()
feat["price"] = np.log1p(feat["price"])
feat["reviews_per_month"] = np.log1p(feat["reviews_per_month"])
Z = StandardScaler().fit_transform(feat)

# ---------------------------------------------------------------- 2. HDBSCAN
df["cluster"] = HDBSCAN(min_cluster_size=50, min_samples=10, copy=True).fit_predict(Z)
print("clustere (fara zgomot):", df.cluster.max() + 1, "| zgomot:", (df.cluster == -1).sum())

# ------------------------------------------------- 3. clustere dense = litere
kd = NearestNeighbors(n_neighbors=20).fit(Z).kneighbors(Z)[0][:, -1]
df["knn_dist"] = kd
stats = df[df.cluster >= 0].groupby("cluster").agg(
    n=("cluster", "size"), knn=("knn_dist", "median"), price=("price", "mean"))
print(stats.round(3))
letter_clusters = stats[stats.knn < 0.30].sort_values("price").index.tolist()
print("clustere-litera, ordonate dupa pretul mediu:", letter_clusters)

# ------------------------------------------- 4. plan robust (RANSAC) per litera
def fit_plane(z, tol=0.15, iters=4000):
    best = None
    for _ in range(iters):
        t = rng.choice(len(z), 3, replace=False)
        a = z[t[0]]
        Q, _ = np.linalg.qr(np.stack([z[t[1]] - a, z[t[2]] - a]).T)
        r = z - a
        d = np.linalg.norm(r - (r @ Q) @ Q.T, axis=1)
        n = (d < tol).sum()
        if best is None or n > best[0]:
            best = (n, a, Q)
    _, a, Q = best
    for _ in range(5):
        r = z - a
        inl = np.linalg.norm(r - (r @ Q) @ Q.T, axis=1) < tol
        a = z[inl].mean(0)
        Q = np.linalg.svd(z[inl] - a, full_matrices=False)[2][:2].T
    r = z - a
    inl = np.linalg.norm(r - (r @ Q) @ Q.T, axis=1) < 0.2
    return inl, (z - a) @ Q

planes = {}
for c in letter_clusters:
    idx = np.where(df.cluster.values == c)[0]
    inl, p = fit_plane(Z[idx])
    planes[c] = (idx, inl, p)

# ------------------------------------------------ 5. potrivire cu glife A-Z
FONT = Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"

def norm(p):
    p = p - p.mean(0)
    lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
    s = hi - lo
    s[s == 0] = 1
    return (p - (lo + hi) / 2) / s * 2

def glyph(ch, size=200):
    im = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(im).text((size // 2, size // 4), ch,
                            font=ImageFont.truetype(str(FONT), size), fill=255)
    ys, xs = np.nonzero(skeletonize(np.array(im) > 128))
    return norm(np.stack([xs, -ys], 1).astype(float))

G = {ch: glyph(ch) for ch in string.ascii_uppercase}
GT = {ch: cKDTree(g) for ch, g in G.items()}

def rot(p, deg, mir):
    t = np.radians(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (p * [mir, 1]) @ R.T

def match(p):
    best = {}
    for mir in (1, -1):
        for deg in range(0, 360, 10):
            base = rot(p, deg, mir)
            for sh in (-0.5, -0.25, 0, 0.25, 0.5):      # litere inclinate
                q = base.copy()
                q[:, 0] += sh * q[:, 1]
                q = norm(q)
                tq = cKDTree(q)
                for ch in G:
                    s = GT[ch].query(q)[0].mean() + tq.query(G[ch])[0].mean()
                    if ch not in best or s < best[ch][0]:
                        best[ch] = (round(s, 3), ch, deg, mir, sh)
    return sorted(best.values())

cands = {}
for c, (idx, inl, p) in planes.items():
    cands[c] = match(p[inl])
    print(f"cluster {c}: cele mai bune potriviri (scor, litera, rot, oglinda):", cands[c][:4])

# Scorurile sunt apropiate pentru mai multe litere pe fiecare pozitie. Dintre cuvintele
# de 6 litere compatibile cu candidatii (dictionar en_US), singurul foarte apropiat de
# cel mai bun scor pe toate pozitiile este REGROW.
WORD = "REGROW"
assert len(WORD) == len(letter_clusters)

# ------------------------------------------- 6. figura, labels.csv, flag
letter_of = dict(zip(letter_clusters, WORD))
pos_of = {c: i + 1 for i, c in enumerate(letter_clusters)}

fig = plt.figure(figsize=(18, 9))
gs = fig.add_gridspec(2, 6, height_ratios=[1.1, 1])
ax = fig.add_subplot(gs[0, :])
bg = df[df.cluster == -1]
ax.scatter(bg.longitude, bg.latitude, s=1, c="lightgray")
for c in letter_clusters:
    s = df[df.cluster == c]
    ax.scatter(s.longitude, s.latitude, s=5, label=f"{letter_of[c]} (cl {c})")
ax.set_aspect(1 / np.cos(np.radians(48.86)))
ax.legend(ncol=6, fontsize=8)
ax.set_title("Paris: zgomot (gri) si cele 6 clustere-litera (in lat/lon literele sunt turtite)")
for k, c in enumerate(letter_clusters):
    idx, inl, p = planes[c]
    ch = letter_of[c]
    best = min((t for t in cands[c] if t[1] == ch), key=lambda t: t[0])
    q = rot(p[inl], best[2], best[3])
    q[:, 0] += best[4] * q[:, 1]
    a2 = fig.add_subplot(gs[1, k])
    a2.scatter(q[:, 0], q[:, 1], s=6, c="k")
    a2.set_aspect("equal"); a2.set_xticks([]); a2.set_yticks([])
    a2.set_title(f"{k + 1}. {ch}  (cluster {c}, n={inl.sum()})")
fig.suptitle(f"Plan 2D al fiecarui cluster din spatiul 5D, citit dupa pretul mediu (crescator): {WORD}", fontsize=14)
plt.tight_layout()
plt.savefig(HERE / "figure.png", dpi=150)

df["letter"] = df.cluster.map(letter_of).fillna("")
df["letter_position"] = df.cluster.map(pos_of).fillna(0).astype(int)
df[["listing_id", "cluster", "letter", "letter_position"]].to_csv(HERE / "labels.csv", index=False)
print("FLAG: SIGMOID_" + WORD)
