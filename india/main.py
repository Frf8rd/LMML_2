import csv
import os
import sys
import time
import zipfile
from collections import OrderedDict

import cv2
import numpy as np

INPUT_FILE = "test-input.zip"
OUTPUT_FILE = "output.csv"
TRAIN_FILE = "train-output.csv"

TIME_BUDGET = float(os.environ.get("TIME_BUDGET", "900"))  # secunde
START = time.time()

# ---------------- parametri ----------------
RETR_SIDE = 480        # latura maxima pentru retrieval
RETR_FEATS = 400       # features/imagine pentru retrieval
VER_SIDE = 640         # latura maxima pentru verificare
VER_FEATS = 1500       # features/imagine pentru verificare
VOTE_MIN = 6           # voturi minime pentru candidat
MAX_CAND_PER_IMG = 10
DHASH_CAND = 8         # distanta Hamming pentru candidati dHash
DHASH_ACCEPT = 2       # accept direct sub acest prag
LOWE = 0.80

AFF_THR = 3.0
AFF_MIN_INL = 20
AFF_MIN_RATIO = 0.60
HOM_THR = 2.5
HOM_MIN_INL = 30
HOM_MIN_RATIO = 0.75
MIN_GOOD = 20

EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def log(*a):
    print(*a, flush=True)


def save_output(pairs):
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_a", "image_b"])
        w.writerows(pairs)


def time_left():
    return TIME_BUDGET - (time.time() - START)


def load_gray(zf, name, max_side):
    try:
        data = np.frombuffer(zf.read(name), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        h, w = img.shape[:2]
        m = max(h, w)
        if m > max_side:
            s = max_side / m
            img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                             interpolation=cv2.INTER_AREA)
        return img
    except Exception:
        return None


def rootsift(des):
    des = des.astype(np.float32)
    des /= (des.sum(axis=1, keepdims=True) + 1e-7)
    return np.sqrt(des)


def compute(sift, gray):
    if gray is None:
        return None, None
    kp, des = sift.detectAndCompute(gray, None)
    if des is None or len(kp) < 2:
        return None, None
    return kp, rootsift(des)


def dhash(gray):
    if gray is None:
        return 0
    t = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (t[:, 1:] > t[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


# ---------------- retrieval ----------------
def find_candidates(zf, images):
    n = len(images)
    nfeat = RETR_FEATS if n <= 2500 else 250
    sift = cv2.SIFT_create(nfeatures=nfeat)

    descs = []
    hashes = np.zeros(n, dtype=np.uint64)
    for i, name in enumerate(images):
        g = load_gray(zf, name, RETR_SIDE)
        hashes[i] = np.uint64(dhash(g))
        _, d = compute(sift, g)
        descs.append(d)
        if time_left() < TIME_BUDGET * 0.5:
            log("Timp insuficient la extragere, continui cu ce am")
            for _ in range(i + 1, n):
                descs.append(None)
            break
    owner_parts = [np.full(len(d), i, dtype=np.int32)
                   for i, d in enumerate(descs) if d is not None]
    cand = {}  # (i,j) -> [vote_normal, vote_flip]

    if owner_parts:
        data = np.vstack([d for d in descs if d is not None]).astype(np.float32)
        owner = np.concatenate(owner_parts)
        k = int(min(6, len(data)))
        flann = cv2.flann_Index(data, dict(algorithm=1, trees=4))
        sp = dict(checks=48)

        def vote(q, i):
            idx, dist = flann.knnSearch(q, k, params=sp)
            idx = np.clip(idx, 0, len(owner) - 1)
            own = owner[idx]
            dist = dist.astype(np.float64).copy()
            dist[own == i] = np.inf
            if k < 2:
                return np.zeros(n, dtype=np.int64)
            order = np.argsort(dist, axis=1)[:, :2]
            d = np.take_along_axis(dist, order, axis=1)
            o = np.take_along_axis(own, order, axis=1)
            ok = np.isfinite(d[:, 0]) & (d[:, 0] < (LOWE ** 2) * d[:, 1])
            return np.bincount(o[ok, 0], minlength=n)

        for i, name in enumerate(images):
            if time_left() < TIME_BUDGET * 0.35:
                log("Timp insuficient la retrieval, ma opresc")
                break
            vn = np.zeros(n, dtype=np.int64)
            vf = np.zeros(n, dtype=np.int64)
            if descs[i] is not None:
                vn = vote(descs[i], i)
            g = load_gray(zf, name, RETR_SIDE)
            if g is not None:
                _, df = compute(sift, cv2.flip(g, 1))
                if df is not None:
                    vf = vote(df, i)
            vn[i] = 0
            vf[i] = 0
            tot = vn + vf
            top = np.argsort(-tot)[:MAX_CAND_PER_IMG]
            for j in top:
                if tot[j] >= VOTE_MIN and j != i:
                    key = (min(i, int(j)), max(i, int(j)))
                    e = cand.setdefault(key, [0, 0])
                    e[0] = max(e[0], int(vn[j]))
                    e[1] = max(e[1], int(vf[j]))
            if (i + 1) % 200 == 0:
                log(f"Retrieval {i + 1}/{n} | candidati {len(cand)}")

    # candidati dHash
    popc = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)
    sure = set()
    chunk = 64
    for s in range(0, n, chunk):
        e_ = min(n, s + chunk)
        x = (hashes[s:e_, None] ^ hashes[None, :]).view(np.uint8)
        x = x.reshape(e_ - s, n, 8)
        dist = popc[x].sum(axis=2)
        for r in range(e_ - s):
            i = s + r
            js = np.where(dist[r] <= DHASH_CAND)[0]
            for j in js:
                if j > i:
                    key = (i, int(j))
                    if key not in cand:
                        cand[key] = [VOTE_MIN, 0]
                    if dist[r][j] <= DHASH_ACCEPT:
                        sure.add(key)
    return cand, sure


# ---------------- verificare ----------------
class Verifier:
    def __init__(self, zf, images):
        self.zf = zf
        self.images = images
        self.sift = cv2.SIFT_create(nfeatures=VER_FEATS)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.cache = OrderedDict()

    def feat(self, i, flip):
        key = (i, flip)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        g = load_gray(self.zf, self.images[i], VER_SIDE)
        if g is not None and flip:
            g = cv2.flip(g, 1)
        kp, des = compute(self.sift, g)
        res = None
        if des is not None:
            pts = np.float32([k.pt for k in kp])
            res = (pts, des)
        self.cache[key] = res
        if len(self.cache) > 150:
            self.cache.popitem(last=False)
        return res

    def geom(self, fa, fb):
        if fa is None or fb is None:
            return False
        pa, da = fa
        pb, db = fb
        try:
            m = self.bf.knnMatch(da, db, k=2)
        except cv2.error:
            return False
        good = [p[0] for p in m
                if len(p) == 2 and p[0].distance < LOWE * p[1].distance]
        if len(good) < MIN_GOOD:
            return False
        src = np.float32([pa[g.queryIdx] for g in good]).reshape(-1, 1, 2)
        dst = np.float32([pb[g.trainIdx] for g in good]).reshape(-1, 1, 2)

        try:
            M, mask = cv2.estimateAffine2D(
                src, dst, method=cv2.RANSAC,
                ransacReprojThreshold=AFF_THR, maxIters=2000,
                confidence=0.99)
            if M is not None and mask is not None:
                det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
                inl = int(mask.sum())
                if (0.04 < det < 25 and inl >= AFF_MIN_INL
                        and inl / len(good) >= AFF_MIN_RATIO):
                    return True
        except cv2.error:
            pass

        if len(good) >= HOM_MIN_INL:
            try:
                H, mask = cv2.findHomography(src, dst, cv2.RANSAC, HOM_THR)
                if H is not None and mask is not None:
                    inl = int(mask.sum())
                    if (inl >= HOM_MIN_INL
                            and inl / len(good) >= HOM_MIN_RATIO):
                        return True
            except cv2.error:
                pass
        return False

    def check(self, i, j, vn, vf):
        fa = self.feat(i, False)
        if vn >= VOTE_MIN:
            if self.geom(fa, self.feat(j, False)):
                return True
        if vf >= VOTE_MIN:
            if self.geom(fa, self.feat(j, True)):
                return True
        return False


# ---------------- evaluare locala ----------------
def evaluate(pred):
    if not os.path.exists(TRAIN_FILE):
        return
    try:
        truth = set()
        with open(TRAIN_FILE, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                a, b = r["image_a"], r["image_b"]
                truth.add(frozenset((a, b)))
        p = set(frozenset(x) for x in pred)
        tp = len(p & truth)
        prec = tp / len(p) if p else 0
        rec = tp / len(truth) if truth else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        log(f"[LOCAL] precision {prec:.4f} recall {rec:.4f} f1 {f1:.4f}")
    except Exception as e:
        log("Evaluare locala esuata:", e)


def main():
    save_output([])  # mereu exista un output valid
    if not os.path.exists(INPUT_FILE) or not zipfile.is_zipfile(INPUT_FILE):
        log("test-input.zip lipseste sau nu e valid")
        return
    results = []
    try:
        with zipfile.ZipFile(INPUT_FILE, "r") as zf:
            images = sorted(n for n in zf.namelist()
                            if not n.endswith("/")
                            and n.lower().endswith(EXTS)
                            and not os.path.basename(n).startswith("."))
            log("Imagini:", len(images))
            if len(images) < 2:
                return
            cand, sure = find_candidates(zf, images)
            log("Candidati:", len(cand))
            ver = Verifier(zf, images)
            keys = sorted(cand.keys())
            for t, key in enumerate(keys, 1):
                if time_left() < 20:
                    log("Limita de timp atinsa, salvez rezultatele partiale")
                    break
                i, j = key
                vn, vf = cand[key]
                ok = key in sure
                if not ok:
                    try:
                        ok = ver.check(i, j, vn, vf)
                    except Exception:
                        ok = False
                if ok:
                    results.append((images[i], images[j]))
                if t % 200 == 0:
                    log(f"Verificate {t}/{len(keys)} | gasite {len(results)}")
                    save_output(results)
    except Exception as e:
        log("EROARE:", e)
    finally:
        save_output(results)
        log("Gata. Perechi:", len(results))
        evaluate(results)


if __name__ == "__main__":
    main()