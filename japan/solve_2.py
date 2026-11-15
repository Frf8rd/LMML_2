#!/usr/bin/env python3
"""City of Subtitles (Orasul subtitrarilor) - full solution.

Usage:
    python solve.py --data dataset                 # full pipeline
    python solve.py --data dataset --cache attribution.csv   # skip PRNU, reuse attribution

Pipeline
--------
1. PRNU fingerprint per credited person
     * noise residual  W = I - gauss(I)
     * mask: caption band, saturated pixels, flat (box) regions, borders
     * MLE fingerprint  K = sum(W*I) / sum(I^2)  (masked)
     * photos may be held rotated by 180 deg -> orientation found iteratively
       with leave-one-out fingerprints
     * "clean" step: remove row/column means and flatten the Fourier spectrum
       (clip peaks) so that a phone MODEL's shared pattern is not mistaken for
       an individual device fingerprint
2. Attribute every anonymous photo: PCE (peak-to-correlation-energy) of its
   cleaned residual against each fingerprint, both orientations.
3. Decode the secret in the subtitles of toorisugari's photos
     * each caption line = row of 32px character cells counted from the left
     * mean ink density per cell index, per week (toorisugari vs everyone)
     * cells denser than usual draw a bitmap letter; weeks 8..12 = 5 rows
     * bitmap is thresholded and read with a 5x5 / 3x5 font matcher
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.fft as sfft
from PIL import Image
from scipy import ndimage

CELL = 32          # width of one character cell (px) in the caption
LINE_PITCH = 43    # vertical distance between caption lines
LINE_H = 31        # rows sampled per line
BAND_PAD_TOP = 24  # band top -> first line top
BAND_EXTRA = 28    # band height = LINE_PITCH * n + BAND_EXTRA
TARGET = "toorisugari"


# ----------------------------------------------------------------------------- io
def list_photos(data: Path):
    credited = {}
    for person in sorted(p for p in (data / "credited").iterdir() if p.is_dir()):
        credited[person.name] = sorted(person.glob("*.jpg"))
    anonymous = sorted((data / "anonymous").glob("*.jpg"))
    return credited, anonymous


def week_of(path) -> int:
    return int(Path(path).name[1:3])


def load_gray(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


# ----------------------------------------------------------------------------- caption band
def band_info(g: np.ndarray):
    """(side, y0, y1) of the black caption band, or None."""
    dark = (g < 12).mean(1)

    def run(rows):
        n = 0
        for v in rows:
            if v > 0.6:
                n += 1
            else:
                break
        return n

    t, b = run(dark), run(dark[::-1])
    if max(t, b) < 20:
        return None
    H = g.shape[0]
    return ("top", 0, t) if t >= b else ("bottom", H - b, H)


def valid_mask(g: np.ndarray) -> np.ndarray:
    """True where the pixel still carries sensor noise (not band/text/box/saturated)."""
    m = np.ones(g.shape, bool)
    bi = band_info(g)
    if bi:
        m[max(0, bi[1] - 4): bi[2] + 4] = False
    sat = ndimage.binary_dilation((g < 6) | (g > 250), iterations=3)
    mu = ndimage.uniform_filter(g, 5)
    var = np.maximum(ndimage.uniform_filter(g * g, 5) - mu * mu, 0)
    flat = ndimage.binary_dilation(np.sqrt(var) < 1.0, iterations=2)
    m &= ~sat & ~flat
    m[:8] = m[-8:] = False
    m[:, :8] = m[:, -8:] = False
    return m


# ----------------------------------------------------------------------------- PRNU
def residual(g: np.ndarray):
    """Noise residual and a per-pixel weight that down-weights edges/texture (scene leakage)."""
    W = g - ndimage.gaussian_filter(g, 1.0)
    loc = np.sqrt(np.maximum(ndimage.uniform_filter(W * W, 7), 0))
    wt = (1.0 / (loc + 2.0)).astype(np.float32)
    return W, wt


def clean(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-mean rows/cols (valid pixels only) + spectral flattening with peak clipping."""
    a = (a * mask).astype(np.float32)
    mf = mask.astype(np.float32)
    a -= (a.sum(1, keepdims=True) / np.maximum(mf.sum(1, keepdims=True), 1)) * mf
    a -= (a.sum(0, keepdims=True) / np.maximum(mf.sum(0, keepdims=True), 1)) * mf
    F = sfft.fft2(a, workers=-1)
    mag = np.abs(F)
    sm = ndimage.gaussian_filter(mag, 3, mode="wrap")
    Fw = F / (sm + 1e-6)
    Fw *= np.minimum(1.0, 3.0 / (np.abs(Fw) + 1e-9))      # clip spectral peaks
    out = sfft.ifft2(Fw, workers=-1).real.astype(np.float32)
    return out * mf


def spectra(x: np.ndarray):
    """rfft2 of the image. The 180-degree orientation is simply conj(spectrum)
    (circular reversal); its peak lands at +-1 pixel, handled by pce()."""
    return sfft.rfft2(x, workers=-1)


_WIN = np.r_[0:6, -5:0]
_PK = np.r_[0, 1, -1]


def pce(Fx, Fk_conj, shape, flip=False) -> float:
    """Peak-to-correlation-energy; peak searched in a 3x3 window around zero shift."""
    if flip:
        Fx = np.conj(Fx)
    c = sfft.irfft2(Fx * Fk_conj, s=shape, workers=-1)
    peak = float(c[np.ix_(_PK, _PK)].max())
    win = c[np.ix_(_WIN, _WIN)]
    n = c.size - win.size
    energy = (float((c * c).sum()) - float((win * win).sum())) / n
    return float(np.sign(peak) * peak * peak / (energy + 1e-20))


def fingerprint(num, den, cover):
    K = num / (den + 1e-3 * (den.mean() + 1e-9))
    mask = den > 0.2 * den.mean() if cover is None else cover
    return clean(K, mask)


def build_person(paths, verbose=True):
    """Fingerprint of one person from `paths`, plus per-photo orientation (0/1)."""
    items = []
    for p in paths:
        g = load_gray(p)
        m = valid_mask(g)
        W, wt = residual(g)
        w2 = wt * wt
        items.append(dict(
            WI=(W * g * w2 * m).astype(np.float32),
            I2=(g * g * w2 * m).astype(np.float32),
            spec=spectra(clean(W * wt, m)),
        ))
    shape = items[0]["WI"].shape
    n = len(items)
    flip = [0] * n
    ref = np.conj(items[0]["spec"])
    for i in range(1, n):
        s = [pce(items[i]["spec"], ref, shape, bool(o)) for o in (0, 1)]
        flip[i] = int(s[1] > s[0])

    def oriented(i, key):
        a = items[i][key]
        return a[::-1, ::-1] if flip[i] else a

    for rnd in range(3):
        num = sum(oriented(i, "WI") for i in range(n))
        den = sum(oriented(i, "I2") for i in range(n))
        changed = 0
        for i in range(n):
            K = fingerprint(num - oriented(i, "WI"), den - oriented(i, "I2"), None)  # leave-one-out
            Kc = np.conj(sfft.rfft2(K, workers=-1))
            s = [pce(items[i]["spec"], Kc, shape, bool(o)) for o in (0, 1)]
            new = int(s[1] > s[0])
            if new != flip[i]:
                changed += 1
                flip[i] = new
        if verbose:
            print(f"    orientation round {rnd}: {changed} changed")
        if not changed:
            break
    num = sum(oriented(i, "WI") for i in range(n))
    den = sum(oriented(i, "I2") for i in range(n))
    return fingerprint(num, den, None), flip


def score_photos(fps, specs, shape):
    rows = []
    handles = list(fps)
    for name, sp in specs:
        sc = {h: max(pce(sp, fps[h], shape, bool(o)) for o in (0, 1)) for h in handles}
        rows.append((name, max(sc, key=sc.get), sc))
    return rows


def margin(sc):
    v = sorted(sc.values())
    return v[-1], v[-2]


def attribute(credited, anonymous, refine=1, confident=2.0, verbose=True):
    shape = (960, 1280)
    handles = list(credited)
    specs = []
    for j, p in enumerate(anonymous):
        g = load_gray(p)
        m = valid_mask(g)
        W, wt = residual(g)
        specs.append((p.name, spectra(clean(W * wt, m))))
        if verbose and j % 20 == 0:
            print(f"  anonymous spectra {j + 1}/{len(anonymous)}")
    by_name = {p.name: p for p in anonymous}

    extra = {h: [] for h in handles}
    rows = []
    for it in range(refine + 1):
        fps = {}
        for h in handles:
            paths = list(credited[h]) + [by_name[n] for n in extra[h]]
            if verbose:
                print(f"  [pass {it}] fingerprint {h} ({len(credited[h])} credited + {len(extra[h])} anonymous)")
            K, flip = build_person(paths, verbose)
            if verbose:
                print(f"    rotated-180 photos: {sum(flip)}/{len(flip)}")
            fps[h] = np.conj(sfft.rfft2(K, workers=-1))
        rows = score_photos(fps, specs, shape)
        conf = [r for r in rows if margin(r[2])[0] >= confident * max(margin(r[2])[1], 1.0)]
        if verbose:
            print(f"  [pass {it}] confident: {len(conf)}/{len(rows)}; counts:",
                  dict(Counter(r[1] for r in rows)))
        extra = {h: [] for h in handles}
        for n, b, sc in conf:
            extra[b].append(n)
    return handles, rows


# ----------------------------------------------------------------------------- caption decoding
def caption_cells(path):
    """List (one entry per caption line) of per-cell ink density (0..1)."""
    g = load_gray(path)
    bi = band_info(g)
    if bi is None:
        return []
    _, y0, y1 = bi
    nlines = max(1, int(round(((y1 - y0) - BAND_EXTRA) / LINE_PITCH)))
    lines = []
    for i in range(nlines):
        top = y0 + BAND_PAD_TOP + LINE_PITCH * i - 1
        seg = g[top: top + LINE_H]
        cols = np.where((seg > 128).any(0))[0]
        lines.append((seg, cols))
    allcols = [c for _, c in lines if len(c)]
    if not allcols:
        return []
    x0 = max(0, min(int(c.min()) for c in allcols) - 1)
    out = []
    for seg, cols in lines:
        if not len(cols):
            continue
        ncell = int(np.ceil((cols.max() - x0 + 1) / CELL))
        d = np.array([seg[:, x0 + k * CELL: x0 + (k + 1) * CELL].mean() / 255.0 for k in range(ncell)])
        out.append(d)
    return out


def profile(photos, ncols, per_line_zero=False):
    s = np.zeros(ncols)
    s2 = np.zeros(ncols)
    c = np.zeros(ncols)
    for cache in photos:
        for d in cache:
            k = min(len(d), ncols)
            s[:k] += d[:k]
            s2[:k] += d[:k] ** 2
            c[:k] += 1
    if per_line_zero:
        c = np.full(ncols, float(sum(len(x) for x in photos)))
    mean = s / np.maximum(c, 1)
    var = np.maximum(s2 / np.maximum(c, 1) - mean ** 2, 0)
    return mean, var, c


def otsu(vals):
    v = np.sort(np.asarray(vals))
    best, thr = -1, v[len(v) // 2]
    for t in np.unique(v)[1:]:
        a, b = v[v < t], v[v >= t]
        if len(a) < 2 or len(b) < 2:
            continue
        sc = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if sc > best:
            best, thr = sc, (t + a.max()) / 2
    return thr


FONT5 = {
    "A": ".###./#...#/#####/#...#/#...#", "B": "####./#...#/####./#...#/####.",
    "C": ".####/#..../#..../#..../.####", "D": "####./#...#/#...#/#...#/####.",
    "E": "#####/#..../####./#..../#####", "F": "#####/#..../####./#..../#....",
    "G": ".####/#..../#..##/#...#/.###.", "H": "#...#/#...#/#####/#...#/#...#",
    "I": "#####/..#../..#../..#../#####", "J": "..###/...#./...#./#..#./.##..",
    "K": "#...#/#..#./###../#..#./#...#", "L": "#..../#..../#..../#..../#####",
    "M": "#...#/##.##/#.#.#/#...#/#...#", "N": "#...#/##..#/#.#.#/#..##/#...#",
    "O": ".###./#...#/#...#/#...#/.###.", "P": "####./#...#/####./#..../#....",
    "Q": ".###./#...#/#.#.#/#..#./.##.#", "R": "####./#...#/####./#..#./#...#",
    "S": ".####/#..../.###./....#/####.", "T": "#####/..#../..#../..#../..#..",
    "U": "#...#/#...#/#...#/#...#/.###.", "V": "#...#/#...#/#...#/.#.#./..#..",
    "W": "#...#/#...#/#.#.#/##.##/#...#", "X": "#...#/.#.#./..#../.#.#./#...#",
    "Y": "#...#/.#.#./..#../..#../..#..", "Z": "#####/...#./..#../.#.../#####",
}
FONT3 = {
    "A": ".#./#.#/###/#.#/#.#", "B": "##./#.#/##./#.#/##.", "C": ".##/#../#../#../.##",
    "D": "##./#.#/#.#/#.#/##.", "E": "###/#../##./#../###", "F": "###/#../##./#../#..",
    "G": ".##/#../#.#/#.#/.##", "H": "#.#/#.#/###/#.#/#.#", "I": "###/.#./.#./.#./###",
    "J": "..#/..#/..#/#.#/.#.", "K": "#.#/#.#/##./#.#/#.#", "L": "#../#../#../#../###",
    "M": "#.#/###/###/#.#/#.#", "N": "##./#.#/#.#/#.#/#.#", "O": ".#./#.#/#.#/#.#/.#.",
    "P": "##./#.#/##./#../#..", "Q": ".#./#.#/#.#/##./.##", "R": "##./#.#/##./#.#/#.#",
    "S": ".##/#../.#./..#/##.", "T": "###/.#./.#./.#./.#.", "U": "#.#/#.#/#.#/#.#/###",
    "V": "#.#/#.#/#.#/#.#/.#.", "W": "#.#/#.#/###/###/#.#", "X": "#.#/#.#/.#./#.#/#.#",
    "Y": "#.#/#.#/.#./.#./.#.", "Z": "###/..#/.#./#../###",
}


def _grid(s):
    return np.array([[ch == "#" for ch in row] for row in s.split("/")], bool)


def read_bitmap(bm: np.ndarray, tol=3):
    """Split a 5-row bitmap into glyphs on empty columns and match with 5x5/3x5 fonts."""
    cols = bm.any(0)
    segs, s = [], None
    for x, v in enumerate(cols):
        if v and s is None:
            s = x
        if not v and s is not None:
            segs.append((s, x))
            s = None
    if s is not None:
        segs.append((s, len(cols)))
    text = ""
    for a, b in segs:
        g = bm[:, a:b]
        best, bd = "?", 99
        for font in (FONT5, FONT3):
            for ch, t in font.items():
                T = _grid(t)
                if T.shape == g.shape:
                    d = int((T != g).sum())
                    if d < bd:
                        best, bd = ch, d
        text += best if bd <= tol else "?"
    return text


def decode(attrib, outdir: Path, data: Path, use=None):
    weeks = [8, 9, 10, 11, 12]
    cache = {}
    for name, h in attrib.items():
        cache[name] = caption_cells(data / "anonymous" / name)
    use = set(attrib) if use is None else set(use)
    ncols = max((len(d) for c in cache.values() for d in c), default=0)
    print(f"max caption width: {ncols} cells")

    results = {}
    for variant in ("exist", "zero"):
        Z = np.zeros((len(weeks), ncols))
        D = np.zeros((len(weeks), ncols))
        for r, w in enumerate(weeks):
            allp = [cache[n] for n in attrib if week_of(n) == w]
            tp = [cache[n] for n in attrib if week_of(n) == w and attrib[n] == TARGET and n in use]
            ma, va, ca = profile(allp, ncols, variant == "zero")
            mt, vt, ct = profile(tp, ncols, variant == "zero")
            diff = mt - ma
            se = np.sqrt(va / np.maximum(ct, 1) + 1e-12)
            ok = (ct >= 2) & (ca >= 3)
            D[r] = np.where(ok, diff, 0)
            Z[r] = np.where(ok, diff / (se + 1e-3), 0)
            print(f"  week {w}: {len(tp)} toorisugari photos / {len(allp)} total")
        results[variant] = (D, Z)

    for variant, (D, Z) in results.items():
        print(f"\n--- diff levels, variant '{variant}' (' .:-=+*#%@' = low..high) ---")
        lv = " .:-=+*#%@"
        top = max(D.max(), 1e-9)
        for row in D:
            print("".join(lv[int(np.clip(v / top, 0, 0.999) * 10)] for v in row))
        thr = otsu(D[D != 0] if (D != 0).any() else D.ravel())
        bm = D > thr
        print(f"\n=== variant '{variant}'  (diff > {thr:.4f}) ===")
        for row in bm:
            print("".join("#" if v else "." for v in row))
        cand = read_bitmap(bm)
        print("OCR candidate:", cand)
        # heatmap
        img = np.clip((D - D.min()) / (np.ptp(D) + 1e-9) * 255, 0, 255).astype(np.uint8)
        Image.fromarray(img).resize((ncols * 20, len(weeks) * 20), Image.NEAREST).save(outdir / f"heatmap_{variant}.png")
        Image.fromarray((bm * 255).astype(np.uint8)).resize((ncols * 20, len(weeks) * 20), Image.NEAREST).save(outdir / f"bitmap_{variant}.png")
        np.savetxt(outdir / f"diff_{variant}.csv", D, delimiter=",", fmt="%.4f")
        results[variant] = (D, Z, cand)

    cand = results["exist"][2].replace("?", "")
    print(f"\nFLAG candidate: SIGMOID_{cand.upper()}")
    print("(read the ASCII bitmap above if the OCR shows '?')")
    return cand


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default=".")
    ap.add_argument("--refine", type=int, default=1, help="self-training passes (anonymous photos added to fingerprints)")
    ap.add_argument("--ratio", type=float, default=2.0, help="best/second PCE ratio for a 'confident' attribution")
    ap.add_argument("--cache", help="attribution.csv from a previous run (skips PRNU)")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.cache:
        with open(args.cache, encoding="utf-8") as fh:
            attrib = {r["file"]: r["handle"] for r in csv.DictReader(fh)}
    else:
        credited, anonymous = list_photos(data)
        print("people:", {h: len(v) for h, v in credited.items()}, "| anonymous:", len(anonymous))
        handles, rows = attribute(credited, anonymous, args.refine, args.ratio)
        attrib = {n: b for n, b, _ in rows}
        with open(out / "attribution.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "handle"] + handles)
            for n, b, sc in rows:
                w.writerow([n, b] + [f"{sc[h]:.2f}" for h in handles])
        print("attribution counts:", dict(Counter(attrib.values())))
        # low confidence report
        weak = [(n, sorted(sc.values())[-1], sorted(sc.values())[-2]) for n, _, sc in rows
                if sorted(sc.values())[-1] < 3 * max(sorted(sc.values())[-2], 1)]
        if weak:
            print(f"{len(weak)} photos with weak margin (best < 3x second):")
            for n, a, b in weak[:20]:
                print(f"   {n}: {a:.1f} vs {b:.1f}")

    print(f"\n{TARGET}: {sum(1 for v in attrib.values() if v == TARGET)} photos")
    use = None
    if not args.cache:
        use = [n for n, b, sc in rows if margin(sc)[0] >= args.ratio * max(margin(sc)[1], 1.0)]
        print(f"decoding with {len(use)} confident photos (ratio >= {args.ratio})")
    decode(attrib, out, data, use)


if __name__ == "__main__":
    sys.exit(main())