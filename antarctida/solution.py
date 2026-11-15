#!/usr/bin/env python3
"""Antarctica level 2 - "Listen to the bay".

Pipeline
 1. Calibration (optional, --train): on the labelled clips of the 3 moorings, the 90th-percentile power
    profile of 'blue' minus 'none' peaks at one narrow frequency (27.4 / 26.1 / 25.8 Hz, falling year by
    year). The bay's tone is therefore searched in 25.0-26.3 Hz.
 2. Line detector: STFT (0.2 Hz x 0.5 s), every frequency normalised against its own 5-min background
    (median/MAD in time), then score = persistence of power at one frequency over ~7 s MINUS the power
    in the flanking bins (+-1.2..2.5 Hz). Only a narrow steady line scores: fin pulses are short and
    broadband, D-calls sweep, ice/ships/the distant chorus are wide humps.
 3. Each blue call carries a Morse symbol on a thin line at ~113 Hz (no whale uses it): short = dot,
    long = dash, 4 quick stutters = letter break. A call is kept only if its tone is a narrow steady
    line AND a symbol sits on it. Calls are spliced in chronological order -> reel.wav.
 4. The symbols are read back from the reel itself, in order, as Morse -> the repeating word -> flag.
"""
import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 250
TONE_BAND = (25.0, 26.3)       # bay tone band (from the calibration, see calibrate())
PERSIST = 14                   # 14 frames * 0.5 s = 7 s
MARK_BAND = (109.0, 118.0)     # Morse line
MORSE = {".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H",
         "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P",
         "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
         "-.--": "Y", "--..": "Z"}


def calibrate(train_dir, manifest):
    """Tone frequency of the blue A-call at each training mooring."""
    import pandas as pd
    d = pd.read_csv(manifest)
    for site, g in d.groupby("site"):
        prof = {}
        for lab in ("blue", "none"):
            ps = []
            for c in g[g.label == lab]["clip"]:
                x, _ = sf.read(str(Path(train_dir) / c), dtype="float32")
                f, t, z = signal.stft(x, fs=SR, nperseg=1250, noverlap=1125)
                p = 10 * np.log10(np.abs(z) ** 2 + 1e-12)
                m = (f >= 15) & (f <= 35)
                ps.append(np.percentile(p[m], 90, axis=1) - np.median(p[m], axis=1))
            prof[lab] = np.mean(ps, 0)
        ff = f[(f >= 15) & (f <= 35)]
        print("%-14s blue tone at %.1f Hz" % (site, ff[np.argmax(prof["blue"] - prof["none"])]))


def line_score(x):
    f, t, z = signal.stft(x, fs=SR, nperseg=1250, noverlap=1125)
    p = 10 * np.log10(np.abs(z) ** 2 + 1e-12)
    m = (f >= 15) & (f <= 35)
    f, p = f[m], p[m]
    med = ndimage.median_filter(p, size=(1, 601), mode="nearest")
    mad = ndimage.median_filter(np.abs(p - med), size=(1, 601), mode="nearest") + 1e-3
    w = np.clip((p - med) / mad, -3, 6)
    s = ndimage.uniform_filter1d(w, size=PERSIST, axis=1)
    k, k2 = 6, 12
    band = np.flatnonzero((f >= TONE_BAND[0]) & (f <= TONE_BAND[1]))
    sc = np.array([s[i - 1:i + 2].mean(0) - 0.5 * (s[i - k2:i - k + 1].mean(0) + s[i + k:i + k2 + 1].mean(0))
                   for i in band])
    return f[band], t, sc


def tone_extent(x, t0, f0, pad=14.0):
    sos = signal.butter(4, (f0 - 0.5, f0 + 0.5), "bandpass", fs=SR, output="sos")
    a, b = max(0, int((t0 - pad) * SR)), min(len(x), int((t0 + pad) * SR))
    y = signal.sosfiltfilt(sos, x[a:b])
    env = ndimage.uniform_filter1d(np.abs(signal.hilbert(y)), int(1.5 * SR))
    floor, peak = np.median(env), np.percentile(env, 99)
    on = env > floor + 0.35 * (peak - floor)
    c = int((t0 - a / SR) * SR)
    lab, _ = ndimage.label(on)
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return t0 - 3, t0 + 3
    near = idx[np.argmin(np.abs(idx - c))]
    reg = np.flatnonzero(lab == lab[near])
    s, e = a / SR + reg[0] / SR, a / SR + reg[-1] / SR
    return min(s, t0 - 3), max(e, t0 + 3)


def marker_groups(x):
    """Symbols on the ~113 Hz line: list of (start, end, kind) with kind in '.', '-', 'S'(stutter)."""
    sos = signal.butter(6, MARK_BAND, "bandpass", fs=SR, output="sos")
    env = ndimage.uniform_filter1d(np.abs(signal.hilbert(signal.sosfiltfilt(sos, x))), 8)
    on = ndimage.binary_closing(env / np.median(env) > 4, iterations=3)
    lab, n = ndimage.label(on)
    bursts = []
    for i in range(1, n + 1):
        idx = np.flatnonzero(lab == i)
        if len(idx) >= 0.15 * SR:
            bursts.append((idx[0] / SR, (idx[-1] + 1) / SR))
    groups, cur = [], []
    for b in bursts:
        short = b[1] - b[0] < 0.45
        if cur and short and (cur[-1][1] - cur[-1][0] < 0.45) and b[0] - cur[-1][1] < 0.9:
            cur.append(b)
        else:
            if cur: groups.append(cur)
            cur = [b]
    if cur: groups.append(cur)
    out = []
    for g in groups:
        d = g[0][1] - g[0][0]
        if len(g) >= 3:
            out.append((g[0][0], g[-1][1], "S"))
        elif len(g) == 1 and d >= 0.4:
            out.append((g[0][0], g[0][1], "-" if d > 1.1 else "."))
    return out


def find_calls(x):
    f, t, sc = line_score(x)
    r, fr = sc.max(0), f[sc.argmax(0)]
    pk, _ = signal.find_peaks(r, height=1.5, distance=20)
    pk = pk[(fr[pk] >= 25.0) & (fr[pk] <= 26.3)]
    groups = marker_groups(x)
    calls, used = [], set()
    for p in pk:
        s, e = tone_extent(x, t[p], fr[p])
        m = [i for i, (a, b, k) in enumerate(groups) if s - 1.0 <= a <= e + 1.0 and i not in used]
        if not m:
            continue
        used.update(m)
        g = [groups[i] for i in m]
        calls.append((min(s, g[0][0]) - 0.5, max(e, g[-1][1]) + 0.5, g[0][2]))
    return sorted(calls)


def decode(symbols):
    word, cur = "", ""
    for k in symbols:
        if k == "S":
            word += MORSE.get(cur, "?"); cur = ""
        else:
            cur += k
    return word + (MORSE.get(cur, "?") if cur else "")


def repeating_unit(s):
    for n in range(1, len(s) // 2 + 1):
        if all(s[i] == s[i % n] for i in range(len(s))) or s.startswith(s[:n] * (len(s) // n)):
            return s[:n]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bay", type=Path, default=Path("bay.wav"))
    ap.add_argument("--out", type=Path, default=Path("reel.wav"))
    ap.add_argument("--train", type=Path, default=None, help="folder with train_clips/ and train_manifest.csv")
    a = ap.parse_args()
    if a.train:
        calibrate(a.train / "train_clips", a.train / "train_manifest.csv")
    x, sr = sf.read(str(a.bay), dtype="float32")
    assert sr == SR
    calls = find_calls(x)
    parts = [x[int(max(0, s) * SR):int(min(len(x) / SR, e) * SR)] for s, e, _ in calls]
    reel = np.concatenate(parts)
    sf.write(str(a.out), reel, SR, subtype="PCM_16")
    print("%d blue calls, reel %.1f s -> %s" % (len(calls), len(reel) / SR, a.out))
    # read the Morse back from the reel itself (symbols in reel order)
    starts = np.r_[0, np.cumsum([len(p) for p in parts])] / SR
    syms = []
    for g in marker_groups(reel):
        syms.append(g)
    seq = [k for _, _, k in syms]
    text = decode(seq)
    print("Morse symbols:", "".join("|" if k == "S" else k for k in seq))
    print("decoded:", text)
    word = repeating_unit(text)
    print("repeating word:", word)
    print("FLAG: SIGMOID_" + word)
    f2, t2, z = signal.stft(reel, fs=SR, nperseg=250, noverlap=225)
    fig, ax = plt.subplots(figsize=(24, 5))
    ax.pcolormesh(t2, f2, 10 * np.log10(np.abs(z) ** 2 + 1e-12), shading="auto")
    for s0 in starts[:-1]:
        ax.axvline(s0, c="white", lw=0.3)
    ax.set_xlabel("reel time, s"); ax.set_ylabel("Hz")
    fig.tight_layout(); fig.savefig(a.out.with_suffix(".png"), dpi=80)
    np.savetxt(a.out.with_suffix(".txt"), np.array([(s, e) for s, e, _ in calls]), fmt="%.1f")


if __name__ == "__main__":
    main()
