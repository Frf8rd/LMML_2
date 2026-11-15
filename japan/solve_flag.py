"""Solve the City of Subtitles attribution and subtitle-density puzzle.

Run from this directory with ``python solve_flag.py``.  The data directory
defaults to ``japan/dataset`` (or ``dataset`` when run inside ``japan``).
Requires NumPy, SciPy and Pillow.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import fft
from scipy import ndimage


TARGET = "toorisugari"
INK_THRESHOLD = 26.0


def week_of(path: Path) -> int:
    return int(path.name[1:3])


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def caption_lines(gray: np.ndarray) -> list[dict]:
    """Locate aligned subtitle rows inside the dark backing box."""
    local = ndimage.uniform_filter(gray, size=25)
    ink = (gray >= 120.0) & ((gray - local) >= INK_THRESHOLD)
    ink = ndimage.binary_closing(ink, structure=np.ones((3, 3), dtype=bool))
    labels, _ = ndimage.label(ink)
    objects = ndimage.find_objects(labels)
    comps = []
    for lab, slc in enumerate(objects, start=1):
        if slc is None:
            continue
        sy, sx = slc
        y0, y1, x0, x1 = sy.start, sy.stop, sx.start, sx.stop
        bw, bh = x1 - x0, y1 - y0
        area = int(np.count_nonzero(labels[slc] == lab))
        if 6 <= bw <= 42 and 7 <= bh <= 36 and 8 <= area <= 650:
            comps.append((x0, y0, x1, y1, (y0 + y1) / 2.0))

    comps.sort(key=lambda c: c[4])
    bands: list[list[tuple[int, int, int, int, float]]] = []
    for comp in comps:
        if not bands or abs(comp[4] - np.mean([c[4] for c in bands[-1]])) > 9.0:
            bands.append([comp])
        else:
            bands[-1].append(comp)

    lines = []
    for band in bands:
        boxes = sorted((c[0], c[2]) for c in band)
        glyphs: list[list[int]] = []
        for x0, x1 in boxes:
            if glyphs and x0 <= glyphs[-1][1] + 5:
                glyphs[-1][1] = max(glyphs[-1][1], x1)
            else:
                glyphs.append([x0, x1])
        if len(glyphs) < 6:
            continue
        x0, x1 = min(a for a, _ in glyphs), max(b for _, b in glyphs)
        if not (105 <= x1 - x0 <= 800):
            continue
        y0, y1 = min(c[1] for c in band), max(c[3] for c in band)
        if not (9 <= y1 - y0 <= 40):
            continue
        pitch = float(np.clip((y1 - y0) + 4, 24.0, 40.0))
        region = gray[max(0, y0 - 8):min(gray.shape[0], y1 + 8),
                      max(0, x0 - 12):min(gray.shape[1], x1 + 12)]
        darkness = float(np.mean(region < 60.0)) if region.size else 0.0
        # Dark subtitle backing distinguishes the added overlay from signs and
        # architectural lines in the underlying scene.
        if darkness >= 0.60:
            lines.append({"x": int(x0), "y": int(y0), "y1": int(y1),
                          "x1": int(x1), "pitch": pitch, "dark": darkness})

    # Merge duplicate fragments from the same physical text row.
    merged = []
    for line in sorted(lines, key=lambda d: d["y"]):
        same = next((old for old in merged if abs(old["x"] - line["x"]) <= 18
                     and abs(old["y"] - line["y"]) <= 18), None)
        if same is None:
            merged.append(line.copy())
        else:
            same["x"] = min(same["x"], line["x"])
            same["x1"] = max(same["x1"], line["x1"])
            same["y"] = min(same["y"], line["y"])
            same["y1"] = max(same["y1"], line["y1"])
            same["pitch"] = max(same["pitch"], line["pitch"])
            same["dark"] = max(same["dark"], line["dark"])

    groups = []
    for line in sorted(merged, key=lambda d: d["x"]):
        group = next((g for g in groups if abs(np.median([item["x"] for item in g]) - line["x"]) <= 20), None)
        if group is None:
            groups.append([line])
        else:
            group.append(line)
    groups = [group for group in groups if len(group) >= 2]
    if not groups:
        return []
    best = max(groups, key=lambda group: (len(group), sum(line["dark"] for line in group)))
    return sorted(best, key=lambda d: d["y"])


def caption_view(gray: np.ndarray) -> tuple[np.ndarray, list[dict], bool]:
    """Return the view whose subtitle rows read left-to-right."""
    normal = caption_lines(gray)
    flipped_gray = gray[::-1, ::-1]
    flipped = caption_lines(flipped_gray)

    def quality(lines: list[dict]) -> float:
        if not lines:
            return -1.0
        xspread = float(np.std([line["x"] for line in lines]))
        darkness = float(np.mean([line["dark"] for line in lines]))
        return 10.0 * len(lines) + darkness - xspread / 20.0

    if quality(flipped) > quality(normal):
        return flipped_gray, flipped, True
    return gray, normal, False


def graphic_mask(gray: np.ndarray) -> np.ndarray:
    """Mark subtitle backing boxes and full-width black letterbox bands."""
    h, w = gray.shape
    valid = np.ones((h, w), dtype=bool)
    row_dark = np.mean(gray < 24.0, axis=1) > 0.88
    row_groups, n = ndimage.label(row_dark)
    for label in range(1, n + 1):
        ys = np.flatnonzero(row_groups == label)
        if len(ys) >= 8:
            valid[ys, :] = False
    _, lines, flipped = caption_view(gray)
    if lines:
        x0 = max(0, min(line["x"] for line in lines) - 28)
        x1 = min(w, max(line["x1"] for line in lines) + 24)
        y0 = max(0, min(line["y"] for line in lines) - 22)
        y1 = min(h, max(line["y1"] for line in lines) + 22)
        if flipped:
            x0, x1, y0, y1 = w - x1, w - x0, h - y1, h - y0
        valid[y0:y1, x0:x1] = False
    valid[:3, :] = valid[-3:, :] = False
    valid[:, :3] = valid[:, -3:] = False
    return valid


def clean_noise(noise: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove row/column structure and flatten the spectrum before PCE."""
    a = (noise * mask).astype(np.float32)
    mf = mask.astype(np.float32)
    a -= (a.sum(axis=1, keepdims=True) / np.maximum(mf.sum(axis=1, keepdims=True), 1.0)) * mf
    a -= (a.sum(axis=0, keepdims=True) / np.maximum(mf.sum(axis=0, keepdims=True), 1.0)) * mf
    spec = fft.fft2(a, workers=-1)
    magnitude = np.abs(spec)
    smooth = ndimage.gaussian_filter(magnitude, sigma=3.0, mode="wrap")
    flat = spec / (smooth + 1e-6)
    flat *= np.minimum(1.0, 3.0 / (np.abs(flat) + 1e-9))
    return (fft.ifft2(flat, workers=-1).real.astype(np.float32) * mf)


def valid_pixels(gray: np.ndarray) -> np.ndarray:
    mask = graphic_mask(gray)
    saturated = ndimage.binary_dilation((gray < 6) | (gray > 250), iterations=3)
    mean = ndimage.uniform_filter(gray, size=5)
    variance = np.maximum(ndimage.uniform_filter(gray * gray, size=5) - mean * mean, 0.0)
    flat = ndimage.binary_dilation(np.sqrt(variance) < 1.0, iterations=2)
    mask &= ~saturated & ~flat
    mask[:8, :] = mask[-8:, :] = False
    mask[:, :8] = mask[:, -8:] = False
    return mask


def photo_features(path: Path) -> dict:
    gray = load_gray(path)
    mask = valid_pixels(gray)
    residual = gray - ndimage.gaussian_filter(gray, sigma=1.0)
    local_rms = np.sqrt(np.maximum(ndimage.uniform_filter(residual * residual, size=7), 0.0))
    weight = 1.0 / (local_rms + 2.0)
    weighted = clean_noise(residual * weight, mask)
    return {
        "WI": (residual * gray * weight * weight * mask).astype(np.float32),
        "I2": (gray * gray * weight * weight * mask).astype(np.float32),
        "spec": fft.rfft2(weighted, workers=-1),
    }


def pce(spec, template_conjugate, shape, flip=False) -> float:
    if flip:
        spec = np.conj(spec)
    corr = fft.irfft2(spec * template_conjugate, s=shape, workers=-1)
    peak_zone = np.array([0, 1, -1])
    peak = float(corr[np.ix_(peak_zone, peak_zone)].max())
    exclusion = np.r_[0:6, -5:0]
    sidelobe_window = corr[np.ix_(exclusion, exclusion)]
    energy = (float(np.sum(corr * corr)) - float(np.sum(sidelobe_window * sidelobe_window)))
    energy /= max(corr.size - sidelobe_window.size, 1)
    return float(np.sign(peak) * peak * peak / (energy + 1e-20))


def fingerprint(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    k = numerator / (denominator + 1e-3 * (float(denominator.mean()) + 1e-9))
    cover = denominator > 0.2 * float(denominator.mean())
    return clean_noise(k, cover)


def build_fingerprint(paths: list[Path]) -> np.ndarray:
    items = [photo_features(path) for path in paths]
    shape = items[0]["WI"].shape
    flips = [0] * len(items)
    seed = np.conj(items[0]["spec"])
    for i in range(1, len(items)):
        s0 = pce(items[i]["spec"], seed, shape, False)
        s1 = pce(items[i]["spec"], seed, shape, True)
        flips[i] = int(s1 > s0)

    def oriented(i: int, key: str) -> np.ndarray:
        a = items[i][key]
        return a[::-1, ::-1] if flips[i] else a

    for round_id in range(3):
        numerator = sum(oriented(i, "WI") for i in range(len(items)))
        denominator = sum(oriented(i, "I2") for i in range(len(items)))
        changed = 0
        for i, item in enumerate(items):
            num_loo = numerator - oriented(i, "WI")
            den_loo = denominator - oriented(i, "I2")
            template = np.conj(fft.rfft2(fingerprint(num_loo, den_loo), workers=-1))
            s0 = pce(item["spec"], template, shape, False)
            s1 = pce(item["spec"], template, shape, True)
            new = int(s1 > s0)
            if new != flips[i]:
                changed += 1
                flips[i] = new
        print(f"    orientation round {round_id}: {changed} changed", flush=True)
        if changed == 0:
            break
    numerator = sum(oriented(i, "WI") for i in range(len(items)))
    denominator = sum(oriented(i, "I2") for i in range(len(items)))
    return np.conj(fft.rfft2(fingerprint(numerator, denominator), workers=-1))


def infer_devices(data: Path, refine: int = 1, ratio: float = 2.0):
    credited = {
        person.name: sorted(person.glob("*.jpg"))
        for person in sorted((data / "credited").iterdir()) if person.is_dir()
    }
    anonymous = sorted((data / "anonymous").glob("*.jpg"))
    print(f"Loaded {sum(map(len, credited.values()))} reference photos across {len(credited)} accounts and {len(anonymous)} anonymous photos.")
    shape = load_gray(anonymous[0]).shape
    specs = []
    for index, path in enumerate(anonymous, start=1):
        features = photo_features(path)
        specs.append((path, features["spec"]))
        if index % 25 == 0:
            print(f"  anonymous residuals: {index}/{len(anonymous)}", flush=True)

    extra = {handle: [] for handle in credited}
    rows = []
    for pass_id in range(refine + 1):
        fingerprints = {}
        for index, (handle, paths) in enumerate(credited.items(), start=1):
            fingerprints[handle] = build_fingerprint(paths + extra[handle])
            print(f"  fingerprint pass {pass_id}: {handle} ({len(paths)} credited + {len(extra[handle])} anonymous)", flush=True)

        rows = []
        for index, (path, spec) in enumerate(specs, start=1):
            scores = {handle: max(pce(spec, fp, shape, False), pce(spec, fp, shape, True))
                      for handle, fp in fingerprints.items()}
            ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
            rows.append((path.name, ranked[0][0], scores))
            if index % 30 == 0:
                print(f"  PCE attribution pass {pass_id}: {index}/{len(specs)}", flush=True)
        confident = [row for row in rows if row[2][row[1]] >= ratio * max(sorted(row[2].values())[-2], 1.0)]
        print(f"  pass {pass_id} counts: {dict(Counter(row[1] for row in rows))}; confident {len(confident)}/{len(rows)}", flush=True)
        extra = {handle: [data / "anonymous" / name for name, best, _ in confident if best == handle]
                 for handle in credited}

    result = []
    for name, person, scores in rows:
        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        result.append({"path": data / "anonymous" / name, "week": week_of(Path(name)),
                       "person": person, "score": ranked[0][1], "runner_up": ranked[1][0],
                       "runner_score": ranked[1][1], "scores": scores})
    print("Final anonymous attribution counts:", dict(Counter(row["person"] for row in result)))
    print("Toorisugari assignments by week:", dict(sorted(Counter(row["week"] for row in result if row["person"] == TARGET).items())))
    return result


def text_lines(gray: np.ndarray) -> list[dict]:
    """Find subtitle rows and estimate their fixed-width character cells."""
    _, lines, _ = caption_view(gray)
    return lines


def character_density(gray: np.ndarray, lines: list[dict]) -> dict[int, list[float]]:
    values: dict[int, list[float]] = defaultdict(list)
    cell_width = 32.0
    for line in lines:
        # The captions use a 32-pixel full-width character cell.  Sample the
        # rendered row; a cell with more white strokes (denser kanji) is brighter.
        y0 = max(0, line["y"] - 1)
        y1 = min(gray.shape[0], y0 + 31)
        for col in range(60):
            x0 = int(round(line["x"] + col * cell_width))
            x1 = int(round(line["x"] + (col + 1) * cell_width))
            if x1 > gray.shape[1] or x1 - x0 < 8:
                break
            patch = gray[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            values[col].append(float(patch.mean()) / 255.0)
    return values


def subtitle_grid(data: Path, rows: list[dict]) -> tuple[list[list[int]], list[dict[int, float]]]:
    week_person: dict[tuple[int, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    week_all: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        path = row["path"]
        gray = load_gray(path)
        lines = text_lines(gray)
        values = character_density(gray, lines)
        if not lines:
            continue
        for col, nums in values.items():
            if nums:
                # One photo is one sample even when its caption has several lines.
                photo_mean = float(np.mean(nums))
                week_person[(row["week"], row["person"])][col].append(photo_mean)
                week_all[row["week"]][col].append(photo_mean)

    result = []
    detail = []
    for week in range(8, 13):
        target = week_person[(week, TARGET)]
        diffs = {}
        for col in range(60):
            tv, av = target.get(col, []), week_all[week].get(col, [])
            if tv and av:
                diffs[col] = float(np.mean(tv) - np.mean(av))
        detail.append(diffs)
    max_col = max((max(d, default=-1) for d in detail), default=-1)
    max_col = min(max_col, 59)
    for diffs in detail:
        vals = np.asarray([diffs.get(c, 0.0) for c in range(max_col + 1)], dtype=np.float32)
        nonzero = vals[np.abs(vals) > 1e-9]
        # The prompt's comparison is target-minus-week-average, so zero is the
        # natural boundary between denser and lighter-than-usual cells.
        result.append([1 if vals[c] > 0.0 else 0 for c in range(max_col + 1)])
    return result, detail


def decode_rows(grid: list[list[int]]) -> str:
    """Decode a five-row bitmap with a tiny, deliberately conservative 5x5 font."""
    if not grid:
        return ""
    width = max(map(len, grid), default=0)
    cols = [any(r[c] for r in grid if c < len(r)) for c in range(width)]
    spans = []
    start = None
    for i, on in enumerate(cols + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= 2:
                spans.append((start, i))
            start = None
    font = {
        "01110/10001/10001/11111/10001": "A",
        "11110/10001/11110/10001/11110": "B",
        "01111/10000/10000/10000/01111": "C",
        "11110/10001/10001/10001/11110": "D",
        "11111/10000/11110/10000/11111": "E",
        "11111/10000/11110/10000/10000": "F",
        "01111/10000/10111/10001/01111": "G",
        "10001/10001/11111/10001/10001": "H",
        "11111/00100/00100/00100/11111": "I",
        "00111/00010/00010/10010/01100": "J",
        "10001/10010/11100/10010/10001": "K",
        "10000/10000/10000/10000/11111": "L",
        "10001/11011/10101/10001/10001": "M",
        "10001/11001/10101/10011/10001": "N",
        "01110/10001/10001/10001/01110": "O",
        "11110/10001/11110/10000/10000": "P",
        "01110/10001/10101/10010/01101": "Q",
        "11110/10001/11110/10010/10001": "R",
        "01111/10000/01110/00001/11110": "S",
        "11111/00100/00100/00100/00100": "T",
        "10001/10001/10001/10001/01110": "U",
        "10001/10001/10001/01010/00100": "V",
        "10001/10001/10101/11011/10001": "W",
        "10001/01010/00100/01010/10001": "X",
        "10001/01010/00100/00100/00100": "Y",
        "11111/00010/00100/01000/11111": "Z",
        "01110/10001/10011/10101/01110": "0",
        "00100/01100/00100/00100/01110": "1",
        "01110/10001/00010/00100/11111": "2",
        "11110/00001/00110/00001/11110": "3",
        "10010/10010/11111/00010/00010": "4",
        "11111/10000/11110/00001/11110": "5",
        "01110/10000/11110/10001/01110": "6",
        "11111/00001/00010/00100/00100": "7",
        "01110/10001/01110/10001/01110": "8",
        "01110/10001/01111/00001/01110": "9",
        "00000/00000/00000/00000/01100": "_",
        "00000/00000/00000/00000/00100": "-",
        "00000/00100/00100/00000/00100": ":",
    }

    def signature(x0: int, x1: int) -> str:
        rows = []
        for row in grid:
            rows.append("".join("1" if c < len(row) and row[c] else "0" for c in range(x0, x1)))
        return "/".join(rows)

    decoded = []
    pos = 0
    while pos < width:
        best = None
        # Glyphs are commonly five columns wide, with a blank separator.  Try
        # all small widths and pick the exact known 5x5 font match.
        for span in (5, 4, 3):
            if pos + span > width:
                continue
            sig = signature(pos, pos + span)
            if sig in font:
                best = (font[sig], span)
                break
        if best:
            decoded.append(best[0])
            pos += best[1]
            while pos < width and not cols[pos]:
                pos += 1
        else:
            pos += 1
    return "".join(decoded)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=None, help="dataset folder (default: japan/dataset)")
    ap.add_argument("--report", type=Path, default=None, help="attribution CSV output path")
    args = ap.parse_args()
    data = args.data or (here / "dataset")
    if not data.is_absolute():
        data = (Path.cwd() / data).resolve()
    if not data.exists():
        raise SystemExit(f"Dataset folder not found: {data}")

    rows = infer_devices(data)
    report = args.report or (here / "attribution.csv")
    with report.open("w", newline="", encoding="utf-8") as fh:
        handles = sorted(rows[0]["scores"]) if rows else []
        writer = csv.writer(fh)
        writer.writerow(["file", "week", "account", "PCE", "runner_up", "runner_PCE", *handles])
        for row in rows:
            writer.writerow([row["path"].name, row["week"], row["person"], f"{row['score']:.4f}",
                             row["runner_up"], f"{row['runner_score']:.4f}",
                             *[f"{row['scores'][handle]:.4f}" for handle in handles]])
    print(f"Wrote attribution details to {report}")

    grid, detail = subtitle_grid(data, rows)
    print("\nSubtitle density bitmap (# = denser than the weekly average):")
    for week, bits in zip(range(8, 13), grid):
        print(f"week {week:02d}: " + "".join("#" if bit else "." for bit in bits))
    print("\nFlag text (read the five bitmap rows as block letters):")
    print(decode_rows(grid) or "(bitmap printed above; decode the block letters)")


if __name__ == "__main__":
    main()
