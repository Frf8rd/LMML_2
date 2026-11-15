"""City of Subtitles - baseline.

A starting point, not a solution.

"""

from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


# ----------------------------------------------------------------------------- loading
def list_photos(data: Path):
    """Return ({handle: [paths]} for the credited weeks, [paths] for the anonymous weeks)."""
    credited = {}
    for person in sorted(p for p in (data / "credited").iterdir() if p.is_dir()):
        credited[person.name] = sorted(person.glob("*.jpg"))
    anonymous = sorted((data / "anonymous").glob("*.jpg"))
    return credited, anonymous


def week_of(path: Path) -> int:
    """w09_017.jpg -> 9"""
    return int(path.name[1:3])


def load_rgb(path: Path) -> np.ndarray:
    """H x W x 3 float32 array in 0..255."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def residual(gray: np.ndarray) -> np.ndarray:
    """The picture minus a blurred copy of itself: edges, texture and sensor noise remain."""
    return gray - ndimage.gaussian_filter(gray, 1.5)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def contact_sheet(paths, title, out="contact_sheet.jpg", cols=4, thumb=(320, 240)):
    """Save a grid of thumbnails so you can eyeball what was attributed to one person."""
    paths = list(paths)[: cols * 3]
    if not paths:
        return
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb[0], rows * thumb[1]), (20, 20, 20))
    for i, p in enumerate(paths):
        im = Image.open(p).resize(thumb)
        sheet.paste(im, ((i % cols) * thumb[0], (i // cols) * thumb[1]))
    sheet.save(out, quality=88)
    print(f"{title}: contact sheet of {len(paths)} photos written to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="folder with credited/ and anonymous/")
    args = ap.parse_args()
    data = Path(args.data)

    credited, anonymous = list_photos(data)
    print("people:", ", ".join(f"{h} ({len(v)})" for h, v in credited.items()))
    print("anonymous photos:", len(anonymous), "| weeks:", sorted({week_of(p) for p in anonymous}))
    rgb = load_rgb(anonymous[0])
    print("one photo:", anonymous[0].name, rgb.shape, rgb.dtype)

    # crude fingerprint per person: the plain average of its credited residuals
    fingerprints = {}
    for handle, paths in credited.items():
        acc = None
        for p in paths:
            r = residual(to_gray(load_rgb(p)))
            acc = r if acc is None else acc + r
        fingerprints[handle] = acc / len(paths)
        print(f"  fingerprint for {handle:12s} from {len(paths)} photos")

    # attribute every anonymous photo to the best-matching fingerprint
    rows = []
    for p in anonymous:
        r = residual(to_gray(load_rgb(p)))
        scores = {h: ncc(r, k) for h, k in fingerprints.items()}
        best = max(scores, key=scores.get)
        rows.append((p.name, best, scores))

    print("attributed counts:", dict(collections.Counter(best for _, best, _ in rows)))
    for name, best, scores in rows[:6]:
        print(f"  {name} -> {best:12s} " + " ".join(f"{h}:{s:+.4f}" for h, s in scores.items()))

    handles = list(credited)
    with open("attribution.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "handle"] + handles)
        for name, best, scores in rows:
            w.writerow([name, best] + [f"{scores[h]:.5f}" for h in handles])
    print("wrote attribution.csv")

    contact_sheet((data / "anonymous" / name for name, best, _ in rows if best == "toorisugari"),
                  "baseline -> toorisugari")


if __name__ == "__main__":
    main()
