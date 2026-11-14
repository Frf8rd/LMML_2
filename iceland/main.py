import csv
import io
import unicodedata
from decimal import Decimal, ROUND_HALF_UP

IN_FILE = "test-input.csv"
OUT_FILE = "test-output.csv"


def read_text(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _to_bytes(s):
    """Reverse a wrong decode (UTF-8 bytes read as cp1252/latin-1)."""
    out = bytearray()
    for ch in s:
        try:
            out += ch.encode("cp1252")
        except UnicodeEncodeError:
            out += ch.encode("latin-1")  # raises if impossible
    return bytes(out)


def fix_mojibake(s):
    for _ in range(4):  # handles double/triple encoding
        if all(ord(c) < 128 for c in s):
            break
        try:
            fixed = _to_bytes(s).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if fixed == s:
            break
        s = fixed
    return unicodedata.normalize("NFC", s).strip()


def parse_temp(raw):
    t = raw.strip().replace("\u2212", "-").replace(",", ".").replace(" ", "")
    return Decimal(t)


def main():
    text = read_text(IN_FILE).replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    # skip preamble: blank lines and comments, up to the real header
    start = 0
    for i, line in enumerate(lines):
        low = line.strip().lstrip("\ufeff").lower()
        if low.startswith("reading_id"):
            start = i
            break
    body = "\n".join(lines[start:])

    reader = csv.DictReader(io.StringIO(body), delimiter=";")
    reader.fieldnames = [f.strip().lstrip("\ufeff").lower() for f in reader.fieldnames]

    rows = {}
    for r in reader:
        rid = (r.get("reading_id") or "").strip()
        if not rid or rid.startswith("#"):
            continue
        rid = int(Decimal(rid))
        if rid in rows:
            continue  # duplicate retransmission
        name = fix_mojibake(r.get("station_name") or "")
        unit = (r.get("unit") or "").strip().upper().replace("\u00b0", "")
        temp = parse_temp(r.get("temperature_raw") or "")
        if unit.startswith("F"):
            temp = (temp - 32) * 5 / 9
        temp = temp.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        t = format(temp, "f")
        if t.startswith("-") and Decimal(t) == 0:
            t = t[1:]
        date = (r.get("reading_date") or "").strip()
        rows[rid] = (name, t, date)

    with open(OUT_FILE, "w", encoding="utf-8", newline="") as f:
        f.write("reading_id,station_name,temperature_c,reading_date\r\n")
        for rid in sorted(rows):
            name, t, date = rows[rid]
            f.write(f"{rid},{name},{t},{date}\r\n")


if __name__ == "__main__":
    main()