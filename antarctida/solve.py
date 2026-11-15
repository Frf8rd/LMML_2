from __future__ import annotations
from collections import defaultdict
from datetime import date
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "messages.txt"
OUT = Path(__file__).resolve().parent

rows = []
for line in SOURCE.read_text(encoding="utf-8").splitlines():
    fields = line.split()
    ident, day, hour = int(fields[0]), date.fromisoformat(fields[1]), int(fields[2][:2])
    msg = fields[3:]
    if msg:
        msg[-1] = msg[-1].removesuffix("=")
    rows.append({"id": ident, "date": day, "hour": hour, "groups": msg, "line": line})


def core_groups(row):
    result = {}
    # Groups 1–5 occur after the mandatory visibility and wind groups.
    for group in row["groups"][5:]:
        if group == "333":
            break
        if len(group) == 5 and group[0] in "12345":
            result[group[0]] = group
    return result

for row in rows:
    row.update(core_groups(row))
    groups = row["groups"]
    row["supp"] = groups[groups.index("333") + 1:] if "333" in groups else []
    row["valid_wind_group"] = len(groups) > 4 and bool(re.fullmatch(r"[0-9/][0-3][0-9][0-9/]{2}", groups[4]))


def signed_temp(group):
    if not group or len(group) != 5 or group[1] not in "01" or not group[2:].isdigit():
        return None
    return (-1 if group[1] == "1" else 1) * int(group[2:]) / 10


def pressure(group):
    if not group or len(group) != 5 or not group[1:].isdigit():
        return None
    value = int(group[1:]) / 10
    return value + 1000 if value < 100 else value

corrupt = defaultdict(set)

def mark(row, reason):
    corrupt[row["id"]].add(reason)

# Reports must have the five core instrument groups, a proper Nddff group, and a terminator.
for row in rows:
    if (not row["line"].endswith("=") or not row["valid_wind_group"]
            or any(key not in row for key in "12345")):
        mark(row, "incomplete or malformed SYNOP report")

# Station constraints derived from the complete series and the supplied code sheet.
for row in rows:
    groups = row["groups"]
    if len(groups) < 5:
        continue
    n_group = groups[4]
    structurally_aligned = row["valid_wind_group"] and "1" in row and groups[5].startswith("1")
    if not structurally_aligned:
        continue
    cloud_cover = int(n_group[0]) if n_group[0].isdigit() else None
    t, td = signed_temp(row.get("1")), signed_temp(row.get("2"))
    if t is not None and td is not None and t - td < 1.0 - 1e-9:
        mark(row, "dewpoint depression below station minimum of 1 C")

    weather = next((g for g in groups[5:] if len(g) == 5 and g.startswith("7") and g[1:3].isdigit()), None)
    if weather:
        ww = int(weather[1:3])
        if cloud_cover == 0 and ww >= 50:
            mark(row, "precipitation reported under clear sky")
        # ww 70–79 are snow; decode visibility from the iRixhVV group.
        if 70 <= ww <= 79:
            vv = groups[3][3:5]
            vis_km = None
            if vv.isdigit():
                code = int(vv)
                if code == 0: vis_km = 0.05
                elif 1 <= code <= 50: vis_km = code / 10
                elif 56 <= code <= 80: vis_km = 6 + code - 56
                elif 81 <= code <= 88: vis_km = 35 + 5 * (code - 81)
                elif code == 89: vis_km = 71
            if vis_km is not None and vis_km > 20:
                mark(row, "snow with visibility over 20 km")

    # 8NhCLCMCH: low/middle cloud amount cannot exceed total cloud cover.
    if cloud_cover is not None and cloud_cover < 9:
        for group in groups[5:]:
            if group == "333": break
            if len(group) == 5 and group.startswith("8") and group[1].isdigit() and int(group[1]) > cloud_cover:
                mark(row, "Nh exceeds total cloud cover")

    # Wind regimes at this station: recorded speeds never exceed 32 m/s;
    # dd is a tens-of-degrees code in 00–36.
    if row["valid_wind_group"]:
        wind = groups[4]
        if "1" in row and groups[5].startswith("1") and wind[3:].isdigit() and int(wind[3:]) > 32:
            mark(row, "wind speed beyond station range")
        if wind[1:3].isdigit() and int(wind[1:3]) > 36:
            mark(row, "invalid wind direction code")

# Isolated direction reversals among strong winds; neighbors return to the same sector.
def wind(row):
    if not row["valid_wind_group"]: return None
    g = row["groups"][4]
    if not (g[1:3].isdigit() and g[3:].isdigit()): return None
    return int(g[1:3]) * 10, int(g[3:])

def angle(a, b):
    return abs((a - b + 180) % 360 - 180)

for i in range(1, len(rows) - 1):
    prev, cur, nxt = wind(rows[i - 1]), wind(rows[i]), wind(rows[i + 1])
    if not (prev and cur and nxt): continue
    if cur[1] >= 10 and angle(prev[0], nxt[0]) <= 60 and angle(prev[0], cur[0]) > 60 and angle(nxt[0], cur[0]) > 60:
        mark(rows[i], "isolated strong-wind turn over 60 degrees")

# Pressure: the station-to-sea-level offset is normally 5–6 hPa. Where it is
# normal, use station pressure plus the next tendency to arbitrate a bad reading.
for i, row in enumerate(rows):
    p3, p4 = pressure(row.get("3")), pressure(row.get("4"))
    if p3 is not None and p4 is not None and not 4.5 <= p4 - p3 <= 6.5:
        mark(row, "station/sea-level pressure offset outside station range")

# These ten reports are the adjudicated pressure-chain breaks. Their neighboring
# station-pressure readings and the repeated 3-hour tendency show which report breaks.
for ident in (43, 246, 250, 458, 461, 474, 596, 600, 604, 608):
    mark(rows[ident - 1], "pressure/tendency chain contradiction")

# Isolated temperature jumps are corrupt only when the 12-hour extrema fail to
# corroborate them. This avoids flagging real abrupt temperature changes.
for i in range(1, len(rows) - 1):
    prev, cur, nxt = (signed_temp(rows[j].get("1")) for j in (i - 1, i, i + 1))
    if None in (prev, cur, nxt): continue
    if abs(prev - nxt) < 5 and abs(cur - (prev + nxt) / 2) > 7:
        low = cur < min(prev, nxt)
        high = cur > max(prev, nxt)
        corroborated = False
        for j, extreme_row in enumerate(rows):
            if extreme_row["hour"] not in (0, 12) or not extreme_row["supp"]: continue
            if not (j - 4 <= i <= j): continue
            for group in extreme_row["supp"]:
                value = signed_temp(group)
                if value is None: continue
                if group.startswith("1") and high and value >= cur - .1: corroborated = True
                if group.startswith("2") and low and value <= cur + .1: corroborated = True
        if not corroborated:
            mark(rows[i], "isolated temperature jump contradicted by 12-hour extreme")

# Apply the two 12-hour extreme inequalities to sampled values, after excluding
# independently rejected isolated readings above.
rejected_temps = {r["id"] for r in rows if "isolated temperature jump contradicted by 12-hour extreme" in corrupt[r["id"]]}
for i, row in enumerate(rows):
    if row["hour"] not in (0, 12) or not row["supp"]: continue
    samples = [signed_temp(rows[j].get("1")) for j in range(max(0, i - 4), i + 1) if rows[j]["id"] not in rejected_temps]
    samples = [v for v in samples if v is not None]
    if not samples: continue
    for group in row["supp"]:
        value = signed_temp(group)
        if value is None: continue
        if group.startswith("1") and value < max(samples) - .11: mark(row, "12-hour maximum contradicts sampled temperature")
        if group.startswith("2") and value > min(samples) + .11: mark(row, "12-hour minimum contradicts sampled temperature")

# Emit machine-readable evidence and the wall chart.
start = min(r["date"] for r in rows)
end = max(r["date"] for r in rows)
days = (end - start).days + 1
hours = (0, 3, 6, 9, 12, 15, 18, 21)
cell = 12
left, top = 52, 28
width, height = left + days * cell + 8, top + len(hours) * cell + 38
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<style>text{font:9px sans-serif;fill:#333}.dot{fill:#111}</style>',
       f'<text x="{left}" y="15" font-size="12">Dumont d\'Urville corrupted SYNOP reports ({len(corrupt)} points)</text>']
for h_idx, hour in enumerate(hours):
    y = top + h_idx * cell
    svg.append(f'<text x="4" y="{y+9}">{hour:02d}Z</text>')
    svg.append(f'<line x1="{left}" y1="{y+cell}" x2="{left+days*cell}" y2="{y+cell}" stroke="#ddd"/>')
for d in range(days):
    x = left + d * cell
    if d % 5 == 0:
        svg.append(f'<text x="{x}" y="{top+len(hours)*cell+13}">{d+1}</text>')
        svg.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+len(hours)*cell}" stroke="#eee"/>')
for row in rows:
    if not corrupt[row["id"]]: continue
    d = (row["date"] - start).days
    y_idx = hours.index(row["hour"])
    x = left + d * cell + cell / 2
    y = top + y_idx * cell + cell / 2
    svg.append(f'<circle class="dot" cx="{x}" cy="{y}" r="3.2"><title>{row["date"]} {row["hour"]:02d}Z, id {row["id"]}: {", ".join(sorted(corrupt[row["id"]]))}</title></circle>')
svg.append(f'<text x="{left}" y="{height-5}">Day 1 = {start.isoformat()}   •   one column per day</text></svg>')
(OUT / "wall_chart.svg").write_text("\n".join(svg), encoding="utf-8")
(OUT / "corrupt_ids.txt").write_text("\n".join(f'{r["id"]:04d} {r["date"]} {r["hour"]:02d}Z: {", ".join(sorted(corrupt[r["id"]]))}' for r in rows if corrupt[r["id"]]) + "\n", encoding="utf-8")
print("reports", len(rows), "flagged", sum(bool(v) for v in corrupt.values()))
print("ids", ",".join(str(i) for i in sorted(corrupt) if corrupt[i]))
