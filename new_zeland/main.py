import environment as E

def solve(valley):
    H, W = valley.height, valley.width
    P, K = valley.tide_period, valley.tide_low
    sc, cc = valley.swamp_cost, valley.climb_cost
    bl = sorted(valley.bridges)
    bidx = {b: i for i, b in enumerate(bl)}
    wmask = {}
    for w, tg in valley.winches.items():
        m = 0
        for b in tg:
            m |= 1 << bidx[b]
        wmask[w] = m
    init = 0
    for b in valley.initial_open:
        init |= 1 << bidx[b]
    grid, hts = valley.grid, valley.heights
    sr, scn = valley.start
    gr, gc = valley.goal
    dirs = [("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1), ("W", 0, 0)]
    # bucket queue indexed by time
    MAXT = 400
    buckets = [[] for _ in range(MAXT + 20)]
    start = (sr, scn, init, 0)
    best = {start: 0}
    par = {start: None}
    buckets[0].append(start)
    for t in range(MAXT):
        for st in buckets[t]:
            if best.get(st) != t:
                continue
            r, c, m, _ = st
            if (r, c) == (gr, gc):
                acts = []
                while par[st] is not None:
                    st, a = par[st]
                    acts.append(a)
                return "".join(reversed(acts))
            for a, dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                ch = grid[nr][nc]
                if a == "W":
                    cost = 1
                else:
                    if ch == "#" or ch == "=":
                        continue
                    cost = sc if ch == "," else 1
                    cost += cc * max(0, hts[nr][nc] - hts[r][c])
                nt = t + cost
                if ch == "~" and not (nt % P < K):
                    continue
                nm = m
                if E.is_bridge(ch):
                    if not (m >> bidx[ch]) & 1:
                        continue
                elif a != "W" and E.is_winch(ch):
                    nm = m ^ wmask[ch]
                ns = (nr, nc, nm, nt % P)
                if nt < best.get(ns, 10**9) and nt < MAXT:
                    best[ns] = nt
                    par[ns] = (st, a)
                    buckets[nt].append(ns)
    return None

def main():
    valley = E.load_map("test-input.txt")
    route = solve(valley)
    if route is None:
        raise SystemExit(1)
    trace = E.simulate(valley, route)
    print("minutes:", trace[-1][0])
    with open("solution.txt", "w") as f:
        f.write(route + "\n")

if __name__ == "__main__":
    main()