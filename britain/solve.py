# Rulare: python solve.py   (nu are nevoie de pandas/numpy; are nevoie de facts.py in acelasi folder)
# Pune references.csv si panel.csv in acelasi folder.
import csv, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facts import mentions, NEARCTX

HERE = os.path.dirname(os.path.abspath(__file__))

def read(name):
    with open(os.path.join(HERE, name), encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

refs = defaultdict(list)
for r in read('references.csv'):
    refs[(int(r['round']), int(r['card']))].append(r['reference'])

def near_ctx(raw, hits):
    return {k: bool(NEARCTX.search(raw[max(0, s - 22):s])) for k, s, e in hits}

card = {}
for key, rl in refs.items():
    cnt = Counter(); mx = defaultdict(int)
    nearvote = Counter(); present = Counter()
    for t in rl:
        c, h, raw = mentions(t)
        for f, n in c.items():
            cnt[f] += 1; mx[f] = max(mx[f], n)
        for k, v in near_ctx(raw, h).items():
            present[k] += 1; nearvote[k] += v
    maj = {f for f, n in cnt.items() if n >= 3}
    role = {f[1]: ('near' if nearvote[f[1]] / present[f[1]] > 0.5 else 'name')
            for f in maj if f[0] == 'ent'}
    card[key] = dict(maj=maj, mx=mx, role=role)

def flagged(key, text):
    c, h, raw = mentions(text)
    cd = card[key]
    om = [f for f in cd['maj'] if f not in c
          and not (f[0] == 'food' and ('food', 'asian') in c and f[1] in ('japanese', 'chinese'))]
    rep = []
    for f, n in c.items():
        if f[0] == 'eat' or (f[0] == 'ent' and cd['role'].get(f[1], 'near') == 'name'):
            continue
        if n >= 2 and n > cd['mx'].get(f, 1):
            rep.append(f)
        elif n >= 2 and f not in cd['mx']:
            rep.append(f)
    return bool(om or rep)

score = defaultdict(int)
for r in read('panel.csv'):
    rnd, seat, cd = int(r['round']), int(r['seat']), int(r['card'])
    score[(rnd, seat)] += flagged((rnd, cd), r['text'])

print('runda | cartonase marcate: scaun1 scaun2 scaun3 | onest')
seats = []
for rnd in range(1, 25):
    row = [score[(rnd, s)] for s in (1, 2, 3)]
    h = row.index(min(row)) + 1
    seats.append(h)
    print(f'{rnd:5d} | {row[0]:6d} {row[1]:6d} {row[2]:6d} | {h}')

word = ''.join(chr(65 + 9*(a-1) + 3*(b-1) + (c-1)) for a, b, c in zip(*[iter(seats)]*3))
print('\nScaune oneste:', ''.join(map(str, seats)))
print('FLAG: SIGMOID_' + word)