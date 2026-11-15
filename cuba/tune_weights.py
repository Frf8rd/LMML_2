"""Run after build_all.py (index/ must exist):  python tune_weights.py
Searches fusion weights on the public questions (random search, averages the best configs
for robustness), writes index/config.json and rebuilds zemi_submission.zip."""
import sys, os, json, zipfile
import numpy as np
sys.path.insert(0, os.getcwd())
import main
O = 'index/'
r = main.Retriever(O)
ids = r.ids
qs = [json.loads(l) for l in open('data/sample-input.jsonl', encoding='utf-8')]
gold = {json.loads(l)['qid']: json.loads(l)['doc_id'] for l in open('data/sample-output.jsonl', encoding='utf-8')}
gi = np.array([ids.index(gold[q['qid']]) for q in qs])
CH = [r.channels(q['question']) for q in qs]
dense = r.enc is not None
Z = lambda a: np.stack([main.zs(a_) for a_ in a])
base = {k: Z([c[k] for c in CH]) for k in (['m', 'g', 't', 'dmean'] if dense else ['m', 'g', 't'])}
alphas = (0.0, 0.3, 0.6) if dense else (0.0,)
dz = {}
if dense:
    for a in alphas:
        dz[a] = Z([r._agg(c['_sims'], r.dstart, r.ddoc, a) for c in CH])


def evaluate(T):
    g = T[np.arange(len(gi)), gi]
    rank = (T > g[:, None]).sum(1) + 1
    return (rank <= 3).mean() + 0.2 * (1.0 / rank).mean(), (rank <= 3).mean()


rng = np.random.RandomState(0)
cands = []
for _ in range(3000):
    w = {'g': 1.0, 'm': rng.uniform(0, 1.5), 't': rng.uniform(0, 1.5)}
    a = alphas[rng.randint(len(alphas))]
    T = w['m'] * base['m'] + base['g'] + w['t'] * base['t']
    if dense:
        w['dense'] = float(np.exp(rng.uniform(np.log(0.3), np.log(5)))); w['dmean'] = rng.uniform(0, 1.5)
        T = T + w['dense'] * dz[a] + w['dmean'] * base['dmean']
    obj, h = evaluate(T)
    cands.append((obj, h, w, a))
cands.sort(key=lambda x: -x[0])
top = cands[:40]
final = {k: float(np.mean([c[2][k] for c in top])) for k in top[0][2]}
alpha = float(np.mean([c[3] for c in top])) if dense else 0.3
alpha = min(alphas, key=lambda a: abs(a - alpha))
T = final['m'] * base['m'] + base['g'] + final['t'] * base['t']
if dense:
    T = T + final['dense'] * dz[alpha] + final['dmean'] * base['dmean']
print('best single', round(cands[0][1], 3), '| averaged config hit@3', round(evaluate(T)[1], 3), final, 'alpha', alpha)
json.dump({'weights': final, 'alpha': alpha}, open(O + 'config.json', 'w'))
tot = sum(os.path.getsize(O + f) for f in os.listdir(O)) + os.path.getsize('main.py')
print('index+main MB', round(tot / 1e6, 2))
with zipfile.ZipFile('zemi_submission.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('main.py')
    for f in sorted(os.listdir(O)): z.write(O + f)
print('wrote zemi_submission.zip')