"""Zemi v3 builder. Run from the folder that contains data/ and main.py:
    pip install numpy scipy scikit-learn onnxruntime tokenizers torch transformers "optimum[onnxruntime]"
    python build_all.py            # lexical + MiniLM dense (needs internet once, for the model)
    python build_all.py --no-dense # lexical only (no download)
Creates index/ and zemi_submission.zip, then run: python local_check.py zemi_submission.zip
"""
import sys, os, json, shutil, zipfile, zlib, itertools, tempfile
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
sys.path.insert(0, os.getcwd())
import main
from main import tok, feats_doc, NB

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
DENSE = '--no-dense' not in sys.argv
O = 'index/'
shutil.rmtree(O, ignore_errors=True); os.makedirs(O)
meta = [json.loads(l) for l in open('data/corpus_meta.jsonl', encoding='utf-8')]
ids = [m['id'] for m in meta]
docs = [open(f'data/corpus/{i}.txt', encoding='utf-8', errors='ignore').read() for i in ids]
json.dump(ids, open(O + 'doc_ids.json', 'w'))

# ---------- lexical ----------
cvv = CountVectorizer(analyzer=tok); cvv.fit(docs); voc = cvv.vocabulary_
json.dump({k: int(v) for k, v in voc.items()}, open(O + 'chunk_vocab.json', 'w'), separators=(',', ':'))


def mk(size, stride):
    ch, c = [], []
    for i, d in enumerate(docs):
        w = d.split()
        for s in range(0, max(1, len(w)), stride):
            ch.append(" ".join(w[s:s + size])); c.append(i)
            if s + size >= len(w): break
    return ch, np.array(c)


def starts_of(c):
    return np.array([np.where(c == d)[0][0] for d in range(len(ids))])


def bm(ch, p, k1=1.2, b=0.75):
    cv = CountVectorizer(analyzer=tok, vocabulary=voc); C = cv.transform(ch).tocsr().astype(np.float32)
    dl = np.asarray(C.sum(1)).ravel(); avg = dl.mean(); N = C.shape[0]
    df = np.asarray((C > 0).sum(0)).ravel(); idf = np.log(1 + (N - df + .5) / (df + .5)).astype(np.float32)
    Co = C.tocoo(); den = Co.data + k1 * (1 - b + b * dl[Co.row] / avg)
    M = sp.csc_matrix((Co.data * (k1 + 1) / den * idf[Co.col], (Co.row, Co.col)), shape=C.shape)
    sc = M.data.max() / 255.0
    np.save(O + p + '_ptr.npy', M.indptr.astype(np.int32)); np.save(O + p + '_row.npy', M.indices.astype(np.uint16))
    np.save(O + p + '_val.npy', np.round(M.data / sc).clip(0, 255).astype(np.uint8)); np.save(O + p + '_scale.npy', np.array([sc], np.float32))


ch4, c4 = mk(400, 300); bm(ch4, 'm')
np.save(O + 'm_start.npy', starts_of(c4).astype(np.int32)); np.save(O + 'm_n.npy', np.array([len(c4)]))
bm(docs, 'g')
dv = CountVectorizer(analyzer=feats_doc); Cd = dv.fit_transform(docs).astype(np.float32).tocsc()
terms = dv.get_feature_names_out(); dfc = np.asarray((Cd > 0).sum(0)).ravel()
keep = np.array([('_' not in t) or d >= 2 for t, d in zip(terms, dfc)])
bk = np.array([zlib.crc32(t.encode()) % NB for t in terms])
A = sp.csr_matrix((np.ones(keep.sum(), np.float32), (np.where(keep)[0], bk[keep])), shape=(len(terms), NB))
Cb = (Cd @ A).tocsr(); dfb = np.asarray((Cb > 0).sum(0)).ravel()
didf = np.where(dfb > 0, np.log(len(ids) / (1 + dfb)).clip(1e-3), 0).astype(np.float32)
Cb.data = 1 + np.log(Cb.data); X = normalize(Cb.multiply(didf).tocsr()).tocsc()
np.save(O + 'd_ptr.npy', X.indptr.astype(np.int32)); np.save(O + 'd_row.npy', X.indices.astype(np.uint16))
np.save(O + 'd_val.npy', np.round(X.data * 255).clip(0, 255).astype(np.uint8)); np.save(O + 'd_scale.npy', np.array([1 / 255], np.float32))
np.save(O + 'd_idf.npy', didf.astype(np.float16))
print('lexical done')

# ---------- dense ----------
if DENSE:
    from transformers import AutoTokenizer
    from optimum.onnxruntime import ORTModelForFeatureExtraction, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    cache = 'onnx_cache'
    if not (os.path.exists(cache + '/model.onnx') and os.path.exists(cache + '/tokenizer.json')):
        tmp = tempfile.mkdtemp()
        m = ORTModelForFeatureExtraction.from_pretrained(MODEL, export=True); m.save_pretrained(tmp + '/fp32')
        q = ORTQuantizer.from_pretrained(tmp + '/fp32')
        q.quantize(save_dir=tmp + '/int8', quantization_config=AutoQuantizationConfig.avx2(is_static=False, per_channel=False))
        onnx_file = [f for f in os.listdir(tmp + '/int8') if f.endswith('.onnx')][0]
        AutoTokenizer.from_pretrained(MODEL).save_pretrained(tmp + '/tok')
        os.makedirs(cache, exist_ok=True)
        shutil.copy(f'{tmp}/int8/{onnx_file}', cache + '/model.onnx')
        shutil.copy(tmp + '/tok/tokenizer.json', cache + '/tokenizer.json')
    shutil.copy(cache + '/model.onnx', O + 'model.onnx'); shutil.copy(cache + '/tokenizer.json', O + 'tokenizer.json')
    enc = main.Encoder(O, threads=os.cpu_count() or 4)
    dch, dc = mk(200, 200)
    import time
    order = np.argsort([len(t) for t in dch])  # similar lengths together -> less padding, faster
    Vv = np.zeros((len(dch), 384), np.float32)
    t0 = time.time()
    for n, i in enumerate(range(0, len(dch), 64)):
        idx = order[i:i + 64]
        Vv[idx] = enc.encode([dch[j] for j in idx])
        if n % 20 == 0: print('embedded', i, '/', len(dch), round(time.time() - t0), 's', flush=True)
    np.save(O + 'dvec.npy', np.round(Vv * 127).clip(-127, 127).astype(np.int8)); np.save(O + 'dvec_start.npy', starts_of(dc).astype(np.int32))
    print('dense done', Vv.shape)

# ---------- tune weights on public questions ----------
qs = [json.loads(l) for l in open('data/sample-input.jsonl', encoding='utf-8')]
gold = {json.loads(l)['qid']: json.loads(l)['doc_id'] for l in open('data/sample-output.jsonl', encoding='utf-8')}
gi = np.array([ids.index(gold[q['qid']]) for q in qs])
json.dump({'weights': main.DEFAULT_W}, open(O + 'config.json', 'w'))
r = main.Retriever(O)
CH = [r.channels(q['question']) for q in qs]
best = []
grid_d = [0.5, 1, 1.5, 2, 3, 4] if DENSE else [0]
for wm, wt, wd in itertools.product([0, 0.5, 1], [0.3, 0.6, 1], grid_d):
    W = {'m': wm, 'g': 1.0, 't': wt, 'dense': wd}
    h = np.mean([gi[i] in np.argsort(-r.combine(CH[i], W))[:3] for i in range(len(qs))])
    best.append((h, W))
best.sort(key=lambda x: -x[0])
for h, W in best[:5]: print(round(h, 3), W)
json.dump({'weights': best[0][1]}, open(O + 'config.json', 'w'))
print('chosen', best[0])

# ---------- package ----------
tot = sum(os.path.getsize(os.path.join(O, f)) for f in os.listdir(O)) + os.path.getsize('main.py')
print('index+main MB', round(tot / 1e6, 2), '(limit 53)')
with zipfile.ZipFile('zemi_submission.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('main.py')
    for f in sorted(os.listdir(O)): z.write(O + f)
print('wrote zemi_submission.zip')