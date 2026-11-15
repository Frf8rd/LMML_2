from __future__ import annotations
import json, os, re, unicodedata, zlib
import numpy as np

SW = set("a an the of and or to in on at by for from with as is are was were be been this that these those it its into than then there their they them he she his her we you not no but if so such which who what when where why how all any each more most other some very can could would should may might will do does did have has had about over under between through during before after chapter story tells whole part".split())
SUF = ('ations', 'ation', 'ings', 'ing', 'ies', 'ied', 'ers', 'er', 'ed', 'es', 'ly', 's')
NB = 1 << 18
DEFAULT_W = {'m': 0.7, 'g': 1.0, 't': 0.5, 'dense': 1.5, 'dmean': 0.0}


def stem(t):
    for s in SUF:
        if len(t) > len(s) + 3 and t.endswith(s):
            return t[:-len(s)]
    return t


def tok(t):
    t = "".join(c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c))
    return [stem(w) for w in re.findall(r"[a-z0-9]+", t) if w not in SW]


def feats_doc(t):
    w = tok(t)
    return w + [a + '_' + b for a, b in zip(w, w[1:])]


def _ed(a, b, mx):
    if abs(len(a) - len(b)) > mx:
        return mx + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


class Encoder:
    """Sentence encoder: ONNX (int8) transformer + HF fast tokenizer, mean pooling, L2 norm."""

    def __init__(self, index_dir, max_len=256, threads=1):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(os.path.join(index_dir, 'tokenizer.json'))
        self.tk.enable_truncation(max_length=max_len)
        self.tk.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(os.path.join(index_dir, 'model.onnx'), so, providers=['CPUExecutionProvider'])
        self.names = [i.name for i in self.sess.get_inputs()]

    def encode(self, texts):
        encs = self.tk.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        am = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds = {}
        for n in self.names:
            if n == 'input_ids':
                feeds[n] = ids
            elif n == 'attention_mask':
                feeds[n] = am
            elif n == 'token_type_ids':
                feeds[n] = np.zeros_like(ids)
        h = self.sess.run(None, feeds)[0]
        m = am[:, :, None].astype(np.float32)
        v = (h * m).sum(1) / np.maximum(m.sum(1), 1e-9)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


class Retriever:
    def __init__(self, index_dir: str) -> None:
        L = lambda n: np.load(os.path.join(index_dir, n))
        J = lambda n: json.load(open(os.path.join(index_dir, n), encoding='utf-8'))
        self.ids = J('doc_ids.json')
        self.cv = J('chunk_vocab.json')
        cfg = J('config.json') if os.path.exists(os.path.join(index_dir, 'config.json')) else {}
        self.W = {**DEFAULT_W, **cfg.get('weights', {})}
        self.alpha = float(cfg.get('alpha', 0.3))
        self.nd = len(self.ids)
        self.sc = {}
        for n in ('m', 'g'):
            self.sc[n] = (L(n + '_ptr.npy'), L(n + '_row.npy'), L(n + '_val.npy'), float(L(n + '_scale.npy')[0]))
        self.mstart = L('m_start.npy')
        self.mn = int(L('m_n.npy')[0])
        self.mdoc = np.repeat(np.arange(self.nd), np.diff(np.append(self.mstart, self.mn)))
        self.d_ptr, self.d_row, self.d_val = L('d_ptr.npy'), L('d_row.npy'), L('d_val.npy')
        self.d_idf = L('d_idf.npy').astype(np.float32)
        self.d_scale = float(L('d_scale.npy')[0])
        self.df = np.diff(self.sc['g'][0])
        self.bk = {}
        for t, j in self.cv.items():
            if t.isalpha():
                self.bk.setdefault((t[0], len(t)), []).append((t, j))
        self.enc = None
        if os.path.exists(os.path.join(index_dir, 'model.onnx')):
            self.enc = Encoder(index_dir)
            self.V = L('dvec.npy').astype(np.float32) / 127.0
            self.dstart = L('dvec_start.npy')
            self.dn = self.V.shape[0]
            self.ddoc = np.repeat(np.arange(self.nd), np.diff(np.append(self.dstart, self.dn)))
            dm = np.add.reduceat(self.V, self.dstart, axis=0)
            self.dmean = dm / (np.linalg.norm(dm, axis=1, keepdims=True) + 1e-9)
            self.enc.encode(['warm up'])

    def _fix(self, t):
        if t in self.cv or not t.isalpha() or len(t) < 5:
            return None
        mx = 1 if len(t) < 8 else 2
        best = None
        for L_ in range(len(t) - mx, len(t) + mx + 1):
            for s, j in self.bk.get((t[0], L_), ()):
                d = _ed(t, s, mx)
                if d <= mx:
                    key = (d, -int(self.df[j]))
                    if best is None or key < best[0]:
                        best = (key, j)
        return best[1] if best else None

    @staticmethod
    def _agg(s, starts, cdoc, alpha=0.3):
        m1 = np.maximum.reduceat(s, starts)
        s2 = s.copy()
        s2[s2 >= m1[cdoc]] = -1e9
        m2 = np.maximum.reduceat(s2, starts)
        m2 = np.where(m2 < -1e8, m1, m2)
        return m1 + alpha * m2

    def channels(self, query):
        tj = []
        for t in set(tok(query)):
            j = self.cv.get(t)
            if j is None:
                j = self._fix(t)
            if j is not None:
                tj.append(j)
        S = {}
        for n, size in (('m', self.mn), ('g', self.nd)):
            ptr, row, val, scale = self.sc[n]
            s = np.zeros(size, np.float32)
            for j in tj:
                a, b = ptr[j], ptr[j + 1]
                s[row[a:b]] += val[a:b].astype(np.float32) * scale
            S[n] = s
        out = {'m': self._agg(S['m'], self.mstart, self.mdoc), 'g': S['g']}
        qt = {}
        for f in set(feats_doc(query)):
            j = zlib.crc32(f.encode()) % NB
            if self.d_idf[j] > 0:
                qt[j] = self.d_idf[j]
        Dt = np.zeros(self.nd, np.float32)
        if qt:
            nrm = np.sqrt(sum(v * v for v in qt.values()))
            for j, v in qt.items():
                a, b = self.d_ptr[j], self.d_ptr[j + 1]
                Dt[self.d_row[a:b]] += (v / nrm) * self.d_val[a:b].astype(np.float32) * self.d_scale
        out['t'] = Dt
        if self.enc is not None:
            q = self.enc.encode([query])[0]
            sims = self.V @ q
            out['dense'] = self._agg(sims, self.dstart, self.ddoc, self.alpha)
            out['dmean'] = self.dmean @ q
            out['_sims'] = sims
        return out

    def combine(self, ch, W=None):
        W = W or self.W
        tot = np.zeros(self.nd, np.float32)
        for k, v in ch.items():
            if k[0] != '_' and W.get(k, 0.0):
                tot += W[k] * zs(v)
        return tot

    def search(self, query: str, k: int = 3) -> list[str]:
        tot = self.combine(self.channels(query))
        return [self.ids[i] for i in np.argsort(-tot)[:k]]