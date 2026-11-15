from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_training_data():
    tr_in = load("dataset/train-input.json")
    gold = {r["id"]: r["label"] for r in load("dataset/train-output.json")}
    old = load("dataset/old_task_sample.json")
    ids = [r["id"] for r in tr_in]
    texts = [r["text"] for r in tr_in] + [r["text"] for r in old]
    labels = [gold[i] for i in ids] + [r["label"] for r in old]
    return ids, texts, labels


class Model:
    def __init__(self):
        self.wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=3000, C=20, class_weight="balanced")

    def fit(self, texts, labels):
        X = hstack([self.wv.fit_transform(texts), self.cv.fit_transform(texts)]).tocsr()
        self.clf.fit(X, labels)
        return self

    def predict(self, texts):
        X = hstack([self.wv.transform(texts), self.cv.transform(texts)]).tocsr()
        return self.clf.predict(X)


def local_check():
    from sklearn.model_selection import train_test_split

    ids, texts, labels = build_training_data()
    n = len(ids)
    tr_x, te_x, tr_y, te_y = train_test_split(
        texts[:n], labels[:n], test_size=0.2, random_state=0, stratify=labels[:n]
    )
    m = Model().fit(tr_x + texts[n:], tr_y + labels[n:])
    pred = m.predict(te_x)
    for task in ("OLD_", "NEW_"):
        idx = [i for i, y in enumerate(te_y) if y.startswith(task)]
        acc = sum(pred[i] == te_y[i] for i in idx) / max(len(idx), 1)
        print(f"{task}: acc={acc:.3f} (n={len(idx)})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="test-input.json")
    p.add_argument("--output", default="predictions.json")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()

    if a.check:
        local_check()
        return 0

    if not Path(a.input).exists():
        print(f"input file not found: {a.input}", file=sys.stderr)
        return 2

    _, texts, labels = build_training_data()
    model = Model().fit(texts, labels)
    records = load(a.input)
    preds = model.predict([r["text"] for r in records])
    out = [{"id": r["id"], "label": str(y)} for r, y in zip(records, preds)]
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"wrote {len(out)} predictions to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())