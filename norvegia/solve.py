"""Schimbul prost al lui nisse - repararea etichetelor.

1. antrenam un clasificator pe etichetele ADEVARATE din train (train-output.csv)
2. prezicem pe test; unde dezacordul cu given_label e sigur, e un candidat
3. nisse incurca perechi de cifre, deci erorile sistematice se aduna pe 1-2 perechi:
   corectam doar in perechile (given, prezis) dominante din test (nu hardcodam 4/9)
"""
import sys
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.svm import SVC

PX = [f"pixel_{i}" for i in range(64)]
CONF_PAIR = 0.8     # incredere pentru a numara o pereche ca "dominanta"
MIN_PAIR_COUNT = 5  # cate dezacorduri sigure trebuie sa aiba o pereche
CONF_FIX = 0.5      # incredere minima pentru a schimba o eticheta


def fit(train_in, train_out):
    m = train_in.merge(train_out, on="sample_id")
    clf = SVC(C=10, gamma="scale", probability=True, random_state=0)
    clf.fit(m[PX].values / 16.0, m["corrected_label"].values)
    return clf


def repair(clf, df):
    P = clf.predict_proba(df[PX].values / 16.0)
    pred = clf.classes_[P.argmax(1)]
    conf = P.max(1)
    given = df["given_label"].values
    dis = pred != given
    pairs = Counter(frozenset((int(g), int(p))) for g, p, c, d in zip(given, pred, conf, dis) if d and c >= CONF_PAIR)
    allowed = {pr for pr, n in pairs.items() if n >= MIN_PAIR_COUNT}
    fixed = given.copy()
    for i in np.where(dis)[0]:
        if conf[i] >= CONF_FIX and frozenset((int(given[i]), int(pred[i]))) in allowed:
            fixed[i] = pred[i]
    return fixed, allowed


def main(train_in="train-input.csv", train_out="train-output.csv", test_in="test-input.csv",
         out="test-output.csv"):
    clf = fit(pd.read_csv(train_in), pd.read_csv(train_out))
    joblib.dump(clf, "model.joblib")
    te = pd.read_csv(test_in)
    fixed, allowed = repair(clf, te)
    pd.DataFrame({"sample_id": te["sample_id"], "corrected_label": fixed.astype(int)}).to_csv(out, index=False)
    print("perechi corectate:", [sorted(p) for p in allowed])
    print("etichete schimbate:", int((fixed != te["given_label"].values).sum()), "din", len(te))


if __name__ == "__main__":
    main(*sys.argv[1:])