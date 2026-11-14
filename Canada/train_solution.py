"""Train the linear classifier and submit its scores to the local vault."""
import csv

import numpy as np
from sklearn.linear_model import LogisticRegression

from featurize import featurize
from open_vault import CLASSES, load_sealed, try_vault


def main():
    with open("corpus.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    X = featurize([row["text"] for row in rows])
    y = np.array([CLASSES.index(row["label"]) for row in rows])

    model = LogisticRegression(C=10.0, max_iter=3000).fit(X, y)

    # Expand sklearn's class-indexed coefficients to the vault's fixed layout.
    W = np.zeros((len(CLASSES), X.shape[1]), dtype=np.float64)
    b = np.full(len(CLASSES), -30.0, dtype=np.float64)
    W[model.classes_] = model.coef_
    b[model.classes_] = model.intercept_
    np.savez("model.npz", W=W, b=b)

    scores = load_sealed() @ W.T + b
    try_vault(scores)


if __name__ == "__main__":
    main()
