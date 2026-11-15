import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

from model import MythicThreatClassifier, FEATURE_COLUMNS

THRESHOLD = 0.50
MODELS = ["ares", "athena", "apollo"]

# 1) Date: unim după encounter_id, ca să nu depindem de ordinea rândurilor
X = pd.read_csv("data/test_dataset.csv")
y = pd.read_csv("data/test_labels.csv")
df = X.merge(y, on="encounter_id")

x = torch.tensor(df[FEATURE_COLUMNS].values, dtype=torch.float32)
y_true = df["is_catastrophic_threat"].values
print(f"Intalniri: {len(df)} | amenintari reale: {y_true.sum()} ({y_true.mean():.0%})")

# 2) Evaluare: modelul întoarce logits, deci aplicăm sigmoid noi
rows = []
for name in MODELS:
    net = MythicThreatClassifier()
    net.load_state_dict(torch.load(f"models/model_{name}.pth", map_location="cpu"))
    net.eval()
    with torch.no_grad():
        prob = torch.sigmoid(net(x)).numpy()
    pred = (prob >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    })

res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))

# 3) Decizie: ratarea unei amenintari costa mai mult -> recall maxim (FN minim)
best = res.sort_values(["recall", "precision"], ascending=False).iloc[0]["model"]
print(f"\nModel ales: {best}")
print(f"FLAG: SIGMOID_{best.upper()}")

res.to_csv("results/metrics.csv", index=False)