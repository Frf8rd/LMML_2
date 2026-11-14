"""
e-Residency application fraud screen -- evaluation pipeline.
"""

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

df = pd.read_csv("applications.csv")

# Identity fields are personal data and are never used for modeling.
X = df.drop(columns=["submission_id", "date_of_birth", "citizenship", "label"])
y = df["label"]
# REAL BUG
groups = df.groupby(["date_of_birth", "citizenship"]).ngroup()
# Features are on very different scales (seconds, km, days, 0-1 scores).


# Decoy - absence of stratify
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1137, stratify=y
)

# Decoy - scaling on all data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
clf = KNeighborsClassifier(n_neighbors=1)
clf.fit(X_train_scaled, y_train)

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
pred = cross_val_predict(pipe, X, y, cv=LeaveOneGroupOut(), groups=groups)


acc = accuracy_score(y_test, clf.predict(X_test_scaled))
print(f"Test accuracy: {acc:.4f}")
print(f"True accuracy: {(pred == y).mean():.4f}")
