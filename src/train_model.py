from pathlib import Path

import numpy as np
import pandas as pd

from decision_tree import DecisionTreeScratch


ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/clean.csv")

# Découpage Train/Test (80% / 20%) sans fonction built-in
np.random.seed(42)
idx = np.random.permutation(len(df))
split = int(0.8 * len(df))
X = df.drop(columns=["label"]).values
y = df["label"].values
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

clf = DecisionTreeScratch(max_depth=5).fit(X_tr, y_tr)
preds = clf.predict(X_te)
accuracy = np.mean(preds == y_te)
print("Exactitude (Accuracy) :", round(accuracy, 4))
