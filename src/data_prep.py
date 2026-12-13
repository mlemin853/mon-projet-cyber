from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/raw/dataset.csv")
df = df.drop_duplicates().dropna()
df.to_csv(ROOT / "data/processed/clean.csv", index=False)
