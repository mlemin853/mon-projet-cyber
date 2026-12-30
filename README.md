 # Mon Projet Cyber (Arbre de Décision — Entropie from scratch)

Mise en œuvre d'un arbre de décision basé sur l'entropie de Shannon sans utiliser scikit-learn.

## Structure

```text
├── data/
│   └── raw/
│       └── dataset.csv         # Données générées
├── notebooks/
│   └── 00_cours_S1.ipynb       # Exploration et génération des données
├── src/
│   ├── data_prep.py            # Préparation des données
│   └── train_model.py          # Entraînement de l'arbre de décision
├── .gitignore
├── README.md
└── requirements.txt
```
Installation
1. `python -m venv .venv`
2. `.venv\Scripts\activate`
3. `pip install -r requirements.txt`

utilisation
1. `python -m src.generate_data`
2. `python -m src.main`
3. `python -m src.decision_tree`

Execution
1. `python3 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. Exécuter `notebooks/00_cours_S1.ipynb` (génère `data/raw/dataset.csv`)
4. `python src/data_prep.py && python src/train_model.py`
