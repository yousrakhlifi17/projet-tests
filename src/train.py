
"""Entraîne le modèle, affiche ses métriques et le sauvegarde."""

from pathlib import Path

from src.data import load_data, split
from src.evaluate import compute_metrics
from src.model import build_model, save_model

X, y = load_data()
X_tr, X_te, y_tr, y_te = split(X, y)

model = build_model().fit(X_tr, y_tr)

pred = model.predict(X_te)
proba = model.predict_proba(X_te)[:, 1]

print(compute_metrics(y_te, pred, proba))

Path("models").mkdir(exist_ok=True)
save_model(model, "models/model.joblib")

print("modèle sauvegardé : models/model.joblib")
