
"""Tests du modèle entraîné."""

import joblib
import numpy as np
from sklearn.metrics import recall_score

from src.model import save_model


def test_predictions_binaires(splits, model):
    X_tr, X_te, y_tr, y_te = splits
    assert set(model.predict(X_te)) <= {0, 1}


def test_recall_minimum(splits, model):
    X_tr, X_te, y_tr, y_te = splits
    recall = recall_score(y_te, model.predict(X_te))
    assert recall >= 0.90, "le modèle manque trop de tumeurs malignes"


def test_pas_de_fuite(data, splits, model):
    X, y = data
    X_tr = splits[0]
    attendu = X.loc[X_tr.index].mean()
    ok = np.allclose(model[0].mean_, attendu)
    assert ok, "la mise à l'échelle doit apprendre sur X_tr seul"


def test_sauvegarde_complete(splits, model, tmp_path):
    X_te = splits[1]
    save_model(model, tmp_path / "model.joblib")
    charge = joblib.load(tmp_path / "model.joblib")
    ok = np.array_equal(charge.predict(X_te), model.predict(X_te))
    assert ok, "le modèle rechargé doit prédire comme l'original"
