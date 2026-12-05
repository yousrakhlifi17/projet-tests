"""Exercice 2 : les métriques ne doivent pas reculer de plus de 0,02."""

import json
from pathlib import Path

from src.evaluate import compute_metrics


def test_pas_de_regression(splits, model):
    X_tr, X_te, y_tr, y_te = splits

    proba = model.predict_proba(X_te)[:, 1]

    m = compute_metrics(y_te, model.predict(X_te), proba)

    ref = json.loads(Path("tests/baseline.json").read_text())

    assert m["recall"] >= ref["recall"] - 0.02
    assert m["roc_auc"] >= ref["roc_auc"] - 0.02