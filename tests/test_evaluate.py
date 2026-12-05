
"""Tests des métriques, sur de petits exemples calculables à la main."""

from src.evaluate import compute_metrics


def test_classifieur_parfait():
    y_true = [0, 0, 1, 1]
    m = compute_metrics(y_true, [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])

    assert m == {
        "accuracy": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "roc_auc": 1.0
    }


def test_roc_auc_utilise_les_probas():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    y_proba = [0.1, 0.6, 0.7, 0.9]

    assert compute_metrics(y_true, y_pred, y_proba)["roc_auc"] == 1.0
