
"""Les métriques du modèle."""

from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import recall_score, roc_auc_score


def compute_metrics(y_true, y_pred, y_proba):
    """y_pred : classes prédites (0 ou 1) ; y_proba : probabilité de 1."""
    m = {}
    m["accuracy"] = accuracy_score(y_true, y_pred)
    m["recall"] = recall_score(y_true, y_pred)
    m["f1"] = f1_score(y_true, y_pred)
    m["roc_auc"] = roc_auc_score(y_true, y_proba)
    return {k: round(float(v), 4) for k, v in m.items()}
