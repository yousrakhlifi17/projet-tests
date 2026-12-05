
"""Le modèle : mise à l'échelle puis régression logistique."""

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_model(C=1.0):
    """Renvoie le pipeline complet, pas encore entraîné."""
    clf = LogisticRegression(C=C, max_iter=1000)
    return make_pipeline(StandardScaler(), clf)


def save_model(model, path):
    """Sauvegarde le modèle complet dans un fichier."""
    joblib.dump(model, path)
