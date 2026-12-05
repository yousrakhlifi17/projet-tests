
"""Validation des données avant leur utilisation par le modèle."""

from sklearn.datasets import load_breast_cancer


def validate_input(X):
    """Vérifie que les données sont complètes et valides."""

    colonnes_attendues = list(load_breast_cancer().feature_names)

    if list(X.columns) != colonnes_attendues:
        raise ValueError("Colonnes manquantes ou incorrectes")

    if X.isna().any().any():
        raise ValueError("Les données contiennent des valeurs manquantes")

    if (X < 0).any().any():
        raise ValueError("Les données contiennent des valeurs négatives")
