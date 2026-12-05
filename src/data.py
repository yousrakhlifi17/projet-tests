
"""Chargement et découpage du jeu Breast Cancer Wisconsin."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data():
    """Renvoie X (30 mesures) et y (1 = tumeur maligne, 0 = bénigne)."""
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    y = 1 - y
    return X, y


def split(X, y, seed=42):
    """Découpe 80/20 en gardant la proportion de tumeurs malignes."""
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
