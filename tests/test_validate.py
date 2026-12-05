
"""Exercice 1 : tests écrits AVANT la fonction validate_input."""

import numpy as np
import pytest

from src.validate import validate_input


def test_donnees_valides(data):
    X, y = data
    validate_input(X)


def test_colonne_manquante(data):
    X = data[0].drop(columns="mean radius")
    with pytest.raises(ValueError):
        validate_input(X)


def test_valeur_manquante(data):
    X = data[0].copy()
    X.loc[0, "mean radius"] = np.nan
    with pytest.raises(ValueError):
        validate_input(X)


def test_valeur_negative(data):
    X = data[0].copy()
    X.loc[0, "mean radius"] = -1.0
    with pytest.raises(ValueError):
        validate_input(X)
