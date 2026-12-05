
"""Tests du chargement et du découpage des données."""

import pytest

from src.data import load_data, split


def test_data_shape():
    X, y = load_data()
    assert X.shape == (569, 30)
    assert len(y) == 569


def test_target_binary():
    X, y = load_data()
    assert set(y.unique()) == {0, 1}


def test_malignant_count():
    X, y = load_data()
    assert y.sum() == 212

def test_no_overlap():
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = split(X, y)

    assert set(X_tr.index).isdisjoint(set(X_te.index))


@pytest.mark.parametrize("seed", range(10))
def test_stratification(seed):
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = split(X, y, seed=seed)

    assert abs(y_tr.mean() - y.mean()) < 0.02
    assert abs(y_te.mean() - y.mean()) < 0.02
