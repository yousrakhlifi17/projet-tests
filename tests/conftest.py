
"""Fixtures partagées par les tests."""

import pytest

from src.data import load_data, split
from src.model import build_model


@pytest.fixture(scope="session")
def data():
    return load_data()


@pytest.fixture(scope="session")
def splits(data):
    X, y = data
    return split(X, y)


@pytest.fixture(scope="session")
def model(splits):
    X_tr, X_te, y_tr, y_te = splits
    return build_model().fit(X_tr, y_tr)
