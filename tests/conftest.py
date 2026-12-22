import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from evoattack.data import fixed_attack_set, gp_train_set, load_splits
from evoattack.models import ModelZoo


@pytest.fixture(autouse=True, scope="session")
def one_blas_thread():
    with threadpool_limits(1):
        yield


@pytest.fixture(scope="session")
def splits():
    return load_splits(42)


@pytest.fixture(scope="session")
def zoo(splits, one_blas_thread):
    return ModelZoo(splits.Xtr, splits.ytr, 42)


@pytest.fixture(scope="session")
def attack_set(splits, zoo):
    X, y, _ = fixed_attack_set(splits, (zoo.baseline, zoo.ensemble))
    return X, y


@pytest.fixture(scope="session")
def gp_set(splits, zoo):
    X, y, _ = gp_train_set(splits, (zoo.baseline, zoo.ensemble))
    return X, y


class LinearModel:
    """A tiny, fast stand-in for a classifier: softmax of a fixed random linear map."""

    def __init__(self, seed: int = 0):
        self.W = np.random.default_rng(seed).normal(0, 1.5, (64, 10))
        self.calls = 0

    def __call__(self, X):
        self.calls += len(X)
        z = X @ self.W
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


@pytest.fixture
def toy():
    """(model, images, labels) where the labels are the model's own clean predictions."""

    def make(seed: int = 0, n: int = 6):
        model = LinearModel(seed)
        X = np.random.default_rng(seed + 100).uniform(0, 1, (n, 64))
        y = model(X).argmax(1)
        model.calls = 0
        return model, X, y

    return make
