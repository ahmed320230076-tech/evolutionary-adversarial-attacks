"""The scikit-learn digits data, the splits, and the fixed image sets."""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Splits:
    Xtr: np.ndarray
    ytr: np.ndarray
    Xva: np.ndarray
    yva: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray


def load_splits(seed: int = 42) -> Splits:
    """60% train, 15% validation, 25% test, stratified. Pixels are scaled to [0, 1]."""
    digits = load_digits()
    X, y = digits.data / 16.0, digits.target
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(
        Xtmp, ytmp, test_size=0.625, stratify=ytmp, random_state=seed
    )
    return Splits(Xtr, ytr, Xva, yva, Xte, yte)


def _correct_under(models, X, y) -> np.ndarray:
    ok = np.ones(len(y), dtype=bool)
    for model in models:
        ok &= model.predict_proba(X).argmax(1) == y
    return np.where(ok)[0]


def fixed_attack_set(splits: Splits, models, n: int = 100, seed: int = 42):
    """Test images that every model in `models` gets right (here: baseline and ensemble)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(_correct_under(models, splits.Xte, splits.yte), n, replace=False)
    return splits.Xte[idx], splits.yte[idx], idx


def holdout_set(splits: Splits, models, used, n: int | None = None):
    """The test images `models` get right that are not in the attack set (indices `used`)."""
    idx = np.setdiff1d(_correct_under(models, splits.Xte, splits.yte), used)[:n]
    return splits.Xte[idx], splits.yte[idx], idx


def gp_train_set(splits: Splits, models, n: int = 60):
    """Validation images used to evolve GP programs. They never overlap the attack set."""
    idx = _correct_under(models, splits.Xva, splits.yva)[:n]
    return splits.Xva[idx], splits.yva[idx], idx
