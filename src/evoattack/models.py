"""The models being attacked, and the query-counting wrapper the attacks must go through."""

import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

MEMBER_NAMES = ("SVM", "kNN", "RF", "LogReg", "MLP2")
BASELINE, ENSEMBLE, HARD = "Baseline MLP", "Soft-voting ensemble", "Hard-voting ensemble"
TARGET_NAMES = (BASELINE, *MEMBER_NAMES, ENSEMBLE)  # order fixes each target's GA seed


def train_baseline(X, y, seed: int = 42) -> MLPClassifier:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=seed).fit(X, y)


def train_members(X, y, seed: int = 42) -> dict:
    models = {
        "SVM": SVC(C=10, probability=True, random_state=seed),
        "kNN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "RF": RandomForestClassifier(n_estimators=100, random_state=seed),
        "LogReg": LogisticRegression(C=1.0, max_iter=2000),
        "MLP2": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=7),
    }
    with warnings.catch_warnings():
        # SVC(probability=True) is deprecated in newer scikit-learn; kept to match the notebook.
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        return {name: model.fit(X, y) for name, model in models.items()}


class SoftVotingEnsemble:
    """Average of the members' class probabilities."""

    def __init__(self, members: dict):
        self.members = members

    def predict_proba(self, X) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.members.values()], axis=0)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(1)


def hard_vote(members: dict, X) -> np.ndarray:
    """Majority of the members' labels. Ties are broken by the soft-voting score."""
    votes = np.zeros((len(X), 10))
    for m in members.values():
        votes[np.arange(len(X)), m.predict(X)] += 1
    return (votes + 1e-3 * SoftVotingEnsemble(members).predict_proba(X)).argmax(1)


class Target:
    """What an attacker sees: probabilities only. Every image evaluated costs one query."""

    def __init__(self, name: str, fn):
        self.name, self.fn, self.queries = name, fn, 0

    def proba(self, X) -> np.ndarray:
        X = np.atleast_2d(X)
        self.queries += len(X)
        return self.fn(X)


class ModelZoo:
    """Every trained model, built once from the training split."""

    def __init__(self, Xtr, ytr, seed: int = 42):
        self.baseline = train_baseline(Xtr, ytr, seed)
        self.members = train_members(Xtr, ytr, seed)
        self.ensemble = SoftVotingEnsemble(self.members)

    def proba_fn(self, name: str):
        if name == BASELINE:
            return self.baseline.predict_proba
        if name == ENSEMBLE:
            return self.ensemble.predict_proba
        return self.members[name].predict_proba

    def target(self, name: str) -> Target:
        return Target(name, self.proba_fn(name))

    def predict(self, name: str, X) -> np.ndarray:
        """Labels for scoring results. Not an attack, so not counted."""
        if name == HARD:
            return hard_vote(self.members, X)
        if name == BASELINE:
            return self.baseline.predict(X)
        if name == ENSEMBLE:
            return self.ensemble.predict(X)
        return self.members[name].predict(X)
