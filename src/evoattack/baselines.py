"""Non-evolutionary attackers, with the same eps and query budget as the GA.

All three stop at their first success. random_sign_attack and simba_attack see probabilities
only. nearest_class_attack also needs labelled training images, so it is NOT black-box.
"""

import numpy as np

from .metrics import margin
from .result import AttackResult, Tracker


def random_sign_attack(
    target, X, y, eps: float, max_queries: int = 1830, seed: int = 42, chunk: int = 30, ids=None
) -> AttackResult:
    """Try random +-eps patterns until one fools the model or the budget runs out."""
    n, d = X.shape
    ids = range(n) if ids is None else ids
    rngs = [np.random.default_rng(seed + int(i)) for i in ids]
    track = Tracker(X)
    active = list(range(n))
    spent = 0
    while active and spent < max_queries:
        size = min(chunk, max_queries - spent)
        xs = [
            np.clip(X[i] + eps * (2.0 * rngs[i].integers(0, 2, (size, d)) - 1.0), 0, 1)
            for i in active
        ]
        probs = target.proba(np.concatenate(xs)).reshape(len(active), size, -1)
        spent += size
        survivors = []
        for i, xi, p in zip(active, xs, probs):
            m = margin(p, y[i])
            track.record(i, xi, m)
            hits = np.where(m < 0)[0]
            if len(hits):
                l2 = np.linalg.norm(xi[hits] - X[i], axis=1)
                track.keep(i, xi[hits[np.argmin(l2)]], l2.min())
            else:
                survivors.append(i)
        active = survivors
    return track.result()


def _run_sequential(target, X, y, searches, max_queries: int) -> AttackResult:
    """Drive one search generator per image, batching their next candidates into one call.

    A search yields a candidate image and receives the model's probabilities for it.
    """
    track = Tracker(X)
    pending = {}
    for i, search in enumerate(searches):
        first = next(search, None)
        if first is not None:
            pending[i] = first
    while pending:
        order = list(pending)
        probs = target.proba(np.stack([pending[i] for i in order]))
        for i, p in zip(order, probs):
            candidate = pending.pop(i)
            m = margin(p[None], y[i])
            track.record(i, candidate[None], m)
            if m[0] < 0:
                track.keep(i, candidate, np.linalg.norm(candidate - X[i]))
            elif track.queries[i] < max_queries:
                try:
                    pending[i] = searches[i].send(p)
                except StopIteration:
                    pass
    return track.result()


def _simba_search(x, label, eps, rng):
    """SimBA with a pixel basis: move one pixel by +-eps and keep it if p(true class) drops."""
    d = len(x)
    delta = np.zeros(d)
    current = x.copy()
    best_p = (yield current)[label]
    while True:
        changed = False
        for q in rng.permutation(d):
            for sign in (1.0, -1.0):
                trial = delta.copy()
                trial[q] = sign * eps
                candidate = np.clip(x + trial, 0, 1)
                if np.array_equal(candidate, current):
                    continue  # same image: nothing to learn, so no query
                p = (yield candidate)[label]
                if p < best_p:
                    best_p, delta, current, changed = p, trial, candidate, True
                    break
        if not changed:
            return  # a full pass changed nothing: the search has converged


def simba_attack(
    target, X, y, eps: float, max_queries: int = 1830, seed: int = 42, ids=None
) -> AttackResult:
    ids = range(len(X)) if ids is None else ids
    searches = [
        _simba_search(x, label, eps, np.random.default_rng(seed + int(i)))
        for x, label, i in zip(X, y, ids)
    ]
    return _run_sequential(target, X, y, searches, max_queries)


def _nearest_class_search(x, label, eps, X_train, y_train, alphas):
    """Step towards training images of other classes, nearest first."""
    others = X_train[y_train != label]
    order = np.argsort(np.linalg.norm(others - x, axis=1), kind="stable")
    for neighbour in others[order]:
        previous = x
        for alpha in alphas:
            candidate = np.clip(x + np.clip(alpha * (neighbour - x), -eps, eps), 0, 1)
            if not np.array_equal(candidate, previous):
                yield candidate
                previous = candidate


def nearest_class_attack(
    target,
    X,
    y,
    eps: float,
    X_train,
    y_train,
    max_queries: int = 1830,
    alphas=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0),
) -> AttackResult:
    """Deterministic. Uses labels of the training set, then checks candidates on the model."""
    searches = [
        _nearest_class_search(x, label, eps, X_train, y_train, alphas) for x, label in zip(X, y)
    ]
    return _run_sequential(target, X, y, searches, max_queries)
